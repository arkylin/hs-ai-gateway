"""Turn OpenAI/vLLM request payloads into model inputs.

Semantics follow vLLM's pooling API: **one input item produces one embedding**.

    input: "text"                              -> 1 vector
    input: ["a", "b"]                          -> 2 vectors
    input: [{"role":"user","content":[...]}]   -> 1 vector (whole conversation, fused)
    messages: [{role, content:[...]}]          -> 1 vector (fused)

Modalities: text, image, audio (ffmpeg decode), video (torchcodec, optional).
"""

from __future__ import annotations

import base64
import io
import subprocess
import tempfile
import urllib.request
import wave
from typing import Any

import numpy as np
from fastapi import HTTPException
from PIL import Image

from .config import Settings

IMAGE_TYPES = ("image_url", "image", "input_image")
AUDIO_TYPES = ("input_audio", "audio")
VIDEO_TYPES = ("input_video", "video")
TEXT_TYPES = ("text", "input_text")


class InputParser:
    def __init__(self, settings: Settings):
        self.s = settings

    # --- media -------------------------------------------------------------
    def decode_image(self, source: Any) -> Image.Image:
        url = source.get("url") if isinstance(source, dict) else source
        if not isinstance(url, str) or not url:
            raise HTTPException(400, "image element without url")
        if url.startswith("data:"):
            return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")
        if url.startswith(("http://", "https://")):
            with urllib.request.urlopen(url, timeout=30) as fh:
                return Image.open(io.BytesIO(fh.read())).convert("RGB")
        raise HTTPException(400, "image url must be a data: or http(s): URL")

    def decode_audio(self, source: Any) -> np.ndarray:
        if isinstance(source, dict) and "array" in source:
            return np.asarray(source["array"], dtype=np.float32)
        payload = source.get("data") if isinstance(source, dict) else source
        if not isinstance(payload, str) or not payload:
            raise HTTPException(400, "audio element without data")
        raw = base64.b64decode(payload.split(",", 1)[1] if payload.startswith("data:") else payload)
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=True) as src, \
                tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as dst:
            src.write(raw)
            src.flush()
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-i", src.name,
                     "-ar", str(self.s.audio_sample_rate), "-ac", "1", "-f", "wav", dst.name],
                    check=True, capture_output=True,
                )
            except (subprocess.CalledProcessError, FileNotFoundError) as exc:
                detail = getattr(exc, "stderr", b"") or b""
                raise HTTPException(
                    400, f"cannot decode audio: {detail.decode(errors='replace')[:200] or exc}") from exc
            with wave.open(dst.name) as handle:
                samples = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)
        return samples.astype(np.float32) / 32768.0

    def video_source(self, source: Any) -> bytes:
        if isinstance(source, dict):
            source = source.get("url") or source.get("data") or source.get("video")
        if not isinstance(source, str) or not source:
            raise HTTPException(400, "video element without data")
        if source.startswith("data:"):
            return base64.b64decode(source.split(",", 1)[1])
        if source.startswith(("http://", "https://")):
            with urllib.request.urlopen(source, timeout=60) as fh:
                return fh.read()
        try:
            return base64.b64decode(source)
        except Exception as exc:
            raise HTTPException(400, "video must be a data: URL, base64 or http(s) URL") from exc

    def decode_video(self, source: Any) -> list[Image.Image]:
        try:
            from torchcodec.decoders import VideoDecoder  # noqa: PLC0415
        except Exception as exc:
            raise HTTPException(
                500, f"video input needs the optional torchcodec package ({type(exc).__name__})"
            ) from exc
        raw = self.video_source(source)
        try:
            decoder = VideoDecoder(raw)
            total = int(decoder.metadata.num_frames)
            duration = float(decoder.metadata.duration_seconds)
        except Exception as exc:
            raise HTTPException(400, f"cannot decode video: {str(exc)[:200]}") from exc
        count = min(self.s.video_max_frames, max(2, int(round(duration * self.s.video_fps)) or 2))
        count = max(1, min(count, total))
        indices = sorted({int(i * (total - 1) / max(count - 1, 1)) for i in range(count)})
        frames = decoder.get_frames_at(indices=indices).data
        return [Image.fromarray(frame.permute(1, 2, 0).numpy()) for frame in frames]

    # --- parsing -----------------------------------------------------------
    def collect(self, parts: list[Any]) -> tuple[list[str], list[Image.Image], list[np.ndarray],
                                                list[list[Image.Image]]]:
        texts: list[str] = []
        images: list[Image.Image] = []
        audios: list[np.ndarray] = []
        videos: list[list[Image.Image]] = []
        for part in parts:
            if isinstance(part, str):
                texts.append(part)
                continue
            if not isinstance(part, dict):
                raise HTTPException(400, f"unsupported content part: {part!r}")
            kind = part.get("type")
            if kind in TEXT_TYPES:
                texts.append(part.get("text") or "")
            elif kind in IMAGE_TYPES:
                images.append(self.decode_image(
                    part.get("image_url") or part.get("image") or part.get("url")))
            elif kind in AUDIO_TYPES:
                audios.append(self.decode_audio(
                    part.get("input_audio") or part.get("audio") or part.get("data")))
            elif kind in VIDEO_TYPES:
                videos.append(self.decode_video(
                    part.get("input_video") or part.get("video") or part.get("url")))
            elif "image_url" in part or "image" in part:
                images.append(self.decode_image(part.get("image_url") or part.get("image")))
            elif "audio" in part or "input_audio" in part:
                audios.append(self.decode_audio(part.get("input_audio") or part.get("audio")))
            elif "text" in part:
                texts.append(part.get("text") or "")
            else:
                raise HTTPException(
                    400,
                    "unsupported content part: expected {'type':'text'|'input_text'|'image_url'|"
                    "'input_image'|'input_audio'} or a plain string",
                )
        return texts, images, audios, videos

    def fused(self, texts: list[str], images: list[Image.Image], audios: list[np.ndarray],
              videos: list[list[Image.Image]] | None = None) -> Any:
        videos = videos or []
        text = "\n".join(t for t in texts if t)
        if len(images) + len(audios) + len(videos) == 0:
            return text
        content: list[dict] = []
        if text:
            content.append({"type": "text", "text": text})
        content.extend({"type": "image", "image": image} for image in images)
        content.extend({"type": "audio", "audio": audio} for audio in audios)
        if videos:
            # sentence-transformers' video modality: a list of frames is fused
            content.extend({"type": "video", "video": frames} for frames in videos)
        return {"role": "user", "content": content}

    @staticmethod
    def is_conversation(value: Any) -> bool:
        return isinstance(value, list) and bool(value) and all(
            isinstance(item, dict) and isinstance(item.get("role"), str) for item in value
        )

    def build(self, req: Any) -> list[Any]:
        if req.input is not None:
            payload = req.input
        elif req.messages is not None:
            payload = req.messages
        else:
            raise HTTPException(400, "input is empty: send 'input' or a chat-style 'messages'.")

        if self.is_conversation(payload):
            texts, images, audios, videos = [], [], [], []
            for message in payload:
                content = message.get("content", "")
                parts = content if isinstance(content, list) else [content]
                part_texts, part_images, part_audios, part_videos = self.collect(parts)
                texts.extend(part_texts)
                images.extend(part_images)
                audios.extend(part_audios)
                videos.extend(part_videos)
            return [self.fused(texts, images, audios, videos)]

        if isinstance(payload, str):
            return [payload]

        if not isinstance(payload, list):
            raise HTTPException(400, "input must be a string, an array or a chat conversation")

        inputs: list[Any] = []
        for item in payload:
            if isinstance(item, str):
                inputs.append(item)
                continue
            if not isinstance(item, dict):
                raise HTTPException(400, f"unsupported input element: {item!r}")
            if "content" in item:
                content = item["content"]
                inputs.append(self.fused(*self.collect(content if isinstance(content, list) else [content])))
            elif item.get("type") is None and any(k in item for k in ("text", "image", "audio")):
                texts = [item["text"]] if item.get("text") else []
                images = [self.decode_image(item["image"])] if item.get("image") else []
                audios = [self.decode_audio(item["audio"])] if item.get("audio") else []
                videos = [self.decode_video(item["video"])] if item.get("video") else []
                inputs.append(self.fused(texts, images, audios, videos))
            else:
                inputs.append(self.fused(*self.collect([item])))
        if not inputs:
            raise HTTPException(400, "input is empty")
        return inputs
