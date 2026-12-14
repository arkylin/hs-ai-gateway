#!/usr/bin/env python3
"""Cross-platform installer: venv, dependencies, config, optional autostart.

    python deploy/install.py                     # user install in ./ with a venv
    python deploy/install.py --service            # also register autostart
    python deploy/install.py --cpu --dir /srv/hs-ai-gateway

No shell script is involved, so the same command works in cmd.exe, PowerShell,
zsh and bash. The service step writes a systemd unit on Linux, a launchd plist
on macOS, and a Startup shortcut instruction on Windows.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NAME = "hs-ai-gateway"


def say(message: str) -> None:
    print(f"==> {message}", flush=True)


def run(command: list[str], cwd: Path | None = None) -> None:
    print("    $ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=str(cwd or ROOT), check=True)


def pick_python() -> str:
    for candidate in (sys.executable, shutil.which("python3"), shutil.which("python")):
        if not candidate:
            continue
        try:
            out = subprocess.run([candidate, "-c",
                                  "import sys;print('%d.%d' % sys.version_info[:2])"],
                                 capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            continue
        major, minor = (int(part) for part in out.split("."))
        if (major, minor) >= (3, 10):
            return candidate
        print(f"    {candidate} is {out}, need 3.10+", flush=True)
    raise SystemExit("no Python 3.10+ found; install one and re-run with --python <path>")


def venv_python(venv: Path) -> Path:
    if os.name == "nt":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def install(args) -> tuple[Path, str]:
    target = Path(args.dir).expanduser().resolve() if args.dir else ROOT
    target.mkdir(parents=True, exist_ok=True)
    base_python = args.python or pick_python()
    say(f"python     {base_python}")
    say(f"install to {target}")

    python = Path(base_python)
    if not args.no_venv:
        venv = target / ".venv"
        if not venv_python(venv).exists():
            say("creating the virtualenv")
            run([base_python, "-m", "venv", str(venv)])
        python = venv_python(venv)

    pip = [str(python), "-m", "pip", "install"]
    extra = list(args.pip_arg or [])
    say("installing the API stack")
    run(pip + ["--upgrade", "pip"])
    run(pip + extra + ["-e", str(target if args.dir else ROOT)])
    if not args.cpu:
        say("installing the model runtime (torch, transformers, sentence-transformers)")
        run(pip + extra + ["-r", str(ROOT / "requirements-gpu.txt")])
    else:
        say("skipping the model runtime (--cpu)")

    models = Path(args.models).expanduser().resolve() if args.models else target / "models"
    models.mkdir(parents=True, exist_ok=True)

    # write the config through the same store the web UI uses
    import json as _json  # noqa: PLC0415 - only needed here

    values = {"HS_MODELS_DIR": str(models)}
    if args.port:
        values["HS_PORT"] = args.port
    if args.api_key is not None:
        values["HS_API_KEY"] = args.api_key

    say("writing the config")
    run([str(python), "-c",
         "import json,sys;from hsgateway import config_store;"
         "config_store.write(json.loads(sys.argv[1]))",
         _json.dumps(values)])

    say(f"models dir {models}")
    return python, str(target)


def cuda_library_path(python: Path) -> str:
    """The extra .so directories this interpreter's torch/nvidia wheels need.

    Asked of the interpreter itself rather than guessed from the layout, because
    the answer depends on the Python version and on which CUDA wheels are
    installed.
    """
    probe = (
        "import glob, os, sysconfig;"
        "sp = sysconfig.get_paths()['purelib'];"
        "c = [os.path.join(sp, 'torch', 'lib')] + glob.glob(os.path.join(sp, 'nvidia', '*', 'lib'));"
        "print(':'.join(p for p in c if os.path.isdir(p)))"
    )
    try:
        out = subprocess.run([str(python), "-c", probe], capture_output=True, text=True,
                             timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""
    return out if out and "\n" not in out else ""


def write_service(args, python: Path, target: str) -> None:
    system = platform.system()
    port = args.port or 8000
    if system == "Linux":
        unit = Path("/etc/systemd/system/hs-ai-gateway.service")
        run_as = os.environ.get("SUDO_USER") or os.environ.get("USER") or "root"
        # An env file beside the install is picked up when present, so an
        # operator can pin a key or a port outside the unit (and keep it across
        # a unit rewrite).
        env_file = Path(target) / "env"
        lines = [
            "[Unit]",
            "Description=HS AI Gateway (embedding + rerank, controller)",
            "After=network-online.target",
            "Wants=network-online.target",
            "",
            "[Service]",
            "Type=simple",
            f"User={run_as}",
            f"WorkingDirectory={target}",
        ]
        if env_file.is_file():
            lines.append(f"EnvironmentFile={env_file}")
        libs = cuda_library_path(python)
        if libs:
            # some CUDA wheels keep their .so files out of the default loader path
            lines.append(f"Environment=LD_LIBRARY_PATH={libs}")
        lines += [
            "Environment=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            f"ExecStart={python} -m hsgateway serve --host 0.0.0.0 --port {port}",
            "Restart=on-failure",
            "RestartSec=5",
            # the controller stops its workers itself; give it time to finish
            # before systemd escalates to SIGKILL, which would orphan them
            "KillMode=mixed",
            "TimeoutStopSec=40",
            "",
            "[Install]",
            "WantedBy=multi-user.target",
            "",
        ]
        body = "\n".join(lines)
        try:
            unit.write_text(body, encoding="utf-8")
        except PermissionError:
            print(f"    cannot write {unit}; run with sudo, or copy this yourself:\n\n{body}")
            return
        subprocess.run(["systemctl", "daemon-reload"], check=False)
        subprocess.run(["systemctl", "enable", "--now", "hs-ai-gateway"], check=False)
        say(f"systemd unit installed: {unit}")
        return

    if system == "Darwin":
        plist = Path.home() / "Library" / "LaunchAgents" / "cn.ioioi.hs-ai-gateway.plist"
        plist.parent.mkdir(parents=True, exist_ok=True)
        body = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>cn.ioioi.hs-ai-gateway</string>
  <key>ProgramArguments</key>
  <array>
    <string>{python}</string><string>-m</string><string>hsgateway</string>
    <string>serve</string><string>--port</string><string>{port}</string>
  </array>
  <key>WorkingDirectory</key><string>{target}</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>{target}/hs-ai-gateway.log</string>
  <key>StandardErrorPath</key><string>{target}/hs-ai-gateway.log</string>
</dict></plist>
"""
        plist.write_text(body, encoding="utf-8")
        subprocess.run(["launchctl", "unload", str(plist)], check=False,
                       capture_output=True)
        subprocess.run(["launchctl", "load", str(plist)], check=False)
        say(f"launchd agent installed: {plist}")
        return

    startup = Path(os.environ.get("APPDATA", Path.home())) / "Microsoft" / "Windows" / \
        "Start Menu" / "Programs" / "Startup"
    shortcut = startup / "hs-ai-gateway.cmd"
    try:
        startup.mkdir(parents=True, exist_ok=True)
        shortcut.write_text(
            f'@echo off\r\ncd /d "{target}"\r\n"{python}" -m hsgateway serve '
            f'--port {port}\r\n', encoding="utf-8")
        say(f"startup entry written: {shortcut}")
    except OSError as exc:
        print(f"    could not write a startup entry: {exc}")
        print(f'    add this by hand: "{python}" -m hsgateway serve --port {port}', flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="install.py",
        description="Install HS AI Gateway into a directory (all platforms).",
    )
    parser.add_argument("--dir", help="install directory (default: this checkout)")
    parser.add_argument("--models", help="model directory (default: <dir>/models)")
    parser.add_argument("--port", type=int, help="port to store in the config")
    parser.add_argument("--api-key", help="bearer key to store ('' = open)")
    parser.add_argument("--python", help="interpreter to build the venv from")
    parser.add_argument("--no-venv", action="store_true", help="use this interpreter directly")
    parser.add_argument("--cpu", action="store_true", help="skip torch and friends")
    parser.add_argument("--service", action="store_true", help="register autostart")
    parser.add_argument("--pip-arg", action="append",
                        help="extra pip argument, e.g. --pip-arg=-i --pip-arg=<mirror>")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    say(f"{NAME} installer on {platform.system()} {platform.machine()}")
    python, target = install(args)
    if args.service:
        write_service(args, python, target)
    print()
    print("done. start it with:")
    print()
    print(f"    {python} -m hsgateway serve --port {args.port or 8000}")
    print()
    print("then open http://localhost:%d/models to download a model and pick "
          "which one stays resident." % (args.port or 8000))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
