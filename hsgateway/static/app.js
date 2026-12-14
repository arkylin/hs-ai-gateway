/* HS AI Gateway monitor: one snapshot per second, drawn by hand on canvas. */
(function () {
  'use strict';

  var KEY_ITEM = 'hsg_api_key';
  var key = localStorage.getItem(KEY_ITEM) || '';
  var source = null;
  var last = null;
  var timer = null;
  var ring = [];        // history points, kept here: the stream sends one per frame
  var ringCap = 180;

  function q(id) { return document.getElementById(id); }

  function fmt(value, digits) {
    if (typeof value !== 'number' || !isFinite(value)) { return '—'; }
    var d = typeof digits === 'number' ? digits : 0;
    return value.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
  }

  function gb(mib) {
    if (typeof mib !== 'number' || !isFinite(mib)) { return null; }
    return mib / 1024;
  }

  function text(id, value) {
    var el = q(id);
    if (el) { el.textContent = value; }
  }

  function pill(kind, label) {
    var span = document.createElement('span');
    span.className = 'pill ' + kind;
    span.textContent = label;
    return span;
  }

  function cell(row, value, cls) {
    var td = document.createElement('td');
    if (cls) { td.className = cls; }
    if (value instanceof Node) { td.appendChild(value); } else { td.textContent = value; }
    row.appendChild(td);
    return td;
  }

  function uptime(seconds) {
    if (typeof seconds !== 'number' || !isFinite(seconds)) { return '—'; }
    var s = Math.max(0, Math.floor(seconds));
    var d = Math.floor(s / 86400);
    var h = Math.floor((s % 86400) / 3600);
    var m = Math.floor((s % 3600) / 60);
    if (d > 0) { return d + 'd ' + h + 'h'; }
    if (h > 0) { return h + 'h ' + m + 'm'; }
    if (m > 0) { return m + 'm ' + (s % 60) + 's'; }
    return s + 's';
  }

  function stamp(at) {
    var d = new Date(at);
    var pad = function (n) { return n < 10 ? '0' + n : '' + n; };
    return pad(d.getHours()) + ':' + pad(d.getMinutes()) + ':' + pad(d.getSeconds());
  }

  /* ---------- canvas ---------- */

  function prep(canvas) {
    var dpr = window.devicePixelRatio || 1;
    var w = canvas.clientWidth || canvas.parentNode.clientWidth || 300;
    var h = canvas.clientHeight || 40;
    if (canvas.clientHeight === 0 && canvas.getAttribute('height')) {
      h = parseInt(canvas.getAttribute('height'), 10);
    }
    canvas.width = Math.max(1, Math.round(w * dpr));
    canvas.height = Math.max(1, Math.round(h * dpr));
    var ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx: ctx, w: w, h: h };
  }

  function numbers(values) {
    return (values || []).filter(function (v) {
      return typeof v === 'number' && isFinite(v);
    });
  }

  function spark(canvas, values, color) {
    if (!canvas) { return; }
    var box = prep(canvas);
    var pts = numbers(values);
    if (pts.length < 2) { return; }
    var ctx = box.ctx;
    var w = box.w;
    var h = box.h;
    var min = Math.min.apply(null, pts);
    var max = Math.max.apply(null, pts);
    if (max - min < 1e-6) { max = min + 1; }
    var pad = 4;
    var step = w / (pts.length - 1);

    ctx.beginPath();
    for (var i = 0; i < pts.length; i++) {
      var x = i * step;
      var y = h - pad - ((pts[i] - min) / (max - min)) * (h - pad * 2);
      if (i === 0) { ctx.moveTo(x, y); } else { ctx.lineTo(x, y); }
    }
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = color;
    ctx.lineJoin = 'round';
    ctx.stroke();

    ctx.lineTo(w, h);
    ctx.lineTo(0, h);
    ctx.closePath();
    var grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, color.replace('rgb', 'rgba').replace(')', ', 0.22)'));
    grad.addColorStop(1, color.replace('rgb', 'rgba').replace(')', ', 0)'));
    ctx.fillStyle = grad;
    ctx.fill();
  }

  function chart(canvas, a, b) {
    if (!canvas) { return; }
    var box = prep(canvas);
    var ctx = box.ctx;
    var w = box.w;
    var h = box.h;
    var left = 34;
    var right = 8;
    var top = 8;
    var bottom = 18;
    var plotW = w - left - right;
    var plotH = h - top - bottom;
    var seriesA = numbers(a);
    var seriesB = numbers(b);
    var all = seriesA.concat(seriesB);
    var max = all.length ? Math.max.apply(null, all) : 1;
    if (max <= 0) { max = 1; }
    max = max * 1.15;

    ctx.font = '10px ui-monospace, monospace';
    ctx.fillStyle = '#4a5766';
    ctx.strokeStyle = 'rgba(31, 39, 49, 0.9)';
    ctx.lineWidth = 1;

    for (var g = 0; g <= 4; g++) {
      var y = top + (plotH / 4) * g;
      ctx.beginPath();
      ctx.moveTo(left, y);
      ctx.lineTo(left + plotW, y);
      ctx.stroke();
      var label = max - (max / 4) * g;
      ctx.fillText(label.toFixed(label >= 10 ? 0 : 1), 2, y + 3);
    }

    function line(pts, color, fillAlpha) {
      if (pts.length < 2) { return; }
      var step = plotW / (pts.length - 1);
      ctx.beginPath();
      for (var i = 0; i < pts.length; i++) {
        var x = left + i * step;
        var yy = top + plotH - (pts[i] / max) * plotH;
        if (i === 0) { ctx.moveTo(x, yy); } else { ctx.lineTo(x, yy); }
      }
      ctx.lineWidth = 1.8;
      ctx.strokeStyle = color;
      ctx.lineJoin = 'round';
      ctx.stroke();
      if (fillAlpha) {
        ctx.lineTo(left + plotW, top + plotH);
        ctx.lineTo(left, top + plotH);
        ctx.closePath();
        ctx.fillStyle = fillAlpha;
        ctx.fill();
      }
    }

    line(seriesA, 'rgb(70, 226, 192)', 'rgba(70, 226, 192, 0.12)');
    line(seriesB, 'rgb(242, 176, 105)', 'rgba(242, 176, 105, 0.10)');
  }

  /* ---------- history ---------- */

  // A full snapshot carries "history"; a stream frame carries only "latest".
  // Appending here (instead of re-rendering 180 points every second) is what
  // keeps the frame at ~14 KB instead of ~48 KB.
  function addSample(snap) {
    if (snap.history_cap) { ringCap = snap.history_cap; }
    if (snap.history) {
      ring = snap.history.slice(-ringCap);
      return;
    }
    var point = snap.latest;
    if (!point) { return; }
    if (ring.length && ring[ring.length - 1].t === point.t) { return; }  // resize re-render
    ring.push(point);
    while (ring.length > ringCap) { ring.shift(); }
  }

  /* ---------- render ---------- */

  function render(snap) {
    last = snap;
    addSample(snap);
    var hw = snap.hardware || {};
    var gpus = hw.gpus || [];
    var gpu = gpus[0] || {};
    var history = ring;
    var service = snap.service || {};

    text('brand-sub', (service.hostname || '') + ' · ' + (service.mode || '') + ' · pid ' + (service.pid || '—'));
    text('chip-mode', 'mode ' + (service.mode || '—'));
    text('chip-version', 'v' + (service.version || '—'));
    text('chip-uptime', 'up ' + uptime(service.uptime_s));
    text('foot-host', (service.hostname || '') + ' · ' + (service.name || 'hs-ai-gateway'));
    var totals = snap.totals || {};
    text('foot-totals', 'requests ' + fmt(totals.requests) + ' · items ' + fmt(totals.items) +
      ' · tokens ' + fmt(totals.tokens) + ' · since ' + (totals.since ? stamp(totals.since * 1000) : '—'));

    var dot = q('status-dot');
    var down = (snap.backends || []).filter(function (b) { return !b.ok; });
    dot.className = 'dot ' + (down.length ? (down.length === (snap.backends || []).length ? 'bad' : 'warn') : 'ok');
    dot.title = down.length ? ('后端离线: ' + down.map(function (b) { return b.role; }).join(', ')) : 'all backends healthy';

    var banner = q('banner');
    var notes = [];
    if (hw.error) { notes.push('GPU 采样不可用（' + hw.error + '），GPU 面板留空。'); }
    if (down.length) {
      notes.push('后端离线：' + down.map(function (b) { return b.role + ' ' + b.url; }).join('，'));
    }
    if (notes.length) {
      banner.textContent = notes.join(' ');
      banner.classList.remove('hidden');
    } else {
      banner.classList.add('hidden');
    }

    /* --- headline metrics --- */
    text('gpu-name', gpu.name || 'no GPU');
    text('m-gpu-util', fmt(gpu.util, 0));
    text('f-gpu-util', gpu.clock_mhz ? ('core ' + fmt(gpu.clock_mhz, 0) + ' MHz') : '—');
    text('m-vram', fmt(gb(hw.vram ? hw.vram.used_mib : null), 1));
    text('vram-total', fmt(gb(hw.vram ? hw.vram.total_mib : null), 1) + ' GB total');
    var vramPct = hw.vram && hw.vram.percent ? hw.vram.percent : 0;
    var vramBar = q('bar-vram');
    vramBar.style.width = Math.min(100, vramPct) + '%';
    vramBar.className = vramPct > 92 ? 'bad' : (vramPct > 75 ? 'warn' : '');
    text('f-vram', fmt(vramPct, 0) + '% used · ' + fmt(gb(hw.vram ? hw.vram.total_mib - hw.vram.used_mib : null), 1) + ' GB free');

    text('m-temp', fmt(gpu.temp_c, 0));
    var hasFan = gpu.fan_pct !== null && gpu.fan_pct !== undefined;
    text('temp-note', '');
    var tempNotes = [];
    if (hasFan) { tempNotes.push('fan ' + fmt(gpu.fan_pct, 0) + '%'); }
    if (gpu.clock_mhz) { tempNotes.push('core ' + fmt(gpu.clock_mhz, 0) + ' MHz'); }
    text('f-temp', tempNotes.length ? tempNotes.join(' · ') : '—');

    text('m-power', fmt(gpu.power_w, 0));
    text('power-limit', gpu.power_limit_w ? ('/ ' + fmt(gpu.power_limit_w, 0) + ' W') : '—');
    text('f-power', gpu.power_w && gpu.power_limit_w
      ? (fmt((gpu.power_w / gpu.power_limit_w) * 100, 0) + '% of the board limit') : '—');

    var cpu = hw.cpu || {};
    var mem = hw.memory || {};
    text('m-cpu', fmt(cpu.percent, 0));
    text('cpu-cores', (cpu.cores || '—') + ' cores');
    var cpuBar = q('bar-cpu');
    cpuBar.style.width = Math.min(100, cpu.percent || 0) + '%';
    text('f-cpu', cpu.load1 !== null && cpu.load1 !== undefined ? ('load ' + fmt(cpu.load1, 2)) : '—');

    text('m-ram', fmt(gb(mem.used_mib), 1));
    text('ram-total', fmt(gb(mem.total_mib), 1) + ' GB total');
    var ramBar = q('bar-ram');
    ramBar.style.width = Math.min(100, mem.percent || 0) + '%';
    text('f-ram', fmt(mem.percent, 0) + '% used · disk ' + fmt((hw.disk || {}).read_mib_s, 1) + ' MB/s read');

    var rates = snap.rates || {};
    text('m-emb', fmt(rates.embeddings_per_s, 1));
    text('m-rerank', fmt(rates.rerank_docs_per_s, 1));
    text('f-emb', fmt(totals.requests, 0) + ' requests total');
    var latency = snap.latency || {};
    text('f-rerank', 'p95 ' + (latency.p95_ms ? fmt(latency.p95_ms, 1) + ' ms' : '—'));

    /* --- sparks --- */
    var pick = function (field) {
      return history.map(function (s) { return s[field]; });
    };
    document.querySelectorAll('canvas.spark').forEach(function (canvas) {
      var field = canvas.getAttribute('data-key');
      spark(canvas, pick(field), 'rgb(70, 226, 192)');
    });
    spark(document.querySelector('canvas.spark[data-key="rerank_per_s"]'), pick('rerank_per_s'), 'rgb(242, 176, 105)');

    chart(q('chart-throughput'), pick('emb_per_s'), pick('rerank_per_s'));
    text('chart-window', history.length ? ('最近 ' + history.length + ' 个采样') : '等待采样');

    /* --- services --- */
    var body = q('tbl-services').querySelector('tbody');
    body.textContent = '';
    (snap.backends || []).forEach(function (backend) {
      var detail = backend.detail || {};
      var loaded = detail.loaded || {};
      var info = loaded[backend.role] || {};
      var stats = detail.stats || {};
      var totalsOf = stats.totals || {};
      var lat = stats.latency || {};
      var row = document.createElement('tr');
      cell(row, backend.role === 'embed' ? pill('embed', 'embed') : pill('rerank', 'rerank'));
      cell(row, info.name || (backend.role === 'embed' ? 'embedding model' : 'rerank model'));
      var precision = info.dtype || '—';
      if (info.int8) { precision += ' · int8×' + (info.int8_layers || 0); }
      if (backend.detail && backend.detail.health_only) { precision += ' (healthz only)'; }
      cell(row, precision);
      cell(row, fmt(totalsOf.requests), 'num');
      cell(row, lat.avg_ms ? fmt(lat.avg_ms, 1) + ' ms' : '—', 'num');
      cell(row, lat.p95_ms ? fmt(lat.p95_ms, 1) + ' ms' : '—', 'num');
      cell(row, backend.ok ? pill('ok', 'ready') : pill('bad', 'offline'));
      body.appendChild(row);
    });
    if (!(snap.backends || []).length) {
      var empty = document.createElement('tr');
      cell(empty, '—');
      cell(empty, '当前模式没有加载模型（monitor / proxy）');
      for (var i = 0; i < 5; i++) { cell(empty, '—'); }
      body.appendChild(empty);
    }

    /* --- gpus --- */
    var gpuBody = q('tbl-gpus').querySelector('tbody');
    gpuBody.textContent = '';
    gpus.forEach(function (g) {
      var row = document.createElement('tr');
      cell(row, 'GPU ' + (g.index + 1) + ' · ' + g.name);
      cell(row, fmt(g.util, 0) + ' %', 'num');
      cell(row, fmt(gb(g.mem_used_mib), 1) + ' / ' + fmt(gb(g.mem_total_mib), 1) + ' GB', 'num');
      cell(row, fmt(g.temp_c, 0) + ' °C', 'num');
      cell(row, fmt(g.power_w, 0) + ' W', 'num');
      cell(row, g.fan_pct === null ? '—' : fmt(g.fan_pct, 0) + ' %', 'num');
      cell(row, fmt(g.clock_mhz, 0) + ' MHz', 'num');
      gpuBody.appendChild(row);
    });
    if (!gpus.length) {
      var row2 = document.createElement('tr');
      cell(row2, '—');
      cell(row2, '没有可用的 GPU 传感器（CPU 部署或驱动缺失）');
      for (var j = 0; j < 5; j++) { cell(row2, '—'); }
      gpuBody.appendChild(row2);
    }
    text('gpu-count', gpus.length ? (gpus.length + ' device(s)') : 'no device');

    var procBody = q('tbl-procs').querySelector('tbody');
    procBody.textContent = '';
    (hw.apps || []).forEach(function (app) {
      var row = document.createElement('tr');
      cell(row, app.pid);
      cell(row, app.name);
      cell(row, app.role || '—');
      cell(row, fmt(gb(app.used_mib), 2) + ' GB', 'num');
      procBody.appendChild(row);
    });
    if (!(hw.apps || []).length) {
      var row3 = document.createElement('tr');
      cell(row3, '—');
      cell(row3, '没有进程占用显存');
      cell(row3, '—');
      cell(row3, '—', 'num');
      procBody.appendChild(row3);
    }

    /* --- requests --- */
    var reqBody = q('tbl-requests').querySelector('tbody');
    reqBody.textContent = '';
    var recent = snap.recent || [];
    recent.forEach(function (item) {
      var row = document.createElement('tr');
      cell(row, stamp(item.at * 1000));
      cell(row, item.endpoint.replace('/v1/', ''));
      cell(row, item.model || '—');
      cell(row, fmt(item.items), 'num');
      cell(row, fmt(item.tokens), 'num');
      cell(row, fmt(item.ms, 1) + ' ms', 'num');
      cell(row, item.status >= 400 ? pill('bad', String(item.status)) : pill('ok', String(item.status)));
      reqBody.appendChild(row);
    });
    if (!recent.length) {
      var row4 = document.createElement('tr');
      cell(row4, '—');
      cell(row4, '还没有请求');
      for (var k = 0; k < 5; k++) { cell(row4, '—'); }
      reqBody.appendChild(row4);
    }
    text('req-count', fmt((snap.totals || {}).requests) + ' total');
  }

  /* ---------- transport ---------- */

  function headers() {
    var out = {};
    if (key) { out['Authorization'] = 'Bearer ' + key; }
    return out;
  }

  function showAuth(message) {
    q('auth').classList.remove('hidden');
    text('auth-error', message || '');
    if (!message) { q('auth-error').classList.add('hidden'); }
  }

  function connect() {
    if (source) { source.close(); source = null; }
    if (timer) { clearTimeout(timer); timer = null; }

    fetch('/api/monitor', { headers: headers(), cache: 'no-store' })
      .then(function (response) {
        if (response.status === 401) {
          showAuth('key 无效或缺失');
          throw new Error('unauthorized');
        }
        if (!response.ok) { throw new Error('HTTP ' + response.status); }
        q('auth').classList.add('hidden');
        return response.json();
      })
      .then(function (snap) {
        render(snap);
        stream();
      })
      .catch(function (err) {
        var banner = q('banner');
        banner.textContent = '无法读取监控数据：' + err.message;
        banner.classList.remove('hidden');
        timer = setTimeout(connect, 4000);
      });
  }

  function stream() {
    if (typeof window.EventSource !== 'function') {
      timer = setInterval(function () {
        fetch('/api/monitor', { headers: headers(), cache: 'no-store' })
          .then(function (r) { return r.ok ? r.json() : null; })
          .then(function (snap) { if (snap) { render(snap); } });
      }, 2000);
      return;
    }
    var url = '/api/monitor/stream' + (key ? '?key=' + encodeURIComponent(key) : '');
    source = new EventSource(url);
    source.onmessage = function (event) {
      try { render(JSON.parse(event.data)); } catch (err) { /* keep the last good frame */ }
    };
    source.onerror = function () {
      if (source) { source.close(); source = null; }
      timer = setTimeout(connect, 3000);
    };
  }

  q('auth-form').addEventListener('submit', function (event) {
    event.preventDefault();
    key = q('auth-key').value.trim();
    if (key) { localStorage.setItem(KEY_ITEM, key); } else { localStorage.removeItem(KEY_ITEM); }
    q('auth').classList.add('hidden');
    connect();
  });

  q('auth-clear').addEventListener('click', function () {
    key = '';
    localStorage.removeItem(KEY_ITEM);
    q('auth-key').value = '';
  });

  q('reconnect').addEventListener('click', function () { connect(); });

  window.addEventListener('resize', function () {
    if (last) { render(last); }
  });

  connect();
}());
