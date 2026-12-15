/* HS AI Gateway monitor: one snapshot per second, hand-drawn on canvas.
   No dependencies, no build step. Frames from /api/monitor/stream carry a single
   point; the page keeps its own ring so the socket stays at ~20 KB/s. */
(function () {
  'use strict';

  var KEY_ITEM = 'hsg_api_key';
  var THEME_ITEM = 'hsg_theme';
  var TREND_POINTS = 30;          // 30 samples ≈ 30 s at the default interval

  var key = localStorage.getItem(KEY_ITEM) || '';
  var source = null;
  var last = null;
  var timer = null;
  var ring = [];
  var ringCap = 180;
  var chartData = null;           // points for the throughput chart + hover state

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

  /** Set a metric number, flashing it when the value actually changed. */
  function number(id, value) {
    var el = q(id);
    if (!el) { return; }
    var next = String(value);
    if (el.textContent === next) { return; }
    el.textContent = next;
    el.classList.remove('tick');
    void el.offsetWidth;          // restart the animation
    el.classList.add('tick');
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

  function stamp(at, withSeconds) {
    var d = new Date(at);
    var pad = function (n) { return n < 10 ? '0' + n : '' + n; };
    var base = pad(d.getHours()) + ':' + pad(d.getMinutes());
    return withSeconds === false ? base : base + ':' + pad(d.getSeconds());
  }

  /* ---------- palette ---------- */

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function palette() {
    return {
      text: cssVar('--text'), muted: cssVar('--muted'), dim: cssVar('--dim'),
      grid: cssVar('--grid'), line: cssVar('--line'), card: cssVar('--card'),
      embed: cssVar('--c-embed'), rerank: cssVar('--c-rerank'),
      other: cssVar('--seg-other'), free: cssVar('--seg-free')
    };
  }

  /** 'rgb(70, 226, 192)' or '#46e2c0' → 'rgba(..., a)'. */
  function alpha(color, a) {
    var hex = color.replace('#', '').trim();
    if (hex.length === 3) { hex = hex[0] + hex[0] + hex[1] + hex[1] + hex[2] + hex[2]; }
    if (hex.length === 6) {
      var n = parseInt(hex, 16);
      return 'rgba(' + ((n >> 16) & 255) + ', ' + ((n >> 8) & 255) + ', ' + (n & 255) + ', ' + a + ')';
    }
    if (color.indexOf('rgb') === 0) {
      return color.replace('rgb(', 'rgba(').replace(')', ', ' + a + ')');
    }
    return color;
  }

  /* ---------- canvas ---------- */

  function prep(canvas) {
    var dpr = window.devicePixelRatio || 1;
    var w = canvas.clientWidth || (canvas.parentNode && canvas.parentNode.clientWidth) || 300;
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
    var pad = 5;
    var step = w / (pts.length - 1);
    var at = function (i) { return h - pad - ((pts[i] - min) / (max - min)) * (h - pad * 2); };

    ctx.beginPath();
    for (var i = 0; i < pts.length; i++) {
      var x = i * step;
      if (i === 0) { ctx.moveTo(x, at(i)); } else { ctx.lineTo(x, at(i)); }
    }
    ctx.lineWidth = 1.7;
    ctx.strokeStyle = color;
    ctx.lineJoin = 'round';
    ctx.stroke();

    ctx.lineTo(w, h);
    ctx.lineTo(0, h);
    ctx.closePath();
    var grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, alpha(color, 0.22));
    grad.addColorStop(1, alpha(color, 0));
    ctx.fillStyle = grad;
    ctx.fill();

    // last point, so a flat line still shows where "now" is
    ctx.beginPath();
    ctx.arc(w - 1.5, at(pts.length - 1), 2.1, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
  }

  function donut(canvas, segments, colors) {
    if (!canvas) { return; }
    var box = prep(canvas);
    var ctx = box.ctx;
    var cx = box.w / 2;
    var cy = box.h / 2;
    var r = Math.min(box.w, box.h) / 2 - 9;
    var total = 0;
    segments.forEach(function (s) { total += Math.max(0, s.value || 0); });
    var used = total > 0 ? segments.reduce(function (acc, s) {
      return acc + (s.free ? 0 : Math.max(0, s.value || 0));
    }, 0) : 0;

    // track
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.lineWidth = 13;
    ctx.strokeStyle = colors.free;
    ctx.stroke();

    var start = -Math.PI / 2;
    var span = total > 0 ? used / total : 0;
    segments.forEach(function (s) {
      if (s.free || !s.value || total <= 0) { return; }
      var sweep = (s.value / total) * Math.PI * 2;
      if (sweep <= 0) { return; }
      ctx.beginPath();
      ctx.arc(cx, cy, r, start, start + sweep - 0.012, false);
      ctx.lineWidth = 13;
      ctx.strokeStyle = s.color;
      ctx.lineCap = 'butt';
      ctx.stroke();
      start += sweep;
    });
    return span;
  }

  function drawThroughput(hoverIndex) {
    var canvas = q('chart-throughput');
    if (!canvas || !chartData) { return; }
    var C = palette();
    var box = prep(canvas);
    var ctx = box.ctx;
    var w = box.w, h = box.h;
    var left = 34, right = 8, top = 8, bottom = 20;
    var plotW = w - left - right;
    var plotH = h - top - bottom;
    var pts = chartData.points;
    var all = [];
    pts.forEach(function (p) { all.push(p.emb, p.rerank); });
    all = numbers(all);
    var max = all.length ? Math.max.apply(null, all) : 1;
    if (max <= 0) { max = 1; }
    max = max * 1.15;

    ctx.font = '10px ui-monospace, monospace';
    ctx.fillStyle = C.dim;
    ctx.strokeStyle = C.grid;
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

    if (pts.length >= 2) {
      var step = plotW / (pts.length - 1);
      var series = [
        { values: pts.map(function (p) { return p.emb; }), color: C.embed },
        { values: pts.map(function (p) { return p.rerank; }), color: C.rerank }
      ];
      series.forEach(function (s) {
        var clean = numbers(s.values);
        if (clean.length < 2) { return; }
        ctx.beginPath();
        s.values.forEach(function (v, i) {
          var value = typeof v === 'number' && isFinite(v) ? v : 0;
          var x = left + i * step;
          var yy = top + plotH - (value / max) * plotH;
          if (i === 0) { ctx.moveTo(x, yy); } else { ctx.lineTo(x, yy); }
        });
        ctx.lineWidth = 1.8;
        ctx.strokeStyle = s.color;
        ctx.lineJoin = 'round';
        ctx.stroke();
      });

      // x axis: first / middle / last timestamp
      [0, Math.floor((pts.length - 1) / 2), pts.length - 1].forEach(function (i, n) {
        if (i < 0) { return; }
        var x = left + i * step;
        var txt = stamp(pts[i].t * 1000, false);
        ctx.fillStyle = C.dim;
        var width = ctx.measureText(txt).width;
        var align = n === 0 ? 0 : (n === 1 ? width / 2 : width);
        ctx.fillText(txt, Math.min(w - right - width, Math.max(left, x - align)), h - 6);
      });

      if (typeof hoverIndex === 'number' && hoverIndex >= 0 && hoverIndex < pts.length) {
        var hx = left + hoverIndex * step;
        ctx.beginPath();
        ctx.moveTo(hx, top);
        ctx.lineTo(hx, top + plotH);
        ctx.strokeStyle = alpha(C.muted, 0.45);
        ctx.lineWidth = 1;
        ctx.stroke();
        [{ v: pts[hoverIndex].emb, c: C.embed }, { v: pts[hoverIndex].rerank, c: C.rerank }].forEach(function (p) {
          var value = typeof p.v === 'number' && isFinite(p.v) ? p.v : 0;
          var yy = top + plotH - (value / max) * plotH;
          ctx.beginPath();
          ctx.arc(hx, yy, 3, 0, Math.PI * 2);
          ctx.fillStyle = p.c;
          ctx.fill();
        });
      }
    }
  }

  /* ---------- history ---------- */

  function addSample(snap) {
    if (snap.history_cap) { ringCap = snap.history_cap; }
    if (snap.history) {
      ring = snap.history.slice(-ringCap);
      return;
    }
    if (!snap.latest) { return; }
    if (ring.length && ring[ring.length - 1].t === snap.latest.t) { return; }
    ring.push(snap.latest);
    while (ring.length > ringCap) { ring.shift(); }
  }

  function seriesOf(field) {
    return ring.map(function (s) { return s[field]; });
  }

  function windowStats(field, unit, digits) {
    var vals = numbers(seriesOf(field));
    if (!vals.length) { return ''; }
    var min = Math.min.apply(null, vals);
    var max = Math.max.apply(null, vals);
    var sum = vals.reduce(function (a, b) { return a + b; }, 0);
    return '均 ' + fmt(sum / vals.length, digits) + unit +
      ' · 峰 ' + fmt(max, digits) + unit +
      ' · 谷 ' + fmt(min, digits) + unit;
  }

  function trend(field, unit) {
    var vals = seriesOf(field);
    // only once the window actually spans TREND_POINTS; before that the first
    // samples (often 0 right after a start) would produce a wild number
    if (vals.length <= TREND_POINTS) { return null; }
    var now = vals[vals.length - 1];
    var at = Math.max(0, vals.length - 1 - TREND_POINTS);
    var base = vals[at];
    if (typeof now !== 'number' || typeof base !== 'number' || !isFinite(now) || !isFinite(base)) {
      return null;
    }
    var delta = now - base;
    if (Math.abs(delta) < 1e-9) { return null; }
    var text2 = (delta > 0 ? '↑ ' : '↓ ') + fmt(Math.abs(delta), Math.abs(delta) < 10 ? 1 : 0) + (unit || '');
    return { cls: delta > 0 ? 'up' : 'down', text: text2 };
  }

  function setTrend(id, field, unit) {
    var el = q(id);
    if (!el) { return; }
    var t = trend(field, unit);
    el.className = 'trend' + (t ? ' ' + t.cls : '');
    el.textContent = t ? t.text : '';
    el.title = t ? ('与 ' + TREND_POINTS + ' 秒前相比') : '';
  }

  /* ---------- hero ---------- */

  function workerState(worker) {
    var map = { ready: ['ok', 'ready'], starting: ['warn', 'starting'],
      downloading: ['warn', 'downloading'], failed: ['bad', 'failed'], stopped: ['', 'stopped'] };
    return map[worker.state] || ['', worker.state || '—'];
  }

  function renderHero(snap) {
    var hw = snap.hardware || {};
    var workers = snap.workers || [];
    var backends = snap.backends || [];
    var totals = snap.totals || {};
    var rates = snap.rates || {};
    var latency = snap.latency || {};
    var service = snap.service || {};

    var stateEl = q('hero-state');
    var state = ['', '—'];
    if (workers.length) {
      var bad = workers.filter(function (w) { return w.state === 'failed'; });
      var busy = workers.filter(function (w) { return w.state === 'starting' || w.state === 'downloading'; });
      var ready = workers.filter(function (w) { return w.state === 'ready'; });
      if (bad.length) { state = ['bad', bad.length + ' 个 worker 失败']; }
      else if (busy.length) { state = ['warn', '启动中 · ' + busy.length + '/' + workers.length]; }
      else if (ready.length === workers.length) { state = ['ok', '运行中']; }
      else { state = ['', '已停止']; }
    } else if (backends.length) {
      var down = backends.filter(function (b) { return !b.ok; });
      if (!down.length) { state = ['ok', '运行中']; }
      else if (down.length === backends.length) { state = ['bad', '全部离线']; }
      else { state = ['warn', down.length + ' 个后端离线']; }
    } else {
      state = ['', '仅监控（此进程不接后端）'];
    }
    stateEl.className = 'state-pill ' + state[0];
    stateEl.textContent = state[1];
    text('hero-since', service.uptime_s ? '已运行 ' + uptime(service.uptime_s) : '');

    text('hero-rps', fmt(rates.requests_per_s, 2) + ' /s');
    text('hero-p95', latency.p95_ms ? fmt(latency.p95_ms, 0) + ' ms' : '—');
    text('hero-total', fmt(totals.requests));

    var host = q('hero-models');
    host.textContent = '';
    var entries = workers.length ? workers.map(function (w) {
      return {
        role: w.role, name: w.name || w.model || '—', precision: w.port ? 'port ' + w.port : '',
        state: workerState(w)
      };
    }) : backends.map(function (b) {
      var detail = b.detail || {};
      var info = (detail.loaded || {})[b.role] || {};
      return {
        role: b.role, name: info.name || (b.role + ' worker'),
        precision: info.dtype || (b.ok ? '' : 'unreachable'),
        state: b.ok ? ['ok', 'ready'] : ['bad', 'offline']
      };
    });
    entries.forEach(function (entry) {
      var wrap = document.createElement('span');
      wrap.className = 'model-pill';
      var role = document.createElement('span');
      role.className = 'role';
      role.textContent = entry.role;
      var name = document.createElement('span');
      name.className = 'name';
      name.textContent = entry.name;
      wrap.appendChild(role);
      wrap.appendChild(name);
      if (entry.precision) {
        var prec = document.createElement('span');
        prec.className = 'prec';
        prec.textContent = entry.precision;
        wrap.appendChild(prec);
      }
      var st = document.createElement('span');
      st.className = 'st ' + entry.state[0];
      st.textContent = entry.state[1];
      wrap.appendChild(st);
      host.appendChild(wrap);
    });

    // VRAM composition: what the two models hold, what else, what is free
    var vram = hw.vram || {};
    var apps = hw.apps || [];
    var embedMib = 0, rerankMib = 0;
    apps.forEach(function (app) {
      if (app.role === 'embed') { embedMib += app.used_mib || 0; }
      else if (app.role === 'rerank') { rerankMib += app.used_mib || 0; }
    });
    var usedMib = typeof vram.used_mib === 'number' ? vram.used_mib : 0;
    var totalMib = typeof vram.total_mib === 'number' ? vram.total_mib : 0;
    var otherMib = Math.max(0, usedMib - embedMib - rerankMib);
    var freeMib = Math.max(0, totalMib - usedMib);

    var bar = q('hero-vram-bar');
    bar.textContent = '';
    [['s-embed', embedMib], ['s-rerank', rerankMib], ['s-other', otherMib]].forEach(function (pair) {
      var seg = document.createElement('i');
      seg.className = pair[0];
      seg.style.width = (totalMib > 0 ? (pair[1] / totalMib) * 100 : 0) + '%';
      bar.appendChild(seg);
    });

    var legend = q('hero-vram-legend');
    legend.textContent = '';
    [
      ['embed', 'embed', embedMib],
      ['rerank', 'rerank', rerankMib],
      ['other', '其他', otherMib],
      ['free', '空闲', freeMib]
    ].forEach(function (row) {
      var item = document.createElement('span');
      item.className = 'item';
      var sw = document.createElement('i');
      sw.className = 'swatch ' + row[0];
      item.appendChild(sw);
      var label = document.createElement('span');
      label.textContent = row[1];
      item.appendChild(label);
      var value = document.createElement('b');
      value.textContent = totalMib > 0 ? fmt(gb(row[2]), 2) + ' GB' : '—';
      item.appendChild(value);
      legend.appendChild(item);
    });

    return { embedMib: embedMib, rerankMib: rerankMib, otherMib: otherMib,
      freeMib: freeMib, usedMib: usedMib, totalMib: totalMib };
  }

  /* ---------- metrics ---------- */

  function renderMetrics(snap) {
    var hw = snap.hardware || {};
    var gpus = hw.gpus || [];
    var gpu = gpus[0] || {};
    var cpu = hw.cpu || {};
    var mem = hw.memory || {};
    var rates = snap.rates || {};
    var totals = snap.totals || {};
    var latency = snap.latency || {};
    var C = palette();

    number('m-gpu-util', fmt(gpu.util, 0));
    text('gpu-name', gpu.name || 'no GPU');
    text('f-gpu-util', gpu.clock_mhz ? ('core ' + fmt(gpu.clock_mhz, 0) + ' MHz') : '—');

    number('m-vram', fmt(gb(hw.vram ? hw.vram.used_mib : null), 1));
    text('vram-total', fmt(gb(hw.vram ? hw.vram.total_mib : null), 1) + ' GB total');
    var vramPct = hw.vram && hw.vram.percent ? hw.vram.percent : 0;
    var vramBar = q('bar-vram');
    vramBar.style.width = Math.min(100, vramPct) + '%';
    vramBar.className = vramPct > 92 ? 'bad' : (vramPct > 75 ? 'warn' : '');
    text('f-vram', fmt(vramPct, 0) + '% used · ' + fmt(gb(hw.vram ? hw.vram.total_mib - hw.vram.used_mib : null), 1) + ' GB free');

    number('m-temp', fmt(gpu.temp_c, 0));
    text('temp-note', gpu.fan_pct === null || gpu.fan_pct === undefined
      ? '—' : ('fan ' + fmt(gpu.fan_pct, 0) + '%'));
    text('f-temp', gpu.clock_mhz ? ('core ' + fmt(gpu.clock_mhz, 0) + ' MHz') : '—');

    number('m-power', fmt(gpu.power_w, 0));
    text('power-limit', gpu.power_limit_w ? ('/ ' + fmt(gpu.power_limit_w, 0) + ' W') : '—');
    text('f-power', gpu.power_w && gpu.power_limit_w
      ? (fmt((gpu.power_w / gpu.power_limit_w) * 100, 0) + '% of the board limit') : '—');

    number('m-cpu', fmt(cpu.percent, 0));
    text('cpu-cores', (cpu.cores || '—') + ' cores');
    q('bar-cpu').style.width = Math.min(100, cpu.percent || 0) + '%';
    text('f-cpu', cpu.load1 !== null && cpu.load1 !== undefined ? ('load ' + fmt(cpu.load1, 2)) : '—');

    number('m-ram', fmt(gb(mem.used_mib), 1));
    text('ram-total', fmt(gb(mem.total_mib), 1) + ' GB total');
    q('bar-ram').style.width = Math.min(100, mem.percent || 0) + '%';
    text('f-ram', fmt(mem.percent, 0) + '% · disk ' + fmt((hw.disk || {}).read_mib_s, 1) + ' MB/s');

    number('m-emb', fmt(rates.embeddings_per_s, 1));
    number('m-rerank', fmt(rates.rerank_docs_per_s, 1));
    text('f-emb', fmt(totals.requests, 0) + ' requests total');
    text('f-rerank', 'p95 ' + (latency.p95_ms ? fmt(latency.p95_ms, 1) + ' ms' : '—'));

    // per-window stats under each card
    text('s-gpu_util', windowStats('gpu_util', '%', 0));
    text('s-vram_used_mib', windowStats('vram_used_mib', ' MiB', 0));
    text('s-gpu_temp', windowStats('gpu_temp', '°C', 0));
    text('s-power_w', windowStats('power_w', ' W', 0));
    text('s-cpu', windowStats('cpu', '%', 0));
    text('s-ram_percent', windowStats('ram_percent', '%', 0));
    text('s-emb_per_s', windowStats('emb_per_s', '/s', 1));
    text('s-rerank_per_s', windowStats('rerank_per_s', '/s', 1));

    setTrend('t-gpu-util', 'gpu_util', '%');
    setTrend('t-vram', 'vram_used_mib', ' MiB');
    setTrend('t-gpu_temp', 'gpu_temp', '°');
    setTrend('t-power_w', 'power_w', ' W');
    setTrend('t-cpu', 'cpu', '%');
    setTrend('t-ram', 'ram_percent', '%');
    setTrend('t-emb', 'emb_per_s', '');
    setTrend('t-rerank', 'rerank_per_s', '');

    document.querySelectorAll('canvas.spark').forEach(function (canvas) {
      var field = canvas.getAttribute('data-key');
      var colorName = canvas.getAttribute('data-color') || '--c-gpu';
      spark(canvas, seriesOf(field), cssVar(colorName) || C.embed);
    });
  }

  /* ---------- donut + chart ---------- */

  function renderDonut(composition) {
    var canvas = q('chart-vram');
    if (!canvas) { return; }
    var C = palette();
    var segments = [
      { value: composition.embedMib, color: C.embed, label: 'embed' },
      { value: composition.rerankMib, color: C.rerank, label: 'rerank' },
      { value: composition.otherMib, color: C.other, label: '其他' },
      { value: composition.freeMib, color: C.free, free: true }
    ];
    donut(canvas, segments, C);

    var pct = composition.totalMib > 0 ? (composition.usedMib / composition.totalMib) * 100 : 0;
    text('donut-pct', fmt(pct, 0) + '%');
    text('vram-note', fmt(gb(composition.usedMib), 2) + ' / ' + fmt(gb(composition.totalMib), 1) + ' GB');

    var legend = q('vram-legend');
    legend.textContent = '';
    segments.forEach(function (seg) {
      var item = document.createElement('span');
      item.className = 'item';
      var sw = document.createElement('i');
      sw.className = 'swatch ' + (seg.free ? 'free' : (seg.label === 'embed' ? 'embed' : (seg.label === 'rerank' ? 'rerank' : 'other')));
      item.appendChild(sw);
      var label = document.createElement('span');
      label.textContent = seg.label === 'free' ? '空闲' : seg.label;
      item.appendChild(label);
      var value = document.createElement('b');
      var share = composition.totalMib > 0 ? (seg.value / composition.totalMib) * 100 : 0;
      value.textContent = fmt(gb(seg.value), 2) + ' GB · ' + fmt(share, 0) + '%';
      item.appendChild(value);
      legend.appendChild(item);
    });
  }

  function renderChart() {
    chartData = {
      points: ring.map(function (s) {
        return { t: s.t, emb: s.emb_per_s, rerank: s.rerank_per_s };
      })
    };
    drawThroughput(null);
    text('chart-window', ring.length ? ('最近 ' + ring.length + ' 个采样') : '等待采样');
  }

  /* ---------- tables ---------- */

  function renderTables(snap) {
    var body = q('tbl-services').querySelector('tbody');
    body.textContent = '';
    (snap.backends || []).forEach(function (backend) {
      var detail = backend.detail || {};
      var info = (detail.loaded || {})[backend.role] || {};
      var stats = detail.stats || {};
      var totalsOf = stats.totals || {};
      var lat = stats.latency || {};
      var row = document.createElement('tr');
      cell(row, backend.role === 'embed' ? pill('embed', 'embed') : pill('rerank', 'rerank'));
      cell(row, info.name || (backend.role === 'embed' ? 'embedding model' : 'rerank model'));
      var precision = info.dtype || '—';
      if (info.int8) { precision += ' · int8×' + (info.int8_layers || 0); }
      if (detail.health_only) { precision += ' (healthz only)'; }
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

    var gpus = (snap.hardware || {}).gpus || [];
    var gpuBody = q('tbl-gpus').querySelector('tbody');
    gpuBody.textContent = '';
    gpus.forEach(function (g) {
      var row = document.createElement('tr');
      cell(row, 'GPU ' + (g.index + 1) + ' · ' + g.name);
      cell(row, fmt(g.util, 0) + ' %', 'num');
      cell(row, fmt(gb(g.mem_used_mib), 1) + ' / ' + fmt(gb(g.mem_total_mib), 1) + ' GB', 'num');
      cell(row, fmt(g.temp_c, 0) + ' °C', 'num');
      cell(row, fmt(g.power_w, 0) + ' W', 'num');
      cell(row, g.fan_pct === null || g.fan_pct === undefined ? '—' : fmt(g.fan_pct, 0) + ' %', 'num');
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

    var apps = (snap.hardware || {}).apps || [];
    var procBody = q('tbl-procs').querySelector('tbody');
    procBody.textContent = '';
    apps.forEach(function (app) {
      var row = document.createElement('tr');
      cell(row, app.pid);
      cell(row, app.name);
      cell(row, app.role || '—');
      cell(row, fmt(gb(app.used_mib), 2) + ' GB', 'num');
      procBody.appendChild(row);
    });
    if (!apps.length) {
      var row3 = document.createElement('tr');
      cell(row3, '—');
      cell(row3, '没有进程占用显存');
      cell(row3, '—');
      cell(row3, '—', 'num');
      procBody.appendChild(row3);
    }

    var recent = snap.recent || [];
    var reqBody = q('tbl-requests').querySelector('tbody');
    reqBody.textContent = '';
    recent.forEach(function (item) {
      var row = document.createElement('tr');
      cell(row, stamp(item.at * 1000));
      cell(row, (item.endpoint || '').replace('/v1/', ''));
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
    text('req-count', recent.length ? (recent.length + ' 条 · 共 ' + fmt((snap.totals || {}).requests)) : '0 条');
  }

  /* ---------- render ---------- */

  function render(snap) {
    last = snap;
    addSample(snap);
    var service = snap.service || {};
    text('brand-sub', (service.hostname || '') + ' · ' + (service.mode || '') + ' · pid ' + (service.pid || '—'));
    text('chip-mode', 'mode ' + (service.mode || '—'));
    text('chip-version', 'v' + (service.version || '—'));
    text('chip-uptime', 'up ' + uptime(service.uptime_s));
    text('foot-host', (service.hostname || '') + ' · ' + (service.name || 'hs-ai-gateway'));

    var totals = snap.totals || {};
    text('foot-totals', 'requests ' + fmt(totals.requests) + ' · items ' + fmt(totals.items) +
      ' · tokens ' + fmt(totals.tokens) + ' · since ' + (totals.since ? stamp(totals.since * 1000, false) : '—'));

    var backends = snap.backends || [];
    var down = backends.filter(function (b) { return !b.ok; });
    var dot = q('status-dot');
    dot.className = 'dot ' + (down.length ? (down.length === backends.length ? 'bad' : 'warn') : 'ok');
    dot.title = down.length
      ? ('后端离线: ' + down.map(function (b) { return b.role; }).join(', '))
      : 'all backends healthy';

    var banner = q('banner');
    var notes = [];
    var hw = snap.hardware || {};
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

    var composition = renderHero(snap);
    renderMetrics(snap);
    renderDonut(composition);
    renderChart();
    renderTables(snap);
  }

  /* ---------- transport ---------- */

  function headers() {
    var out = {};
    if (key) { out['Authorization'] = 'Bearer ' + key; }
    return out;
  }

  function showAuth(message) {
    q('auth').classList.remove('hidden');
    var el = q('auth-error');
    el.textContent = message || '';
    el.classList.toggle('hidden', !message);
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
        if (err.message === 'unauthorized') { return; }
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

  /* ---------- interactions ---------- */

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

  q('theme-toggle').addEventListener('click', function () {
    var next = document.documentElement.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', next);
    try { localStorage.setItem(THEME_ITEM, next); } catch (err) { /* private mode */ }
    if (last) { render(last); }
  });

  q('req-toggle').addEventListener('click', function () {
    var wrap = q('req-wrap');
    var open = wrap.classList.toggle('expanded');
    this.textContent = open ? '收起' : '展开全部';
  });

  var tip = q('chart-tip');
  q('chart-throughput').addEventListener('mousemove', function (event) {
    if (!chartData || chartData.points.length < 2) { return; }
    var canvas = q('chart-throughput');
    var box = canvas.getBoundingClientRect();
    var left = 34;
    var right = 8;
    var plotW = box.width - left - right;
    var x = event.clientX - box.left;
    if (x < left || x > left + plotW) { tip.classList.add('hidden'); drawThroughput(null); return; }
    var ratio = (x - left) / plotW;
    var index = Math.round(ratio * (chartData.points.length - 1));
    index = Math.max(0, Math.min(chartData.points.length - 1, index));
    var point = chartData.points[index];
    drawThroughput(index);
    tip.innerHTML = '';
    var head = document.createElement('div');
    head.className = 't';
    head.textContent = stamp(point.t * 1000);
    tip.appendChild(head);
    [['嵌入', point.emb, 'var(--c-embed)'], ['重排', point.rerank, 'var(--c-rerank)']].forEach(function (row) {
      var line = document.createElement('div');
      line.className = 'row';
      var label = document.createElement('span');
      label.style.color = row[2];
      label.textContent = row[0];
      var value = document.createElement('b');
      value.textContent = fmt(row[1], 1) + ' /s';
      line.appendChild(label);
      line.appendChild(value);
      tip.appendChild(line);
    });
    tip.classList.remove('hidden');
    tip.style.left = (left + ratio * plotW) + 'px';
    tip.style.top = (event.clientY - box.top) + 'px';
  });
  q('chart-throughput').addEventListener('mouseleave', function () {
    tip.classList.add('hidden');
    drawThroughput(null);
  });

  window.addEventListener('resize', function () {
    if (last) { render(last); }
  });

  connect();
}());
