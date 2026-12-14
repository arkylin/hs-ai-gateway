/* Models page: pick what runs, download new weights, watch the workers. */
(function () {
  'use strict';

  var KEY_ITEM = 'hsg_api_key';
  var key = localStorage.getItem(KEY_ITEM) || '';
  var timer = null;
  var busy = false;

  function q(id) { return document.getElementById(id); }
  function text(id, value) { var el = q(id); if (el) { el.textContent = value; } }

  function bytes(n) {
    if (typeof n !== 'number' || !isFinite(n) || n <= 0) { return '—'; }
    var units = ['B', 'KB', 'MB', 'GB', 'TB'];
    var i = 0;
    while (n >= 1024 && i < units.length - 1) { n /= 1024; i += 1; }
    return n.toFixed(n >= 100 || i === 0 ? 0 : 1) + ' ' + units[i];
  }

  function duration(seconds) {
    if (typeof seconds !== 'number' || !isFinite(seconds)) { return '—'; }
    var s = Math.max(0, Math.floor(seconds));
    if (s >= 3600) { return Math.floor(s / 3600) + 'h ' + Math.floor((s % 3600) / 60) + 'm'; }
    if (s >= 60) { return Math.floor(s / 60) + 'm ' + (s % 60) + 's'; }
    return s + 's';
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

  function button(label, cls, onClick) {
    var b = document.createElement('button');
    b.type = 'button';
    b.className = cls || 'ghost';
    b.textContent = label;
    b.style.fontSize = '11.5px';
    b.style.padding = '4px 9px';
    b.addEventListener('click', onClick);
    return b;
  }

  /* ---------- transport ---------- */

  function headers() {
    var out = { 'Content-Type': 'application/json' };
    if (key) { out.Authorization = 'Bearer ' + key; }
    return out;
  }

  function api(method, path, body) {
    var init = { method: method, headers: headers(), cache: 'no-store' };
    if (body !== undefined) { init.body = JSON.stringify(body); }
    return fetch(path, init).then(function (response) {
      if (response.status === 401) {
        showAuth('key 无效或缺失');
        throw new Error('unauthorized');
      }
      return response.text().then(function (raw) {
        var data = null;
        try { data = raw ? JSON.parse(raw) : null; } catch (err) { data = null; }
        if (!response.ok) {
          var message = (data && data.error && data.error.message) || ('HTTP ' + response.status);
          throw new Error(message);
        }
        return data;
      });
    });
  }

  function showAuth(message) {
    var overlay = q('auth');
    overlay.classList.remove('hidden');
    var el = q('auth-error');
    if (message) { el.textContent = message; el.classList.remove('hidden'); }
    else { el.classList.add('hidden'); }
  }

  /* ---------- render ---------- */

  function renderResidents(state) {
    var host = q('residents');
    host.textContent = '';
    var workers = {};
    (state.workers || []).forEach(function (w) { workers[w.role] = w; });

    ['embed', 'rerank'].forEach(function (role) {
      var resident = (state.residents || {})[role] || {};
      var worker = workers[role] || {};
      var card = document.createElement('article');
      card.className = 'card metric role-card';

      var head = document.createElement('header');
      var title = document.createElement('span');
      title.textContent = role === 'embed' ? '常驻嵌入模型' : '常驻重排模型';
      var statePill = pill(
        worker.state === 'ready' ? 'ok'
          : worker.state === 'starting' || worker.state === 'downloading' ? 'warn'
            : worker.state === 'failed' ? 'bad' : '',
        worker.state || 'stopped'
      );
      head.appendChild(title);
      head.appendChild(statePill);
      card.appendChild(head);

      var value = document.createElement('div');
      value.className = 'value accent-' + (role === 'embed' ? 'embed' : 'rerank');
      var strong = document.createElement('strong');
      strong.textContent = worker.name || resident.name || '—';
      strong.style.fontSize = '20px';
      value.appendChild(strong);
      card.appendChild(value);

      var kv = document.createElement('div');
      kv.className = 'kv';
      [['模型', resident.model || '—'],
       ['端口', worker.port ? String(worker.port) : '—'],
       ['PID', worker.pid ? String(worker.pid) : '—'],
       ['已运行', duration(worker.uptime_s)]].forEach(function (pair) {
        var item = document.createElement('span');
        item.textContent = pair[0] + ' ';
        var b = document.createElement('b');
        b.textContent = pair[1];
        item.appendChild(b);
        kv.appendChild(item);
      });
      card.appendChild(kv);

      if (worker.error) {
        var err = document.createElement('footer');
        err.className = 'error';
        err.textContent = worker.error;
        card.appendChild(err);
      }

      var row = document.createElement('div');
      row.className = 'row';

      var select = document.createElement('select');
      select.setAttribute('aria-label', role + ' 模型');
      var current = document.createElement('option');
      current.value = '';
      current.textContent = '选择已下载的模型…';
      select.appendChild(current);
      (state.models || []).forEach(function (model) {
        if (model.kind !== role && model.kind !== 'unknown') { return; }
        var option = document.createElement('option');
        option.value = model.id;
        option.textContent = model.id + '  (' + bytes(model.bytes) + ')';
        if (resident.model && (resident.model === model.path || resident.model === model.id)) {
          option.selected = true;
        }
        select.appendChild(option);
      });
      row.appendChild(select);

      row.appendChild(button('应用', 'primary', function () {
        var chosen = select.value;
        if (!chosen) { flash('先选一个已下载的模型'); return; }
        if (!window.confirm('切换 ' + role + ' 模型会重启该工作进程，期间这类请求会失败。继续？')) { return; }
        busy = true;
        api('POST', '/api/admin/activate', { role: role, model: chosen })
          .then(function () { return tick(); })
          .catch(function (err) { flash(err.message); })
          .finally(function () { busy = false; });
      }));

      row.appendChild(button('重启', 'ghost', function () {
        busy = true;
        api('POST', '/api/admin/worker/' + role + '/restart')
          .then(function () { return tick(); })
          .catch(function (err) { flash(err.message); })
          .finally(function () { busy = false; });
      }));

      card.appendChild(row);
      host.appendChild(card);
    });
  }

  function renderWorkers(state) {
    var body = q('tbl-workers').querySelector('tbody');
    body.textContent = '';
    var workers = state.workers || [];
    text('worker-note', state.controller
      ? (workers.length + ' 个受管子进程')
      : '当前进程不是 controller，无法管理模型');

    if (!workers.length) {
      var row = document.createElement('tr');
      cell(row, '—');
      cell(row, state.controller ? '尚未启动' : '不是 controller');
      for (var i = 0; i < 5; i++) { cell(row, '—'); }
      cell(row, '—');
      body.appendChild(row);
      q('logs').textContent = '';
      return;
    }

    workers.forEach(function (worker) {
      var row = document.createElement('tr');
      cell(row, pill(worker.role === 'embed' ? 'embed' : 'rerank', worker.role));
      cell(row, worker.state === 'ready' ? pill('ok', 'ready')
        : worker.state === 'starting' ? pill('warn', 'starting')
          : worker.state === 'downloading' ? pill('warn', 'downloading')
            : worker.state === 'failed' ? pill('bad', 'failed')
              : pill('', worker.state));
      cell(row, worker.name + '  ' + (worker.model || ''), 'mono');
      cell(row, String(worker.port), 'num');
      cell(row, worker.pid ? String(worker.pid) : '—', 'num');
      cell(row, duration(worker.uptime_s), 'num');
      cell(row, String(worker.restarts || 0), 'num');
      var actions = document.createElement('td');
      actions.appendChild(button('重启', 'ghost', function () {
        api('POST', '/api/admin/worker/' + worker.role + '/restart')
          .then(function () { return tick(); })
          .catch(function (err) { flash(err.message); });
      }));
      actions.appendChild(document.createTextNode(' '));
      actions.appendChild(button('停止', 'ghost', function () {
        if (!window.confirm('停止 ' + worker.role + ' worker？对应的 /v1 端点会返回 502。')) { return; }
        api('POST', '/api/admin/worker/' + worker.role + '/stop')
          .then(function () { return tick(); })
          .catch(function (err) { flash(err.message); });
      }));
      row.appendChild(actions);
      body.appendChild(row);
    });

    var logs = q('logs');
    logs.textContent = '';
    workers.forEach(function (worker) {
      var lines = worker.log || [];
      if (!lines.length) { return; }
      var wrap = document.createElement('div');
      var head = document.createElement('div');
      head.className = 'muted-sm';
      head.textContent = worker.role + ' · 最近 ' + lines.length + ' 行';
      wrap.appendChild(head);
      var pre = document.createElement('pre');
      pre.className = 'logbox';
      lines.slice(-40).forEach(function (line) {
        var span = document.createElement('div');
        if (/error|traceback|failed|exception/i.test(line)) { span.className = 'err'; }
        span.textContent = line;
        pre.appendChild(span);
      });
      wrap.appendChild(pre);
      logs.appendChild(wrap);
    });
  }

  function renderJobs(state) {
    var body = q('tbl-jobs').querySelector('tbody');
    body.textContent = '';
    var jobs = state.jobs || [];
    var running = jobs.filter(function (job) {
      return job.state === 'running' || job.state === 'queued';
    }).length;
    text('jobs-note', jobs.length
      ? (running ? running + ' 个进行中 / 共 ' + jobs.length : '共 ' + jobs.length + ' 个')
      : '暂无任务');

    jobs.forEach(function (job) {
      var row = document.createElement('tr');
      cell(row, job.repo_id, 'mono');
      cell(row, job.state === 'done' ? pill('ok', 'done')
        : job.state === 'failed' ? pill('bad', 'failed')
          : job.state === 'queued' ? pill('warn', 'queued')
            : job.state === 'canceled' ? pill('', 'canceled')
              : pill('warn', job.state));

      var progressCell = document.createElement('td');
      var bar = document.createElement('div');
      bar.className = 'progress';
      var fill = document.createElement('i');
      fill.style.width = (job.percent || 0) + '%';
      bar.appendChild(fill);
      progressCell.appendChild(bar);
      var label = document.createElement('span');
      label.textContent = job.percent === null ? '—' : job.percent + '%';
      progressCell.appendChild(label);
      row.appendChild(progressCell);

      cell(row, job.state === 'running'
        ? bytes(job.bytes_done) + ' / ' + bytes(job.bytes_total)
        : bytes(job.bytes_done || job.bytes_total), 'num');
      cell(row, duration(job.elapsed_s), 'num');

      var actions = document.createElement('td');
      if (job.state === 'running' || job.state === 'queued') {
        actions.appendChild(button('取消', 'ghost', function () {
          api('POST', '/api/admin/download/' + job.id + '/cancel')
            .then(function () { return tick(); })
            .catch(function (err) { flash(err.message); });
        }));
      } else if (job.state === 'failed') {
        actions.appendChild(button('重试', 'ghost', function () {
          api('POST', '/api/admin/download', { repo_id: job.repo_id })
            .then(function () { return tick(); })
            .catch(function (err) { flash(err.message); });
        }));
        if (job.error) {
          actions.appendChild(document.createTextNode(' ' + job.error));
          actions.className = 'error';
        }
      } else {
        actions.textContent = '—';
        actions.className = 'muted-sm';
      }
      row.appendChild(actions);
      body.appendChild(row);
    });

    if (!jobs.length) {
      var empty = document.createElement('tr');
      cell(empty, '—');
      cell(empty, '还没有下载任务');
      for (var i = 0; i < 4; i++) { cell(empty, '—'); }
      body.appendChild(empty);
    }
  }

  function renderDisk(state) {
    var body = q('tbl-disk').querySelector('tbody');
    body.textContent = '';
    var models = state.models || [];
    var total = models.reduce(function (sum, model) { return sum + (model.bytes || 0); }, 0);
    text('disk-note', models.length ? (models.length + ' 个 · ' + bytes(total)) : '空');
    text('models-dir', (state.models_dir || '—') + ' · ' + (state.device || '—'));

    models.forEach(function (model) {
      var row = document.createElement('tr');
      cell(row, model.id, 'mono');
      cell(row, model.kind === 'embed' ? pill('embed', 'embed')
        : model.kind === 'rerank' ? pill('rerank', 'rerank')
          : pill('', model.kind || '?'));
      cell(row, bytes(model.bytes), 'num');
      var actions = document.createElement('td');
      if (model.kind !== 'rerank') {
        actions.appendChild(button('嵌入', 'ghost', function () { activate('embed', model); }));
      }
      if (model.kind !== 'embed') {
        actions.appendChild(document.createTextNode(' '));
        actions.appendChild(button('重排', 'ghost', function () { activate('rerank', model); }));
      }
      row.appendChild(actions);
      body.appendChild(row);
    });

    if (!models.length) {
      var empty = document.createElement('tr');
      cell(empty, '—');
      cell(empty, '还没有模型，用上面的表单下一个');
      cell(empty, '—', 'num');
      cell(empty, '—');
      body.appendChild(empty);
    }
  }

  function activate(role, model) {
    var label = role === 'embed' ? '嵌入' : '重排';
    if (!window.confirm('把 ' + model.id + ' 设为常驻' + label + '模型？会重启该工作进程。')) { return; }
    busy = true;
    api('POST', '/api/admin/activate', { role: role, model: model.id })
      .then(function () { return tick(); })
      .catch(function (err) { flash(err.message); })
      .finally(function () { busy = false; });
  }

  function renderCatalog(state) {
    var host = q('catalog');
    host.textContent = '';
    (state.catalog || []).forEach(function (item) {
      var b = document.createElement('button');
      b.type = 'button';
      b.textContent = item.id;
      var kind = document.createElement('span');
      kind.className = 'kind';
      kind.textContent = item.kind === 'embed' ? 'embed' : 'rerank';
      b.appendChild(kind);
      if (item.note) { b.title = item.note; }
      b.addEventListener('click', function () {
        q('dl-repo').value = item.id;
        q('dl-kind').value = item.kind;
        q('dl-repo').focus();
      });
      host.appendChild(b);
    });
  }

  function render(state) {
    var service = state.service || {};
    text('brand-sub', (service.hostname || '') + ' · 模型管理');
    text('chip-mode', 'mode ' + (service.mode || '—'));
    text('chip-device', 'device ' + (state.device || '—'));
    text('foot-host', (service.hostname || '') + ' · v' + (service.version || '—') +
      ' · up ' + duration(service.uptime_s));

    var dot = q('status-dot');
    var down = (state.workers || []).filter(function (w) { return w.state !== 'ready'; });
    var ready = (state.workers || []).filter(function (w) { return w.state === 'ready'; });
    dot.className = 'dot ' + (!state.controller ? 'warn'
      : down.length ? (ready.length ? 'warn' : 'bad') : 'ok');
    dot.title = !state.controller ? 'not a controller'
      : down.length ? (down.map(function (w) { return w.role + ' ' + w.state; }).join(', '))
        : 'both workers ready';

    var banner = q('banner');
    var notes = [];
    if (!state.controller) {
      notes.push('当前进程不是 controller（用 --no-supervisor 或 systemd 启动的），' +
        '所以这里不能下载或切换模型。改用 python -m hsgateway 启动即可。');
    }
    (state.workers || []).forEach(function (w) {
      if (w.state === 'failed' && w.error) { notes.push(w.role + ' worker 启动失败：' + w.error); }
    });
    if (!(state.models || []).length && state.controller) {
      notes.push('本机还没有模型。在下面选一个下载，然后设为常驻。');
    }
    if (notes.length) {
      banner.textContent = notes.join(' ');
      banner.classList.remove('hidden');
    } else {
      banner.classList.add('hidden');
    }

    renderResidents(state);
    renderWorkers(state);
    renderJobs(state);
    renderDisk(state);
    renderCatalog(state);
  }

  function flash(message) {
    var banner = q('banner');
    banner.textContent = message;
    banner.classList.remove('hidden');
  }

  function tick() {
    return Promise.all([
      api('GET', '/api/admin/state'),
      api('GET', '/api/admin/access').catch(function (err) {
        if (err.message === 'unauthorized') { throw err; }
        return null;   // an older process may not expose it; the page still works
      })
    ]).then(function (results) {
      q('auth').classList.add('hidden');
      render(results[0]);
      if (results[1]) { renderAccess(results[1]); }
    }).catch(function (err) {
      if (err.message !== 'unauthorized') { flash('无法读取状态：' + err.message); }
    });
  }

  function loop() {
    if (timer) { clearTimeout(timer); }
    var wait = busy ? 4000 : 1500;
    timer = setTimeout(function () {
      tick().finally(loop);
    }, wait);
  }

  /* ---------- access control ---------- */

  var ips = [];
  var ipsFromEnv = false;
  var ipsLoaded = false;

  function stamp(seconds) {
    if (!seconds || !isFinite(seconds)) { return '—'; }
    var when = new Date(seconds * 1000);
    return when.toLocaleDateString() + ' ' + when.toLocaleTimeString().slice(0, 5);
  }

  function showIpError(message) {
    var el = q('ip-error');
    el.textContent = message;
    el.classList.remove('hidden');
  }

  function showKeyError(message) {
    var el = q('key-error');
    el.textContent = message;
    el.classList.remove('hidden');
  }

  function renderIps() {
    var host = q('ip-list');
    host.textContent = '';
    if (!ips.length) {
      var none = document.createElement('span');
      none.className = 'muted-sm';
      none.textContent = '未限制 — 任何来源都能访问';
      host.appendChild(none);
      return;
    }
    ips.forEach(function (value, index) {
      var b = document.createElement('button');
      b.type = 'button';
      b.className = 'ip-chip';
      b.textContent = value + ' ×';
      b.title = ipsFromEnv ? '由 HS_ALLOW_IPS 固定，改这里无效' : '点击移除';
      b.disabled = ipsFromEnv;
      b.addEventListener('click', function () {
        ips.splice(index, 1);
        renderIps();
      });
      host.appendChild(b);
    });
  }

  function renderKeys(data) {
    var body = q('tbl-keys').querySelector('tbody');
    body.textContent = '';
    var list = data.keys || [];
    if (!list.length) {
      var row = document.createElement('tr');
      var td = document.createElement('td');
      td.colSpan = 6;
      td.className = 'muted-sm';
      td.textContent = '还没有 key：任何能连到这个端口的人都能调用接口。加一个就会开始要求鉴权。';
      row.appendChild(td);
      body.appendChild(row);
      return;
    }
    list.forEach(function (item) {
      var row = document.createElement('tr');
      cell(row, item.name || '—');

      var keyCell = cell(row, '');
      var code = document.createElement('code');
      code.textContent = item.masked || '—';
      keyCell.appendChild(code);

      cell(row, (item.allowed_ips || []).length ? item.allowed_ips.join(', ') : '不限');
      cell(row, pill(item.enabled ? 'ok' : '', item.enabled ? '启用' : '停用'));
      cell(row, stamp(item.created_at));

      var ops = cell(row, '');
      ops.appendChild(button(item.enabled ? '停用' : '启用', 'ghost', function () {
        q('key-error').classList.add('hidden');
        api('PATCH', '/api/admin/keys/' + encodeURIComponent(item.id),
            { enabled: !item.enabled })
          .then(function () { return tick(); })
          .catch(function (err) { showKeyError(err.message); });
      }));
      ops.appendChild(button('删除', 'ghost', function () {
        if (!window.confirm('删除 key「' + (item.name || item.id) +
                            '」？用它调用接口的客户端会立刻 401。')) { return; }
        q('key-error').classList.add('hidden');
        api('DELETE', '/api/admin/keys/' + encodeURIComponent(item.id))
          .then(function () { return tick(); })
          .catch(function (err) { showKeyError(err.message); });
      }));
      body.appendChild(row);
    });
  }

  function renderAccess(data) {
    var enabled = (data.keys || []).filter(function (item) { return item.enabled; });
    ipsFromEnv = !!data.allow_ips_from_env;
    if (!ipsLoaded) {
      ips = (data.allow_ips || []).slice();
      ipsLoaded = true;
      renderIps();
    }
    var note = enabled.length + ' 个 key 启用 · ' + (data.allow_ips_from_env
      ? '来源 IP 由 HS_ALLOW_IPS 固定'
      : (ips.length ? ips.length + ' 条来源限制' : '来源不限'));
    text('access-note', note);

    ['ip-input', 'ip-add', 'ip-save'].forEach(function (id) {
      q(id).disabled = ipsFromEnv;
    });
    renderKeys(data);
  }

  /* ---------- events ---------- */

  q('dl-form').addEventListener('submit', function (event) {
    event.preventDefault();
    var repo = q('dl-repo').value.trim();
    if (!repo) { return; }
    q('dl-error').classList.add('hidden');
    q('dl-submit').disabled = true;
    api('POST', '/api/admin/download', { repo_id: repo, kind: q('dl-kind').value })
      .then(function () {
        q('dl-repo').value = '';
        return tick();
      })
      .catch(function (err) {
        var el = q('dl-error');
        el.textContent = err.message;
        el.classList.remove('hidden');
      })
      .finally(function () { q('dl-submit').disabled = false; });
  });

  q('refresh').addEventListener('click', function () { tick(); });

  /* --- access control --- */

  q('ip-add').addEventListener('click', function () {
    var input = q('ip-input');
    var value = input.value.trim();
    if (!value) { return; }
    q('ip-error').classList.add('hidden');
    if (ips.indexOf(value) === -1) { ips.push(value); }
    input.value = '';
    renderIps();
  });

  q('ip-input').addEventListener('keydown', function (event) {
    if (event.key === 'Enter') {
      event.preventDefault();
      q('ip-add').click();
    }
  });

  q('ip-save').addEventListener('click', function () {
    q('ip-error').classList.add('hidden');
    q('ip-save').disabled = true;
    api('PUT', '/api/admin/access', { allow_ips: ips })
      .then(function (data) {
        ips = (data.allow_ips || []).slice();
        renderIps();
        return tick();
      })
      .catch(function (err) { showIpError(err.message); })
      .finally(function () { q('ip-save').disabled = ipsFromEnv; });
  });

  q('key-create').addEventListener('click', function () {
    var raw = q('key-ips').value.trim();
    var allowed = raw ? raw.split(/[,\s]+/).filter(Boolean) : [];
    q('key-error').classList.add('hidden');
    q('key-create').disabled = true;
    api('POST', '/api/admin/keys', { name: q('key-name').value.trim(), allowed_ips: allowed })
      .then(function (created) {
        q('key-name').value = '';
        q('key-ips').value = '';
        text('key-once-name', created.name || created.id);
        q('key-once-value').textContent = created.key;
        q('key-once').classList.remove('hidden');
        return tick();
      })
      .catch(function (err) { showKeyError(err.message); })
      .finally(function () { q('key-create').disabled = false; });
  });

  function copyOnce() {
    var value = q('key-once-value').textContent || '';
    if (!value) { return; }
    var done = function () { flash('key 已复制到剪贴板'); };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(value).then(done, function () { legacyCopy(value); done(); });
    } else {
      legacyCopy(value);
      done();
    }
  }

  function legacyCopy(value) {
    var area = document.createElement('textarea');
    area.value = value;
    area.style.position = 'fixed';
    area.style.opacity = '0';
    document.body.appendChild(area);
    area.select();
    try { document.execCommand('copy'); } catch (err) { /* nothing else to try */ }
    document.body.removeChild(area);
  }

  q('key-once-copy').addEventListener('click', copyOnce);

  q('key-once-hide').addEventListener('click', function () {
    q('key-once-value').textContent = '';
    q('key-once').classList.add('hidden');
  });

  q('auth-form').addEventListener('submit', function (event) {
    event.preventDefault();
    key = q('auth-key').value.trim();
    if (key) { localStorage.setItem(KEY_ITEM, key); } else { localStorage.removeItem(KEY_ITEM); }
    q('auth').classList.add('hidden');
    tick();
  });

  q('auth-clear').addEventListener('click', function () {
    key = '';
    localStorage.removeItem(KEY_ITEM);
    q('auth-key').value = '';
  });

  document.addEventListener('visibilitychange', function () {
    if (!document.hidden) { tick(); }
  });

  tick().finally(loop);
}());
