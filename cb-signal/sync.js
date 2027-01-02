// 我的结算跨设备同步：记录存到你自己账号的私密 Gist；令牌只保存在本机浏览器。
// 用法：在页面脚本之后引入 <script src="sync.js" data-key="cb3Trades"></script>
(function () {
  var KEY = document.currentScript.getAttribute('data-key');
  var FILE = KEY + '.json', TOKEN = 'cbSyncToken';
  var GIST = 'cbSyncGist_' + KEY, DELS = KEY + '_del';
  var DEL = JSON.parse(localStorage.getItem(DELS) || '{}');
  var chain = Promise.resolve(), timer = null, last = null, lastAt = 0;

  function id(x) { return x.d + '|' + x.code; }
  function saveDel() { localStorage.setItem(DELS, JSON.stringify(DEL)); }
  function pack(tr, del) {
    var t = tr.slice().sort(function (a, b) { return id(a) < id(b) ? -1 : 1; }).map(function (x) {
      return {d: x.d, code: x.code, name: x.name, sym: x.sym, pos: x.pos == null ? null : x.pos,
              b: x.b == null ? null : x.b, s: x.s == null ? null : x.s, u: x.u || 0};
    });
    var d = {};
    Object.keys(del).sort().forEach(function (k) { d[k] = del[k]; });
    return JSON.stringify({v: 1, trades: t, del: d});
  }
  // 同一笔取最后修改的一方；删除时间不早于记录修改时间则视为已删除
  function merge(remote) {
    var m = {}, rd = remote.del || {};
    Object.keys(rd).forEach(function (k) { DEL[k] = Math.max(DEL[k] || 0, rd[k]); });
    TR.concat(remote.trades || []).forEach(function (x) {
      var k = id(x), o = m[k];
      if (!o) { m[k] = x; return; }
      var n = (x.u || 0) > (o.u || 0) ? x : o, p = n === x ? o : x;
      if (n.b == null) n.b = p.b;
      if (n.s == null) n.s = p.s;
      m[k] = n;
    });
    return Object.keys(m).filter(function (k) { return !(DEL[k] && DEL[k] >= (m[k].u || 0)); })
      .map(function (k) { return m[k]; });
  }

  function gh(path, method, body) {
    return fetch('https://api.github.com' + path, {
      method: method || 'GET', cache: 'no-store',
      headers: {Authorization: 'Bearer ' + localStorage.getItem(TOKEN), Accept: 'application/vnd.github+json'},
      body: body ? JSON.stringify(body) : undefined
    }).then(function (r) {
      if (!r.ok) { var e = new Error(r.status); e.status = r.status; throw e; }
      return r.json();
    });
  }
  function findGist() {
    var g = localStorage.getItem(GIST);
    if (g) return Promise.resolve(g);
    return gh('/gists?per_page=100').then(function (list) {
      var hit = list.filter(function (x) { return x.files[FILE]; })
        .sort(function (a, b) { return a.created_at < b.created_at ? -1 : 1; })[0];
      if (hit) return hit;
      var files = {};
      files[FILE] = {content: pack(TR, DEL)};
      return gh('/gists', 'POST', {description: '转债页面“我的结算”（页面自动同步）', public: false, files: files});
    }).then(function (x) { localStorage.setItem(GIST, x.id); return x.id; });
  }
  function once() {
    return findGist().then(function (gid) {
      return gh('/gists/' + gid).then(function (g) {
        var f = g.files[FILE];
        if (!f) { var e = new Error(404); e.status = 404; throw e; }
        var content = f.content, remote = JSON.parse(content);
        var before = pack(TR, {});
        TR = merge(remote);
        localStorage.setItem(KEY, JSON.stringify(TR));
        saveDel();
        var merged = pack(TR, DEL);
        last = merged;
        if (pack(TR, {}) !== before) { mine(); drawAgain(); }
        if (merged === content) return;
        var files = {};
        files[FILE] = {content: merged};
        return gh('/gists/' + gid, 'PATCH', {files: files});
      });
    });
  }
  function sync() {
    if (!localStorage.getItem(TOKEN)) return chain;
    status('同步中…');
    chain = chain.then(once).catch(function (e) {
      if (e.status !== 404) throw e;
      localStorage.removeItem(GIST);  // Gist 被删：重新查找或新建
      return once();
    }).then(function () {
      lastAt = Date.now();
      var t = new Date();
      status('☁ 已同步 ' + ('0' + t.getHours()).slice(-2) + ':' + ('0' + t.getMinutes()).slice(-2));
    }).catch(function (e) {
      last = null;
      status('同步失败：' + (e.status === 401 ? '令牌无效或过期' : e.status === 403 || e.status === 404 ? '令牌缺少 Gists 权限'
        : e.status ? 'GitHub 返回 ' + e.status : '网络不通，稍后重试'));
    });
    return chain;
  }
  function schedule() {
    clearTimeout(timer);
    timer = setTimeout(sync, 1500);
  }

  var _save = window.saveTR, _tick = window.tick, _untick = window.untick;
  window.saveTR = function () {
    _save();
    if (pack(TR, DEL) !== last) schedule();
  };
  window.tick = function (code, name, sym, d, on) {
    _tick.apply(this, arguments);
    var k = d + '|' + code;
    if (on) {
      TR.forEach(function (x) { if (id(x) === k) x.u = Date.now(); });
      _save();
    } else {
      DEL[k] = Date.now();
      saveDel();
    }
    schedule();
  };
  window.untick = function (i) {
    var x = TR[i];
    _untick(i);
    if (TR.indexOf(x) < 0) { DEL[id(x)] = Date.now(); saveDel(); schedule(); }
  };

  function status(s) {
    var el = document.getElementById('syncst');
    if (el) el.textContent = s;
  }
  function setup() {
    var on = !!localStorage.getItem(TOKEN);
    var v = prompt(on ? '本机已开启同步。粘贴新令牌可更换；输入 off 关闭本机同步；直接确定则立即同步。'
      : '粘贴 GitHub 令牌（只需 Gists 读写权限）。令牌只保存在本机浏览器。', '');
    if (v === null) return;
    v = v.trim();
    if (v === 'off') { localStorage.removeItem(TOKEN); localStorage.removeItem(GIST); status(''); return; }
    if (v) { localStorage.setItem(TOKEN, v); localStorage.removeItem(GIST); }
    sync();
  }

  var head = document.getElementById('mine').previousElementSibling.querySelector('small');
  var line = document.createElement('div'), a = document.createElement('a'), st = document.createElement('span');
  a.id = 'synclink';
  a.textContent = '跨设备同步';
  a.style.cssText = 'color:#2a5298;cursor:pointer;text-decoration:underline';
  a.onclick = setup;
  st.id = 'syncst';
  st.style.marginLeft = '6px';
  line.appendChild(a);
  line.appendChild(st);
  head.style.textAlign = 'right';
  head.appendChild(line);

  document.addEventListener('visibilitychange', function () {
    if (!document.hidden && Date.now() - lastAt > 6e4) sync();
  });
  sync();
})();
