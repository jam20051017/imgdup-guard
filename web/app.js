const $ = (s) => document.querySelector(s);
const el = (t, c, h) => { const n = document.createElement(t); if (c) n.className = c; if (h != null) n.innerHTML = h; return n; };

const state = {
  items: [], job: null, result: null, threshold: 70,
  libs: [], libSel: new Set(), curLib: null, libItems: [],
  running: false,
};

const esc = (s) => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const flipCn = (v) => ({ none: '无翻转', h: '水平翻转', v: '垂直翻转', hv: '双向翻转' }[v] || v);

/* ------------------------------------------------------------ 上传 */
const drop = $('#drop'), fileInput = $('#file'), dirInput = $('#fileDir');
const IMG_EXT = new Set(['.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp', '.gif']);
const extOf = (name) => { const i = name.lastIndexOf('.'); return i >= 0 ? name.slice(i).toLowerCase() : ''; };
const isJunk = (name) => /^(\.|~\$)/.test(name) || /^(thumbs\.db|desktop\.ini)$/i.test(name);
const isImageFile = (f) => IMG_EXT.has(extOf(f.name)) && !isJunk(f.name);

drop.addEventListener('click', () => fileInput.click());
$('#pickDir').addEventListener('click', ev => { ev.preventDefault(); ev.stopPropagation(); dirInput.click(); });
[fileInput, dirInput].forEach(inp => inp.addEventListener('click', ev => ev.stopPropagation()));
fileInput.addEventListener('change', () => { upload([...fileInput.files]); fileInput.value = ''; });
dirInput.addEventListener('change', () => { upload([...dirInput.files].filter(isImageFile)); dirInput.value = ''; });

// 整页拦截拖放，避免文件/文件夹落在上传区外时浏览器直接打开它
window.addEventListener('dragenter', ev => ev.preventDefault());
window.addEventListener('dragover', ev => ev.preventDefault());
window.addEventListener('drop', ev => ev.preventDefault());

let dragTimer = null;
['dragenter', 'dragover'].forEach(e => drop.addEventListener(e, ev => {
  ev.preventDefault(); ev.stopPropagation();
  drop.classList.add('over');
  clearTimeout(dragTimer);
  dragTimer = setTimeout(() => drop.classList.remove('over'), 150);
}));
drop.addEventListener('dragleave', ev => { ev.preventDefault(); ev.stopPropagation(); });
drop.addEventListener('drop', ev => {
  ev.preventDefault(); ev.stopPropagation();
  clearTimeout(dragTimer); drop.classList.remove('over');
  setHint('正在读取…');
  collectDrop(ev.dataTransfer).then(({ files, skipped, failed }) => {
    const imgs = files.filter(isImageFile);
    const ignored = files.length - imgs.length + skipped;
    if (!imgs.length) {
      setHint(files.length || skipped ? '没有找到支持的图片文件' : '没有读取到文件，请重试');
      return;
    }
    upload(imgs, { ignored, failed });
  }).catch(e => setHint('读取失败：' + e.message));
});
document.addEventListener('paste', ev => {
  const fs = [...(ev.clipboardData?.items || [])].filter(i => i.type.startsWith('image/')).map(i => i.getAsFile());
  if (fs.length) upload(fs);
});

// 从拖放数据里递归收集文件（支持整个文件夹）
function collectDrop(dt) {
  if (!dt) return Promise.resolve({ files: [], skipped: 0, failed: 0 });
  const items = dt.items ? [...dt.items] : [];
  const entries = [];
  if (items.length && typeof items[0].webkitGetAsEntry === 'function') {
    // 必须在 drop 事件同步阶段取 entry，事件结束后 DataTransfer 会失效
    for (const it of items) {
      if (it.kind !== 'file') continue;
      const en = it.webkitGetAsEntry();
      if (en) entries.push(en);
    }
  }
  if (!entries.length) return Promise.resolve({ files: [...dt.files], skipped: 0, failed: 0 });

  const files = [];
  let skipped = 0, failed = 0;
  const step = async (en) => {
    if (en.isFile) {
      try {
        files.push(await new Promise((res, rej) => en.file(res, rej)));
      } catch (e) { failed++; }
    } else if (en.isDirectory) {
      const reader = en.createReader();
      while (true) {
        let batch;
        try {
          batch = await new Promise((res, rej) => reader.readEntries(res, rej));
        } catch (e) { failed++; break; }
        if (!batch.length) break; // Chrome 每次最多返回 100 条，需要循环读到空
        await Promise.all(batch.map(step));
      }
    } else skipped++;
  };
  return (async () => {
    for (const en of entries) await step(en);
    return { files, skipped, failed };
  })();
}

async function upload(files, opts = {}) {
  if (!files.length) return;
  const { ignored = 0, failed = 0 } = opts;
  const total = files.length;
  const BATCH = 8;
  let ok = 0;
  const errors = [];
  for (let i = 0; i < total; i += BATCH) {
    const chunk = files.slice(i, i + BATCH);
    setHint(total > BATCH ? `上传中 ${Math.min(i + chunk.length, total)}/${total}…` : '上传中…');
    const fd = new FormData();
    chunk.forEach(f => fd.append('files', f));
    fd.append('fast', $('#optFast').checked ? 'true' : 'false');
    try {
      const r = await fetch('/api/upload', { method: 'POST', body: fd });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const d = await r.json();
      state.items.push(...d.items);
      ok += d.items.length;
      if (d.errors?.length) errors.push(...d.errors);
      renderItems();
    } catch (e) {
      errors.push(`上传失败：${e.message}（已传 ${ok}/${total}）`);
      break;
    }
  }
  const notes = [];
  if (ignored > 0) notes.push(`已忽略 ${ignored} 个非图片文件`);
  if (failed > 0) notes.push(`${failed} 个文件无法读取`);
  if (errors.length) notes.push(errors.slice(0, 3).join('；') + (errors.length > 3 ? ` 等 ${errors.length} 条` : ''));
  if (!notes.length && ok) notes.push(`已添加 ${ok} 张`);
  setHint(notes.join(' · '));
}

function setHint(t) { $('#hintSmall').textContent = t; }

function renderItems() {
  const box = $('#list');
  box.innerHTML = '';
  box.classList.toggle('empty-hint', state.items.length === 0);
  if (!state.items.length) box.textContent = '还没有图片';
  state.items.forEach(it => {
    const d = el('div', 'thumb');
    d.innerHTML = `<img src="/api/thumb/${it.id}" alt=""><span class="nm">${esc(it.name)}</span>
      <button class="del" title="移除">✕</button>`;
    d.querySelector('.del').onclick = async (e) => {
      e.stopPropagation();
      await fetch('/api/item/' + it.id, { method: 'DELETE' });
      state.items = state.items.filter(x => x.id !== it.id);
      renderItems();
    };
    d.onclick = () => openImageViewer(it);
    const tips = [...(it.warnings || [])];
    if (it.mask_ratio) tips.push(`掩膜覆盖 ${(it.mask_ratio * 100).toFixed(1)}%`);
    if (tips.length) d.title = tips.join('；');
    box.appendChild(d);
  });
  $('#count').textContent = state.items.length + ' 张';
  updateRunBtn();
}

function updateRunBtn() {
  const libTotal = state.libs.filter(l => state.libSel.has(l.id)).reduce((s, l) => s + l.count, 0);
  $('#btnRun').disabled = state.running || (state.items.length < 2 && libTotal === 0);
}

$('#btnClear').onclick = async () => {
  await fetch('/api/clear', { method: 'POST' });
  state.items = []; state.result = null; state.job = null;
  renderItems(); renderResults();
  $('#tools').hidden = true; $('#prog').hidden = true;
};

/* ------------------------------------------------------------ 单图预览 */
let ivItem = null;
function openImageViewer(it) {
  ivItem = it;
  $('#ivTitle').textContent = it.name;
  $('#ivSub').textContent = `${it.w}×${it.h}　掩膜覆盖 ${((it.mask_ratio || 0) * 100).toFixed(1)}%`;
  $('#imgModal').hidden = false;
  ivTab('orig');
}
function ivTab(kind) {
  document.querySelectorAll('#ivTabs .tab').forEach(t => t.classList.toggle('active', t.dataset.iv === kind));
  const img = $('#ivImg');
  img.src = kind === 'mask' ? `/api/mask/${ivItem.id}` : `/api/thumb/${ivItem.id}?size=1000`;
}
document.querySelectorAll('#ivTabs .tab').forEach(t => t.onclick = () => ivTab(t.dataset.iv));
$('#ivClose').onclick = () => { $('#imgModal').hidden = true; };
$('#imgModal').onclick = e => { if (e.target.id === 'imgModal') $('#imgModal').hidden = true; };

/* ------------------------------------------------------------ 设置 */
$('#th').addEventListener('input', e => {
  state.threshold = +e.target.value;
  $('#thVal').textContent = state.threshold + '%';
  if (state.result) renderResults();
});

/* ------------------------------------------------------------ 分析 */
$('#btnRun').onclick = async () => {
  const body = {
    ids: state.items.map(i => i.id),
    threshold: state.threshold,
    flip: $('#optFlip').checked,
    mask: $('#optMask').checked,
    fast: $('#optFast').checked,
    recovery: $('#optRecovery').checked,
    library_ids: [...state.libSel],
  };
  state.running = true;
  updateRunBtn();
  $('#btnCancel').hidden = false;
  $('#prog').hidden = false;
  setProgress(2, '提交任务…');
  try {
    const r = await fetch('/api/analyze', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    if (!r.ok) throw new Error((await r.json()).detail || '启动失败');
    state.job = (await r.json()).job;
    poll();
  } catch (e) {
    setProgress(0, '❌ ' + e.message);
    state.running = false; updateRunBtn(); $('#btnCancel').hidden = true;
  }
};

$('#btnCancel').onclick = async () => {
  if (!state.job) return;
  $('#btnCancel').disabled = true;
  $('#btnCancel').textContent = '正在取消…';
  await fetch(`/api/job/${state.job}/cancel`, { method: 'POST' });
};

function setProgress(p, msg) { $('#bar').style.width = p + '%'; $('#progMsg').textContent = msg; }

async function poll() {
  const j = state.job;
  if (!j) return;
  try {
    const d = await (await fetch('/api/job/' + j)).json();
    setProgress(d.progress, d.message);
    if (d.status === 'done') {
      try {
        const r = await fetch('/api/result/' + j);
        if (!r.ok) throw new Error('结果读取失败（HTTP ' + r.status + '）');
        state.result = await r.json();
        renderResults();
        $('#tools').hidden = false;
      } catch (e) { showRenderError(e); }
      finishRun();
      setTimeout(() => { $('#prog').hidden = true; }, 900);
    } else if (d.status === 'error' || d.status === 'cancelled') {
      setProgress(0, d.message);
      finishRun();
      setTimeout(() => { $('#prog').hidden = true; }, 2000);
    } else {
      setTimeout(poll, 450);
    }
  } catch (e) { setTimeout(poll, 900); }
}

function finishRun() {
  state.running = false;
  updateRunBtn();
  $('#btnCancel').hidden = true;
  $('#btnCancel').disabled = false;
  $('#btnCancel').textContent = '取消分析';
}

function showRenderError(e) {
  $('#results').innerHTML = `<div class="empty"><div class="empty-ico">⚠️</div>
    <h3>结果渲染出错</h3><p>${esc(e && e.message || e)}</p>
    <p>数据其实已经算完了，刷新页面（Ctrl+F5）通常就能正常显示。</p></div>`;
}

/* ------------------------------------------------------------ 结果 */
function renderResults() {
  const box = $('#results');
  if (!state.result) return;
  const pairs = state.result.pairs.filter(p => p.sim >= state.threshold);
  const items = state.result.items;
  box.innerHTML = '';
  const negN = state.result.negatives?.length || 0;
  $('#summary').textContent = `重复 ${pairs.length} 对 · 比对 ${state.result.pair_count} 对 · ${state.result.elapsed}s`
    + (state.result.lib_n ? ` · 含图库 ${state.result.lib_n} 张` : '');

  if (!pairs.length) {
    const maxNeg = (state.result.negatives || []).reduce((m, n) => Math.max(m, n.sim), 0);
    box.appendChild(el('div', 'empty', `<div class="empty-ico">✅</div>
      <h3>没有高于 ${state.threshold}% 的重复</h3>
      <p>已比对 ${state.result.pair_count} 对，最高分 ${maxNeg.toFixed(1)}%（阈值 ${state.threshold}%）。
      想更灵敏就把滑块往左拉，或取消勾选「快速模式」再跑一次。</p>
      ${negN ? `<p class="hint">${negN} 对低分图对已记入报告"无重叠清单"。</p>` : ''}`));
    return;
  }

  pairs.forEach(p => {
    const a = items[p.i], b = items[p.j];
    const score = Math.round(p.sim);
    const cls = score >= 85 ? 'var(--danger)' : score >= 70 ? '#d97706' : 'var(--muted)';
    const tags = [
      `<span class="tag ${p.flip !== 'none' ? 'flip' : ''}">${flipCn(p.flip)}</span>`,
      Math.abs(p.rot) > 3 ? `<span class="tag">旋转 ${p.rot}°</span>` : '',
      Math.abs(p.scale - 1) > 0.08 ? `<span class="tag">缩放 ${p.scale}×</span>` : '',
      `<span class="tag">内点 ${p.inliers}</span>`,
      `<span class="tag">重叠 ${Math.round(p.overlap * 100)}%</span>`,
      p.scope === 'library' ? `<span class="tag lib">与图库比对</span>` : '',
      p.recovered ? `<span class="tag ok">去掩膜恢复</span>` : '',
      p.note ? `<span class="tag warn">${esc(p.note)}</span>` : '',
    ].join('');
    const card = el('div', 'card', `
      <div class="score" style="color:${cls}"><b>${score}</b><span>相似度 %</span></div>
      <div>
        <div class="pair">
          <figure><img src="/api/thumb/${a.id}" alt=""><figcaption>${esc(a.name)}</figcaption></figure>
          <span class="arrow">↔</span>
          <figure><img src="/api/thumb/${b.id}" alt=""><figcaption>${esc(b.name)}</figcaption></figure>
        </div>
        <div class="meta-line">${tags}</div>
      </div>
      <span class="chev">›</span>`);
    card.onclick = () => openDetail(p);
    box.appendChild(card);
  });

  // 接近阈值的图对：不藏起来，否则用户会以为"只找到一组"
  const near = (state.result.negatives || []).filter(n => n.sim >= 45);
  if (near.length) {
    const wrap = el('div', 'near-wrap', `<div class="near-head">接近阈值，建议人工复核（${near.length} 对）</div>`);
    near.forEach(n => {
      const row = el('div', 'near-row',
        `<span class="ns">${n.sim.toFixed(1)}</span>
         <span class="nn">${esc(n.a)}</span><span class="arr">↔</span>
         <span class="nn">${esc(n.b)}</span>
         <span class="ni">内点 ${n.inliers} · 重叠 ${Math.round(n.overlap * 100)}%</span>`);
      wrap.appendChild(row);
    });
    box.appendChild(wrap);
  }
}

/* ------------------------------------------------------------ 详情 */
let curPair = null;
function openDetail(p) {
  curPair = p;
  const items = state.result.items;
  $('#mTitle').textContent = `${items[p.i].name}  ↔  ${items[p.j].name}`;
  $('#mSub').textContent = `相似度 ${p.sim.toFixed(1)}% · ${flipCn(p.flip)} · 旋转 ${p.rot}° · 缩放 ${p.scale}× · 内点 ${p.inliers} · 重叠 ${Math.round(p.overlap * 100)}%`;
  $('#modal').hidden = false;
  switchTab('match');
  showMetrics(p);
}

function switchTab(tab) {
  document.querySelectorAll('#mTabs .tab').forEach(t => t.classList.toggle('active', t.dataset.tab === tab));
  const p = curPair;
  if (!p) return;
  const img = $('#mImg');
  img.src = `/api/asset/${state.job}/${p.k}/${tab}`;
  img.onerror = () => { img.alt = '该视图不可用'; img.removeAttribute('src'); };
}

async function showMetrics(p) {
  const box = $('#mMetrics');
  box.innerHTML = `<div>有效内点 <b>${p.unique}</b></div><div>重叠 <b>${Math.round(p.overlap * 100)}%</b></div>`;
  try {
    const m = await (await fetch(`/api/metrics/${state.job}/${p.k}`)).json();
    if (m.diff_mean != null) {
      box.innerHTML += `<div>对齐后均差 <b>${m.diff_mean}</b></div>
        <div>95 分位差 <b>${m.diff_p95}</b></div>
        <div>重叠像素 <b>${(m.area_px / 1000).toFixed(0)}k</b></div>`;
    }
  } catch (e) { }
}

document.querySelectorAll('#mTabs .tab').forEach(t => t.onclick = () => switchTab(t.dataset.tab));
$('#mClose').onclick = () => { $('#modal').hidden = true; };
$('#modal').onclick = (e) => { if (e.target.id === 'modal') $('#modal').hidden = true; };

/* ------------------------------------------------------------ 导出 */
document.querySelectorAll('[data-export]').forEach(btn => {
  btn.onclick = async () => {
    if (!state.job) return;
    btn.disabled = true; const old = btn.textContent;
    btn.textContent = '生成中…';
    try {
      const neg = $('#optNeg').checked ? 'true' : 'false';
      const fmt = btn.dataset.export;
      const style = ($('#pdfStyle')?.value || 'consure');
      const r = await fetch(`/api/export/${state.job}?fmt=${fmt}&include_negatives=${neg}&mask_debug=${neg}&style=${style}`, { method: 'POST' });
      if (!r.ok) throw new Error('导出失败');
      const d = await r.json();
      if (d.url) {
        const a = document.createElement('a');
        a.href = d.url; a.download = ''; a.click();
        btn.textContent = '已生成 ✓';
      }
    } catch (e) { btn.textContent = '失败'; }
    setTimeout(() => { btn.disabled = false; btn.textContent = old; }, 1800);
  };
});

/* ------------------------------------------------------------ 图库 */
async function loadLibs() {
  const d = await (await fetch('/api/library')).json();
  state.libs = d.libs || [];
  const box = $('#libList');
  box.innerHTML = '';
  if (!state.libs.length) {
    box.innerHTML = '<p class="hint">还没有图库。新建一个，把对照图存进去，之后每次查重都能顺带比对。</p>';
  }
  state.libs.forEach(l => {
    const row = el('div', 'lib-row' + (l.id === state.curLib ? ' on' : ''),
      `<span class="lib-name">${esc(l.name)}</span><span class="lib-count">${l.count}</span>`);
    row.onclick = () => { state.curLib = l.id; loadLibs(); loadLibItems(); };
    box.appendChild(row);
  });
  if (!state.curLib && state.libs.length) state.curLib = state.libs[0].id;
  renderLibChips();
  updateRunBtn();
}

function renderLibChips() {
  const box = $('#libChips');
  box.innerHTML = '';
  if (!state.libs.length) {
    box.innerHTML = '<span class="hint">暂无图库</span>';
  }
  state.libs.forEach(l => {
    const c = el('button', 'chip' + (state.libSel.has(l.id) ? ' on' : ''),
      `${esc(l.name)}<i>${l.count}</i>`);
    c.onclick = () => {
      state.libSel.has(l.id) ? state.libSel.delete(l.id) : state.libSel.add(l.id);
      renderLibChips();
    };
    box.appendChild(c);
  });
  const sel = state.libs.filter(l => state.libSel.has(l.id));
  $('#libSelCount').textContent = sel.length ? `已选 ${sel.length} 个库 / ${sel.reduce((s, l) => s + l.count, 0)} 张` : '未选择';
  updateRunBtn();
}

async function loadLibItems() {
  const grid = $('#libGrid');
  if (!state.curLib) { grid.innerHTML = ''; state.libItems = []; return; }
  const d = await (await fetch(`/api/library/${state.curLib}/items`)).json();
  state.libItems = d.items || [];
  grid.innerHTML = '';
  if (!state.libItems.length) {
    grid.innerHTML = '<p class="hint">这个库还是空的，可以把当前图片加进来。</p>';
  }
  state.libItems.forEach(it => {
    const t = el('div', 'thumb', `<img src="/api/thumb/${it.id}" alt=""><span class="nm">${esc(it.name)}</span>
      <button class="del" title="从图库移除">✕</button>`);
    t.querySelector('.del').onclick = async (e) => {
      e.stopPropagation();
      await fetch(`/api/library/${state.curLib}/item/${it.id}`, { method: 'DELETE' });
      await loadLibs(); await loadLibItems();
    };
    t.onclick = () => openImageViewer(it);
    grid.appendChild(t);
  });
}

$('#btnLibrary').onclick = async () => {
  $('#libModal').hidden = false;
  await loadLibs();
  await loadLibItems();
};
$('#libClose').onclick = () => { $('#libModal').hidden = true; };
$('#libModal').onclick = e => { if (e.target.id === 'libModal') $('#libModal').hidden = true; };

$('#libCreate').onclick = async () => {
  const name = $('#libName').value.trim();
  const r = await fetch('/api/library', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name }),
  });
  const d = await r.json();
  $('#libName').value = '';
  state.curLib = d.id;
  $('#libTip').textContent = `已创建「${d.name}」`;
  await loadLibs(); await loadLibItems();
};

$('#libAdd').onclick = async () => {
  if (!state.curLib) { $('#libTip').textContent = '先新建或选一个库'; return; }
  if (!state.items.length) { $('#libTip').textContent = '当前没有图片可加入'; return; }
  const r = await fetch(`/api/library/${state.curLib}/add`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(state.items.map(i => i.id)),
  });
  const d = await r.json();
  $('#libTip').textContent = `已加入 ${d.added} 张，共 ${d.count} 张`;
  await loadLibs(); await loadLibItems();
};

$('#libDel').onclick = async () => {
  if (!state.curLib) return;
  const lib = state.libs.find(l => l.id === state.curLib);
  if (!confirm(`确定删除图库「${lib?.name || ''}」及其中的 ${lib?.count || 0} 张图片？`)) return;
  await fetch('/api/library/' + state.curLib, { method: 'DELETE' });
  state.libSel.delete(state.curLib);
  state.curLib = null;
  $('#libTip').textContent = '已删除';
  await loadLibs(); await loadLibItems();
};

/* ------------------------------------------------------------ 说明 */
$('#btnHelp').onclick = () => { $('#helpModal').hidden = false; };
$('#helpClose').onclick = () => { $('#helpModal').hidden = true; };
$('#helpModal').onclick = e => { if (e.target.id === 'helpModal') $('#helpModal').hidden = true; };
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') document.querySelectorAll('.modal').forEach(m => m.hidden = true);
});

/* ------------------------------------------------------------ 联系我们 */
const contactModal = $('#contactModal');
const openContact = () => { contactModal.hidden = false; };
$('#btnContact').onclick = openContact;
$('#footQr').onclick = openContact;
$('#footQr').onkeydown = e => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openContact(); }
};
$('#contactClose').onclick = () => { contactModal.hidden = true; };
contactModal.onclick = e => { if (e.target.id === 'contactModal') contactModal.hidden = true; };

/* ------------------------------------------------------------ 恢复 */
async function loadItems() {
  try {
    const d = await (await fetch('/api/items')).json();
    if (d.items?.length) { state.items = d.items; renderItems(); }
  } catch (e) { }
}

async function restoreLast() {
  try {
    const d = await (await fetch('/api/latest')).json();
    if (!d.job) return;
    state.job = d.job;
    state.result = d;
    state.items = d.items.filter(it => it.source === 'batch').map(it => ({ ...it }));
    renderItems();
    $('#th').value = d.options?.threshold ?? 70;
    state.threshold = +$('#th').value;
    $('#thVal').textContent = state.threshold + '%';
    (d.options?.library_ids || []).forEach(id => state.libSel.add(id));
    renderLibChips();
    renderResults();
    $('#tools').hidden = false;
    $('#summary').textContent += '（上次结果）';
    openFromHash();
  } catch (e) { }
}

/* #pair=2 直达某一对详情 */
function openFromHash() {
  const m = /pair=(\d+)/.exec(location.hash || '');
  if (!m || !state.result) return;
  const list = state.result.pairs.filter(p => p.sim >= state.threshold);
  const p = list[+m[1]];
  if (p) openDetail(p);
}

/* init：先拿到图库列表，恢复结果时才能正确点亮已选库 */
(async () => {
  await loadLibs();
  await loadItems();
  await restoreLast();
})();
