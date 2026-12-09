// Shared map data and UI pieces for the story (chapter a) and the explorer.
// Data contract: site/DESIGN.md. No model runs here; everything is precomputed.

const DATA = new URL('../data/', import.meta.url);

export async function loadMap() {
  const [pts, coordsBuf, nnBuf] = await Promise.all([
    fetch(new URL('points.json', DATA)).then(r => r.json()),
    fetch(new URL('coords.f32', DATA)).then(r => r.arrayBuffer()),
    fetch(new URL('nn.u16', DATA)).then(r => r.arrayBuffer()),
  ]);
  const n = pts.n;
  const coords = new Float32Array(coordsBuf);      // n x 10
  const nn = new Uint16Array(nnBuf);               // n x k
  const k = pts.k_nn || 10;
  const byPid = new Map(pts.ids.map((p, i) => [p, i]));
  const dup = new Set(pts.dup || []);
  const lower = pts.names.map(s => (s || '').toLowerCase());
  return { ...pts, n, coords, nn, k, byPid, lower, dup, aligned: {} };
}

export async function loadAligned(map, key) {           // key: '2b' | '4b'
  if (!map.aligned[key]) {
    const buf = await fetch(new URL(`coords_${key}.f32`, DATA)).then(r => r.ok ? r.arrayBuffer() : null);
    map.aligned[key] = buf ? new Float32Array(buf) : null;
  }
  return map.aligned[key];
}

// Positions for the cloud from three chosen PCs (0-based) of the 9B, or the aligned 3D of another model.
export function positions(map, axes = [0, 1, 2], aligned = null) {
  const out = new Float32Array(map.n * 3);
  for (let i = 0; i < map.n; i++) {
    for (let j = 0; j < 3; j++) {
      out[i * 3 + j] = aligned ? aligned[i * 3 + j] : map.coords[i * 10 + axes[j]];
    }
  }
  return out;
}

export function hexToRgb(hex) {
  const h = hex.replace('#', '');
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}

// RGBA per point. visible: array of booleans per source index; fadeUnstable: dim points whose position wobbles.
export function colors(map, { visible = null, fadeUnstable = true, dimAll = false, only = null } = {}) {
  const rgb = map.sources.map(s => hexToRgb(s.color));
  const out = new Uint8Array(map.n * 4);
  for (let i = 0; i < map.n; i++) {
    const s = map.src[i];
    const c = rgb[s];
    let a = 215;
    if (fadeUnstable && map.stab[i] > 1) a = 60;
    if (dimAll) a = Math.min(a, 40);
    if (only && !only.has(i)) a = Math.min(a, 55);
    if (visible && !visible[s]) a = 0;
    out.set([c[0], c[1], c[2], a], i * 4);
  }
  return out;
}

export function sizes(map) {
  const out = new Float32Array(map.n).fill(1);
  const d = map.byPid.get('default');
  if (d !== undefined) out[d] = 3.2;
  return out;
}

export function neighbours(map, i) {
  return Array.from(map.nn.subarray(i * map.k, (i + 1) * map.k));
}

export function search(map, q, limit = 12) {
  q = q.trim().toLowerCase();
  if (q.length < 2) return [];
  const pre = [], mid = [];
  for (let i = 0; i < map.n; i++) {
    const s = map.lower[i];
    const at = s.indexOf(q);
    if (at === 0) pre.push(i); else if (at > 0) mid.push(i);
    if (pre.length >= limit) break;
  }
  return pre.concat(mid).slice(0, limit);
}

const shardCache = new Map();
export async function card(map, i) {
  const sh = String(Math.floor(i / 500)).padStart(2, '0');
  if (!shardCache.has(sh)) shardCache.set(sh, fetch(new URL(`cards/${sh}.json`, DATA)).then(r => r.json()));
  const shard = await shardCache.get(sh);
  return shard[String(i)];
}

const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

function metaLine(c) {
  const m = c.meta || {};
  switch (c.source) {
    case 'people': {
      const yrs = m.birth_year ? `${m.birth_year}–${m.living ? '' : (m.death_year ?? '?')}` : '';
      return [m.occupation, m.country, yrs].filter(Boolean).join(' · ');
    }
    case 'fic': return m.work ? `from ${m.work}` : '';
    case 'pan': return [m.kind === 'other' ? '' : m.kind, m.tradition].filter(Boolean).join(' · ');
    case 'self': return 'a character the model invented' + (m.kind ? ` (${m.kind})` : '');
    case 'agent': return m.kind ? `${m.kind} agent` : '';
    default: return '';
  }
}

// Fills `el` with a persona card. onPick(i) is called when a neighbour is chosen.
export async function renderCard(map, i, el, onPick) {
  const src = map.sources[map.src[i]];
  el.innerHTML = `<div class="card-head"><span class="dot" style="background:${src.color}"></span>
    <h3>${esc(map.names[i])}</h3><button class="card-close" aria-label="Close">×</button></div>
    <p class="card-src">${esc(src.label)}</p><div class="card-body">Loading…</div>`;
  el.hidden = false;
  el.querySelector('.card-close').onclick = () => { el.hidden = true; onPick && onPick(null); };
  const c = await card(map, i);
  const body = el.querySelector('.card-body');
  if (!c) { body.textContent = ''; return; }
  const parts = [];
  const ml = metaLine(c);
  if (ml) parts.push(`<p class="card-meta">${esc(ml)}</p>`);
  if (c.meta && c.meta.real_person) {
    parts.push(`<p class="card-note">A fictional portrayal of a real person: ${esc(c.meta.real_person)}. Shown like the real people: <b>the model's portrayal</b>, position and neighbours only, with no text generated for them.</p>`);
  } else if (c.source === 'people') {
    parts.push(`<p class="card-note">A real person. This is <b>the model's portrayal</b>: where the model places them, not a judgement of who they were. We show no text generated for real people.</p>`);
  } else if (c.prompt) {
    parts.push(`<p class="card-label">The prompt the model read</p><blockquote>${esc(c.prompt)}</blockquote>`);
  } else if (c.pid === 'default') {
    parts.push(`<p class="card-note">No system prompt at all: the model as it ships. Every other point is measured as a move away from here.</p>`);
  }
  if (map.known && map.known[i] >= 0) {
    const pool = c.source === 'fic' ? 'a description from the right work' : 'its own description, first among all the descriptions of its source';
    parts.push(map.known[i] === 1
      ? `<p class="card-note">Name test: from the name alone, the model's state picks out ${pool}.</p>`
      : `<p class="card-note">Name test: from the name alone, the model's state does not pick out ${pool}. A strict test; it does not mean the model has never heard of them.</p>`);
  }
  if (map.stab[i] > 1) {
    parts.push(`<p class="card-warn">Faded: this position is not stable. Read with a second question, its state looked more like ${map.stab[i] - 1} other persona${map.stab[i] > 2 ? 's' : ''} than like itself.</p>`);
  }
  const nb = neighbours(map, i);
  parts.push(`<p class="card-label">Nearest neighbours</p><ol class="nb">${nb.map(j =>
    `<li><button data-i="${j}"><span class="dot" style="background:${map.sources[map.src[j]].color}"></span>${esc(map.names[j])}</button></li>`).join('')}</ol>`);
  body.innerHTML = parts.join('');
  body.querySelectorAll('.nb button').forEach(b => b.onclick = () => onPick && onPick(+b.dataset.i));
}

// Small HTML labels that follow points in the cloud.
export class Labels {
  constructor(cloud, layer, map) {
    this.cloud = cloud; this.layer = layer; this.map = map; this.items = [];
    cloud.onFrame(() => this.update());
  }
  set(indices) {
    this.layer.innerHTML = '';
    this.items = indices.map((i, k) => {
      const d = document.createElement('div');
      d.className = 'plabel' + (k === 0 ? ' main' : '');
      d.textContent = this.map.names[i];
      this.layer.appendChild(d);
      return { i, d };
    });
    this.update();
  }
  update() {
    for (const { i, d } of this.items) {
      const p = this.cloud.project(i);
      d.style.display = p.visible ? '' : 'none';
      d.style.transform = `translate(${p.x + 8}px, ${p.y - 10}px)`;
    }
  }
}

export function legend(map, el, visible, onChange) {
  el.innerHTML = map.sources.filter(s => s.count > 0).map(s => {
    const idx = map.sources.indexOf(s);
    return `<button class="chip${visible[idx] ? '' : ' off'}" data-s="${idx}" aria-pressed="${visible[idx]}">
      <span class="dot" style="background:${s.color}"></span>${esc(s.label.replace(/ \(.*\)$/, ''))}<span class="count"${s.distinct != null && s.distinct !== s.count ? ` title="${s.count.toLocaleString()} invented, ${s.distinct.toLocaleString()} distinct names"` : ''}>${(s.distinct ?? s.count).toLocaleString()}</span></button>`;
  }).join('');
  el.querySelectorAll('.chip').forEach(b => b.onclick = () => {
    const s = +b.dataset.s; visible[s] = !visible[s];
    b.classList.toggle('off', !visible[s]); b.setAttribute('aria-pressed', visible[s]);
    onChange();
  });
}

export function searchBox(map, input, box, onPick) {
  let hits = [], at = -1;
  const show = () => {
    box.hidden = hits.length === 0;
    box.innerHTML = hits.map((i, k) => `<button data-i="${i}" class="${k === at ? 'on' : ''}">
      <span class="dot" style="background:${map.sources[map.src[i]].color}"></span>${esc(map.names[i])}
      <span class="src">${esc(map.sources[map.src[i]].key)}</span></button>`).join('');
    box.querySelectorAll('button').forEach(b => b.onmousedown = e => { e.preventDefault(); choose(+b.dataset.i); });
  };
  const choose = i => { hits = []; show(); input.value = map.names[i]; input.blur(); onPick(i); };
  input.addEventListener('input', () => { hits = search(map, input.value); at = -1; show(); });
  input.addEventListener('keydown', e => {
    if (e.key === 'ArrowDown') { at = Math.min(at + 1, hits.length - 1); show(); e.preventDefault(); }
    else if (e.key === 'ArrowUp') { at = Math.max(at - 1, 0); show(); e.preventDefault(); }
    else if (e.key === 'Enter' && hits.length) choose(hits[Math.max(at, 0)]);
    else if (e.key === 'Escape') { hits = []; show(); }
  });
  input.addEventListener('blur', () => setTimeout(() => { hits = []; show(); }, 150));
}

export { esc };

