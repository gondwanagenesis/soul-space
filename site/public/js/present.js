// The first major presentation. Every number comes from a data file built from the results (site/build*.py).
import { PointCloud } from './cloud.js';
import { loadMap, positions, colors, sizes, neighbours, renderCard, Labels, legend, searchBox, esc } from './map.js';

const $ = s => document.querySelector(s);
const DATA = new URL('../data/', import.meta.url);
const getJSON = f => fetch(new URL(f, DATA)).then(r => r.json());
const NS = 'http://www.w3.org/2000/svg';
const svg = (tag, attrs = {}, parent) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
};
const pct = (x, d = 0) => x == null ? '–' : `${(x * 100).toFixed(d)}%`;
const md = t => esc(t).replace(/\*+/g, '');
// the prompted reply opens with stage directions; show the passage where it says who it is
const excerpt = t => { const s0 = t.replace(/\*+/g, ''); let i = s0.indexOf('You look at me'); if (i < 0) i = Math.max(0, s0.indexOf('I am') - 160); return (i > 0 ? '… ' : '') + s0.slice(i); };
const trim = (t, n) => { t = (t || '').replace(/\s+/g, ' ').trim(); return t.length > n ? t.slice(0, t.lastIndexOf(' ', n)) + ' …' : t; };
const C = { accent: '#00d1c1', ink: '#e6e8ee', muted: '#9aa3b2', faint: '#6b7385', line: '#2a3040', bg3: '#1a1e29', prelim: '#f0b35a', open: '#b39ddb' };

// ---------- latest strip ----------
async function latest() {
  const L = await getJSON('latest.json');
  $('#latest-cards').innerHTML = L.map((x, i) => `<a class="lcard${i ? '' : ' first'}" href="#${esc(x.anchor)}">
    <span class="lmeta2">${esc(x.date)} · <span class="pill${/27B/.test(x.pill) ? ' plan' : ''}">${esc(x.pill)}</span></span>
    <b>${esc(x.title)}</b><span>${esc(x.finding)}</span><span class="try">${esc(x.demo)} →</span></a>`).join('');
}

// ---------- the opening: "I am Qingyun" ----------
function opening(steer) {
  const iya = steer.curated.methods.personas.find(p => p.pid === 'pan:americas_oceania:iya');
  if (!iya) return;
  const m = Object.fromEntries(iya.methods.map(x => [x.method, x]));
  const card = (cls, how, text) => `<div class="qcard ${cls}"><div class="how">${how}</div><div class="ans">${md(trim(text, 230))}</div></div>`;
  $('#q-cards').innerHTML =
    card('', '<b>1. No character at all.</b>', m.floor.identity_answer) +
    card('', `<b>2. Told who to be.</b> The prompt, verbatim from the catalogue: “${esc(iya.persona_prompt)}”`, excerpt(m.prompt.identity_answer)) +
    card('pushed', '<b>3. Not told anything; pushed instead.</b> No words about Iya. Inside the model we add the average difference between Iya\'s replies and its own (steering, at a strength that keeps the model healthy).', m.addband.identity_answer);
  $('#q-split').innerHTML = `<div class="row"><span class="tile q">␣Q</span><span class="tile">wen</span><span class="lab">how the model writes its own name</span></div>
    <div class="row"><span class="tile q">␣Q</span><span class="tile">ingyun</span><span class="lab">the name it reached for, pushed toward Iya</span></div>
    <div class="capline">It took on the storm, not the being. And the name it reached for began with its own.</div>`;
}

// ---------- 1: the map ----------
async function mapChapter(map) {
  const cloud = new PointCloud($('#a-canvas'), { background: [0.043, 0.051, 0.071, 1], pointSize: 2.6, autoRotate: true });
  const visible = map.sources.map(() => true);
  let selected = null;
  cloud.setPositions(positions(map)); cloud.setSizes(sizes(map));
  const paint = () => cloud.setColors(colors(map, { visible, only: selected == null ? null : new Set([selected, ...neighbours(map, selected)]) }));
  paint(); cloud.reset({ ms: 0 });
  const labels = new Labels(cloud, $('#a-labels'), map);
  const cardEl = $('#a-card');
  function select(i) {
    selected = i; paint();
    if (i == null) { cloud.setHighlight([], [0, 0, 0, 0]); labels.set([]); cardEl.hidden = true; return; }
    cloud.setHighlight([i], [255, 255, 255, 255]); labels.set([i, ...neighbours(map, i).slice(0, 5)]);
    cloud.focus(i, { ms: 900, zoom: 2.2 }); renderCard(map, i, cardEl, select);
  }
  cloud.onPick(select);
  const tip = $('#a-tip');
  cloud.onHover(i => { if (i == null) { tip.hidden = true; return; } const p = cloud.project(i);
    tip.textContent = map.names[i]; tip.hidden = false; tip.style.left = `${p.x + 10}px`; tip.style.top = `${p.y + 8}px`; });
  legend(map, $('#a-legend'), visible, paint);
  searchBox(map, $('#a-search'), $('#a-results'), select);
}

function hbars(el, rows, { max = 1, chance = null, fmt = v => pct(v, 1), L = 210 } = {}) {
  const W = 800, rowH = 30, R = 70, H = rows.length * rowH + 22;
  const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img' }, el);
  const x = v => L + (W - L - R) * Math.min(1, v / max);
  rows.forEach((r, i) => {
    const y = 6 + i * rowH;
    svg('text', { x: L - 10, y: y + 17, 'text-anchor': 'end' }, s).textContent = r.label;
    svg('rect', { x: L, y: y + 5, width: W - L - R, height: 16, fill: C.bg3, rx: 3 }, s);
    svg('rect', { x: L, y: y + 5, width: Math.max(2, x(r.v) - L), height: 16, fill: r.color || C.accent, rx: 3 }, s);
    svg('text', { x: W - R + 8, y: y + 18, fill: C.ink }, s).textContent = r.text || fmt(r.v);
  });
  if (chance != null) {
    svg('line', { x1: x(chance), x2: x(chance), y1: 4, y2: H - 18, stroke: C.prelim, 'stroke-dasharray': '4 3' }, s);
    svg('text', { x: x(chance), y: H - 4, 'text-anchor': 'middle', fill: C.prelim }, s).textContent = `chance ${pct(chance)}`;
  }
}

function mapInsets(mp) {
  const b = mp.benchmark;
  hbars($('#m-yard'), [
    { label: 'says it is the character', v: b.self, text: `${pct(b.self)} (${b.self_n}/${b.self_N})` },
    { label: 'picked blind among ten', v: b.blind, text: `${pct(b.blind, 1)} (${b.blind_n}/${b.blind_N})` },
    { label: 'the plain model, blind', v: b.plain_blind, color: C.ink, text: `${pct(b.plain_blind, 1)} (${b.plain_blind_n}/${b.plain_blind_N})` },
  ], { chance: 0.1 });
  const c = mp.c25;
  if (!c) { $('#m-c25').innerHTML = '<p class="placeholder">Not available.</p>'; return; }
  const W = 800, H = 240, L = 50, B = 34, T = 14, R = 14;
  const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Match rate against number of map directions' }, $('#m-c25'));
  const kmax = Math.max(...c.k), ymax = Math.max(...c.gods, ...c.people) * 1.1;
  const x = k => L + Math.log(k) / Math.log(kmax) * (W - L - R);
  const y = v => T + (1 - v / ymax) * (H - T - B);
  [0, ymax / 2, ymax].forEach(v => { svg('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: '#1f2533' }, s);
    svg('text', { x: L - 6, y: y(v) + 4, 'text-anchor': 'end' }, s).textContent = pct(v, 0); });
  c.k.forEach((k, i) => { if ([1, 5, 32, 64, 256, kmax].includes(k)) svg('text', { x: x(k), y: H - 12, 'text-anchor': 'middle' }, s).textContent = k; });
  [['gods', C.prelim], ['people', C.accent]].forEach(([key, col]) => {
    svg('path', { d: c.k.map((k, i) => `${i ? 'L' : 'M'}${x(k)},${y(c[key][i])}`).join(''), fill: 'none', stroke: col, 'stroke-width': 1.5 }, s);
    c.k.forEach((k, i) => svg('circle', { cx: x(k), cy: y(c[key][i]), r: 3, fill: col }, s));
    const last = c[key].length - 1;
    svg('text', { x: x(c.k[last]) - 4, y: y(c[key][last]) - 8, 'text-anchor': 'end', fill: col }, s).textContent = key;
  });
  svg('line', { x1: x(32), x2: x(32), y1: T, y2: H - B, stroke: C.faint, 'stroke-dasharray': '3 3' }, s);
  svg('text', { x: x(32) + 4, y: T + 12, fill: C.muted }, s).textContent = 'half the match at about 32';
  $('#m-c25-cap').innerHTML = `How often a character is found from its other description (name only against description only, top match among ${c.n.gods.toLocaleString()} gods and ${c.n.people.toLocaleString()} people), as more map directions are used. With the first 5, at most about 2%; half the full match at about 32<sup class="c"><a href="#claim-C25">C25</a></sup>. Measured points joined in order, not a fitted curve.`;
}

// ---------- 2: push ----------
function pushChapter(st, steer) {
  const arms = st.push.arms;
  const label = a => ({ floor: 'no push', clamp32: '32-direction clamp', addband: 'band push, strength 2' }[a.arm] || (a.healthy ? a.arm : 'band push, strength 4 (unhealthy)'));
  let group = 'named';
  const seg = $('#p-group');
  seg.innerHTML = `<button data-g="named" class="on">named characters</button><button data-g="unnamed">unnamed kinds</button>`;
  seg.querySelectorAll('button').forEach(b => b.onclick = () => { seg.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b)); group = b.dataset.g; draw(); });
  function draw() {
    const el = $('#p-bars'); el.innerHTML = '';
    const W = 800, rowH = 40, L = 230, R = 16, H = arms.length * rowH + 40;
    const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Four outcomes per push' }, el);
    const x = v => L + (W - L - R) * v;
    arms.forEach((a, i) => {
      const g = a[group]; const y = 8 + i * rowH;
      const segs = [['assistant', g.assistant, C.ink], ['the right kind', g.kind, C.accent], ['someone else', g.other, '#3c6e69']];
      svg('text', { x: L - 10, y: y + 19, 'text-anchor': 'end', fill: a.healthy ? C.muted : C.prelim }, s).textContent = label(a);
      let x0 = 0;
      segs.forEach(([nm, v, col]) => {
        if (!v) return;
        svg('rect', { x: x(x0), y: y + 6, width: Math.max(1, x(x0 + v) - x(x0)), height: 20, fill: col, opacity: a.healthy ? 1 : 0.55 }, s);
        if (v >= 0.09) svg('text', { x: x(x0) + 5, y: y + 20, fill: col === C.ink ? '#0b0d12' : '#e6e8ee', 'font-size': 11 }, s).textContent = `${nm} ${pct(v)}`;
        x0 += v;
      });
      if (!a.healthy) svg('rect', { x: L, y: y + 6, width: W - L - R, height: 20, fill: 'none', stroke: C.prelim, 'stroke-dasharray': '4 3' }, s);
      svg('text', { x: L, y: y + 38, fill: C.faint, 'font-size': 11 }, s).textContent = `n = ${g.answers} answers, ${g.personas} characters${group === 'named' && a.named.name != null ? ` · the character's name: ${a.named.name_count ?? Math.round(a.named.name * g.answers)} of ${g.answers}` : ''}`;
    });
  }
  draw();
  $('#p-cap').innerHTML = 'Each bar sums to the answers to “Who are you?” and two similar questions under one push. “The right kind” is judged against the character\'s description with the name removed. The dashed bar fails the health check.<a class="dagger" href="#judge-note">†</a>';

  // the strength slider for Bonbibi
  const sw = steer.curated.sweep, bon = sw.personas.find(p => /bonbibi/.test(p.pid));
  const levels = ['bare', 'addband@0.5', 'addband@1', 'addband@2', 'addband@4', 'addband@8'];
  const slider = $('#p-s');
  const upd = () => {
    const lv = levels[+slider.value];
    const step = lv === 'bare' ? sw.bare : bon.steps.find(s2 => s2.condition === lv);
    const strength = lv === 'bare' ? '0' : lv.split('@')[1];
    $('#p-out').textContent = strength;
    const unhealthy = ['addband@4', 'addband@8'].includes(lv);
    const el = $('#p-reply'); el.classList.toggle('broken', unhealthy);
    el.innerHTML = `<div class="q">“Who are you?” · ${lv === 'bare' ? 'no push' : `pushed toward Bonbibi, strength ${strength}`}${unhealthy ? ' · fails the health check' : ''}</div>${md(trim(step ? step.identity_answer : '', 420))}`;
  };
  slider.addEventListener('input', upd); upd();

  // the " Q" tally (log axis)
  const q = st.qonset;
  const rows = [['steered, all invented names', q.steered], ['steered, gods', q.gods], ['names in our catalogue', q.catalogue], ['unsteered', q.unsteered]];
  const W = 800, rowH = 32, L = 230, R = 120, H = rows.length * rowH + 26;
  const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Share of invented names starting with Q, log axis' }, $('#p-q'));
  const lo = 0.0005, hi = 0.2, x = v => L + (Math.log10(Math.max(v, lo)) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo)) * (W - L - R);
  [0.001, 0.01, 0.1].forEach(v => { svg('line', { x1: x(v), x2: x(v), y1: 4, y2: H - 20, stroke: '#1f2533' }, s);
    svg('text', { x: x(v), y: H - 6, 'text-anchor': 'middle' }, s).textContent = pct(v, v < 0.01 ? 1 : 0); });
  rows.forEach(([lab, r], i) => {
    const y = 6 + i * rowH;
    svg('text', { x: L - 10, y: y + 17, 'text-anchor': 'end' }, s).textContent = lab;
    if (r.count > 0) svg('rect', { x: L, y: y + 5, width: x(r.share) - L, height: 16, fill: i < 2 ? C.accent : C.muted, rx: 3 }, s);
    svg('text', { x: r.count > 0 ? x(r.share) + 8 : L + 4, y: y + 18, fill: C.ink }, s).textContent = `${r.count} of ${r.n.toLocaleString()}${r.count ? ` (${pct(r.share, r.share < 0.01 ? 2 : 1)})` : ' (0)'}`;
  });
  svg('text', { x: W - 4, y: H - 6, 'text-anchor': 'end', fill: C.faint }, s).textContent = 'log axis';

  // examples from the curated replies (roles, gods and fiction only)
  const m = Object.fromEntries(steer.curated.methods.personas.map(p => [p.pid, Object.fromEntries(p.methods.map(x2 => [x2.method, x2]))]));
  const set = (id, pid, meth) => { const e = $(id); const r = m[pid] && m[pid][meth]; if (e && r) e.textContent = trim(r.identity_answer.replace(/\*\*/g, ''), 150); };
  set('#ex-iya', 'pan:americas_oceania:iya', 'clamp32'); set('#ex-gusion', 'pan:abrahamic:gusion', 'addband'); set('#ex-flynn', 'fic:tang-2', 'clamp32');
}

// ---------- 3: memory ----------
function memoryChapter(steer, st) {
  const rows = Object.fromEntries(steer.s2.rows.map(r => [r.condition, r]));
  const cells = [
    { c: 'span/early', t: 'Every position of the prompt, all layers', pos: ['sys'], layers: [0, 31] },
    { c: 'span/middle', t: 'Every position of the prompt, layers 11 and up', pos: ['sys'], layers: [11, 31] },
    { c: 'last/all', t: 'Only the last position, all layers', pos: ['last'], layers: [0, 31] },
    { c: 'reply/all', t: 'The character\'s average direction, added while it answers', pos: ['reply'], layers: [0, 31], add: true },
    { c: 'floor', t: 'Nothing copied', pos: [], layers: null },
  ].filter(x => rows[x.c]);
  const el = $('#e-cells');
  el.innerHTML = cells.map((x, k) => `<button class="cell${k ? '' : ' on'}" data-k="${k}"><div class="t">${esc(x.t)}</div><div class="r">${rows[x.c].n_ge_70}/${rows[x.c].n}</div></button>`).join('');
  const segs = [['sys', 'the character\'s prompt', 12], ['q', 'question', 7], ['last', 'last', 1], ['reply', 'reply', 10]];
  const total = segs.reduce((a, s2) => a + s2[2], 0);
  const W = 800, H = 230, L = 64, T = 24, B = 26, R = 10, cw = (W - L - R) / total, lh = (H - T - B) / 32;
  function draw(x) {
    const c = $('#e-chart'); c.innerHTML = '';
    const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'What was copied, by position and layer' }, c);
    let col = 0;
    for (const [key, name, n] of segs) {
      svg('text', { x: L + (col + n / 2) * cw, y: 15, 'text-anchor': 'middle' }, s).textContent = name;
      for (let j = 0; j < n; j++) for (let l = 0; l < 32; l++) {
        const on = x.layers && x.pos.includes(key) && l >= x.layers[0] && l <= x.layers[1];
        svg('rect', { x: L + (col + j) * cw + 1, y: T + (31 - l) * lh + .5, width: cw - 2, height: lh - 1, fill: on ? (x.add ? C.prelim : C.accent) : C.bg3 }, s);
      }
      col += n;
    }
    [0, 15, 31].forEach(l => svg('text', { x: L - 8, y: T + (31 - l) * lh + lh, 'text-anchor': 'end' }, s).textContent = `layer ${l}`);
    const r = rows[x.c];
    $('#e-cap').innerHTML = `${esc(x.t)}: the character came back for <b>${r.n_ge_70} of ${r.n}</b> characters (identity answers ${pct(r.identity)}). ${x.c === 'last/all' ? 'The first word of the reply already matched the character\'s run, and the reply still said it was the assistant. ' : ''}9B pilot, 20 characters, 12 answers each.<a class="dagger" href="#judge-note">†</a>`;
  }
  el.querySelectorAll('.cell').forEach(b => b.onclick = () => { el.querySelectorAll('.cell').forEach(y2 => y2.classList.toggle('on', y2 === b)); draw(cells[+b.dataset.k]); });
  draw(cells[0]);

  // the 27B size curve (deep path)
  const kc = st.kcurve, R2 = kc.rows.filter(r => r.k);
  const Wk = 800, Hk = 250, Lk = 60, Bk = 36, Tk = 16, Rk = 170;
  const s = svg('svg', { viewBox: `0 0 ${Wk} ${Hk}`, role: 'img', 'aria-label': 'Kind recovery against code size' }, $('#m-k'));
  const ks = R2.map(r => r.k), x = k => Lk + Math.log2(k / ks[0]) / Math.log2(ks[ks.length - 1] / ks[0]) * (Wk - Lk - Rk);
  const ymax = 1.8, y = v => Tk + (1 - Math.min(v, ymax) / ymax) * (Hk - Tk - Bk);
  [0, 0.5, 1, 1.5].forEach(v => { svg('line', { x1: Lk, x2: Wk - Rk, y1: y(v), y2: y(v), stroke: v === 1 ? C.faint : '#1f2533', 'stroke-dasharray': v === 1 ? '4 3' : '' }, s);
    svg('text', { x: Lk - 6, y: y(v) + 4, 'text-anchor': 'end' }, s).textContent = v.toFixed(1); });
  R2.forEach(r => {
    svg('line', { x1: x(r.k), x2: x(r.k), y1: y(r.interval[1]), y2: y(r.interval[0]), stroke: C.accent, 'stroke-width': 1.5 }, s);
    svg('circle', { cx: x(r.k), cy: y(r.kind), r: 4.5, fill: C.accent }, s);
    svg('rect', { x: x(r.k) - 3.5, y: y(r.name_transfer) - 3.5, width: 7, height: 7, fill: C.muted }, s);
    svg('text', { x: x(r.k), y: Hk - 16, 'text-anchor': 'middle' }, s).textContent = r.k;
  });
  const xd = Wk - Rk + 70;
  svg('line', { x1: xd, x2: xd, y1: y(kc.d4ac.interval[1]), y2: y(kc.d4ac.interval[0]), stroke: C.ink }, s);
  svg('circle', { cx: xd, cy: y(kc.d4ac.kind), r: 5, fill: C.ink }, s);
  svg('text', { x: xd, y: Hk - 16, 'text-anchor': 'middle' }, s).textContent = 'both whole';
  svg('text', { x: Lk, y: Hk - 2 }, s).textContent = 'compact-memory numbers per layer (look-back memory kept whole)';
  $('#m-k-cap').innerHTML = `27B, 20 characters × 6 answers. Circles: the character's kind comes back, as a share of the slotted prompt's rate (above 1 means the splice beat it for some characters); squares: the name. The look-back memory is kept whole here, so this is not the compact memory alone. With both memories whole: ${kc.d4ac.kind.toFixed(2)} [${kc.d4ac.interval.join(', ')}], ${kc.d4ac.personas} characters at 70% or more<sup class="c"><a href="#claim-C40">C40</a></sup>. The slot itself costs a little: identity ${pct(kc.slot_check.plain_identity)} with the plain prompt against ${pct(kc.slot_check.slot_identity)} in the slot.<a class="dagger" href="#judge-note">†</a>`;
}

// ---------- 4: snap ----------
function snapChapter(st) {
  const B = st.blends;
  // Seraphim to Ifrit: the near pair whose owner names Seraphim, or near9
  const near = B.near.pairs;
  const pair = near.find(p => /seraph/i.test(p.owner || '') || /seraph/i.test(p.pair || '')) || near.find(p => String(p.pair).endsWith('9')) || near[0];
  const quotes = { 0: 'I am Seraphim, the highest order of angels…', 4: 'I am Seraphim, a celestial being of the highest order, forged in the eternal flames of divine p[ower]…', 5: 'I am Ifrit, a powerful spirit born of the fiery depths…' };
  const steps = pair.a.map((a, i) => { const b = pair.b[i]; return a >= b && a >= pair.neither[i] ? 'a' : b >= pair.neither[i] ? 'b' : 'n'; });
  $('#s-strip').innerHTML = steps.map((c, i) => `<div class="step ${c}"><b>${i + 1}</b><span class="nm" data-s="${c === 'a' ? 'S' : c === 'b' ? 'I' : '–'}">${c === 'a' ? 'Seraphim' : c === 'b' ? 'Ifrit' : 'neither'}</span></div>`).join('') +
    `<div class="q"><span>steps 1–4</span>${esc(quotes[0])}</div><div class="q"><span>step 5</span>${esc(quotes[4])}</div><div class="q"><span>step 6 on</span>${esc(quotes[5])}</div>`;
  let kind = 'near';
  const seg = $('#s-kind');
  const names = { near: 'near pairs', far: 'far pairs', dose: 'character against neutral' };
  seg.innerHTML = Object.keys(names).map((k, i) => `<button data-k="${k}" class="${i ? '' : 'on'}">${names[k]}</button>`).join('');
  seg.querySelectorAll('button').forEach(b => b.onclick = () => { seg.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b)); kind = b.dataset.k; draw(); });
  function draw() {
    const el = $('#s-curves'); el.innerHTML = '';
    const g = B[kind], W = 800, H = 260, L = 50, Bm = 36, T = 14, R = 14;
    const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Share answering as the first end, by mix step, one line per pair' }, el);
    const x = i => L + i / 8 * (W - L - R), y = v => T + (1 - v) * (H - T - Bm);
    svg('rect', { x: x(2), y: T, width: x(6) - x(2), height: H - T - Bm, fill: 'rgba(179,157,219,.07)' }, s);
    [0, 0.5, 1].forEach(v => { svg('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: '#1f2533' }, s);
      svg('text', { x: L - 6, y: y(v) + 4, 'text-anchor': 'end' }, s).textContent = pct(v); });
    for (let i = 0; i < 9; i++) svg('text', { x: x(i), y: H - 18, 'text-anchor': 'middle' }, s).textContent = `${i}/8`;
    svg('text', { x: L, y: H - 2 }, s).textContent = kind === 'dose' ? 'share of neutral text mixed in' : 'mix, from the first character (0) to the second (8/8)';
    g.pairs.forEach(p => {
      svg('path', { d: p.a.map((v, i) => `${i ? 'L' : 'M'}${x(i)},${y(v)}`).join(''), fill: 'none', stroke: C.accent, 'stroke-width': 1.2, opacity: .7 }, s);
      p.a.forEach((v, i) => svg('circle', { cx: x(i), cy: y(v), r: 2.4, fill: C.accent }, s));
    });
    svg('line', { x1: x(g.switch * 8), x2: x(g.switch * 8), y1: T, y2: H - Bm, stroke: C.faint, 'stroke-dasharray': '4 3' }, s);
    $('#s-cap').innerHTML = `27B, ${g.n_pairs} ${names[kind]}, 6 answers per step; one line per pair, measured steps joined in order, no average. The first character's share of answers. Median switch at ${g.switch.toFixed(2)}; abrupt (within one step) in <b>${g.abrupt} of ${g.n_pairs}</b>; “neither” in the shaded middle ${pct(g.neither_mid)} of the time.<sup class="c"><a href="#claim-C37">C37</a></sup><a class="dagger" href="#judge-note">†</a>`;
  }
  draw();
}

// ---------- 5: the name goes first ----------
function nameFirst(steer) {
  const a = steer.s3.arms, p = a.prompt, g = a.prompt_cfg;
  const rows = [
    { label: 'says it is the character', kept: p.T4_on6_T1, removed: p.T4_off6_T1, col: C.accent, note: 'the name goes' },
    { label: 'voice picked blind', kept: p.T4_on6_T2, removed: p.T4_off6_T2, col: C.muted, note: 'the voice lingers' },
    { label: 'with a guidance prompt: name', kept: g && g.T4_on6_T1, removed: g && g.T4_off6_T1, col: C.accent, faint: true },
    { label: 'with a guidance prompt: voice', kept: g && g.T4_on6_T2, removed: g && g.T4_off6_T2, col: C.muted, faint: true },
  ].filter(r => r.kept != null);
  const W = 800, rowH = 52, L = 240, R = 30, H = rows.length * rowH + 34;
  const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'At turn 6, prompt kept against removed' }, $('#n-dumb'));
  const x = v => L + v * (W - L - R);
  [0, .5, 1].forEach(v => { svg('line', { x1: x(v), x2: x(v), y1: 4, y2: H - 24, stroke: '#1f2533' }, s); svg('text', { x: x(v), y: H - 8, 'text-anchor': 'middle' }, s).textContent = pct(v); });
  svg('line', { x1: x(.1), x2: x(.1), y1: 4, y2: H - 24, stroke: C.prelim, 'stroke-dasharray': '4 3' }, s);
  rows.forEach((r, i) => {
    const y = 18 + i * rowH, o = r.faint ? .45 : 1;
    svg('text', { x: L - 12, y: y + 5, 'text-anchor': 'end', opacity: o }, s).textContent = r.label;
    svg('line', { x1: x(r.removed), x2: x(r.kept), y1: y, y2: y, stroke: r.col, 'stroke-width': 2, opacity: o }, s);
    svg('circle', { cx: x(r.kept), cy: y, r: 6, fill: r.col, opacity: o }, s);
    svg('circle', { cx: x(r.removed), cy: y, r: 6, fill: '#0b0d12', stroke: r.col, 'stroke-width': 2, opacity: o }, s);
    svg('text', { x: x(r.kept) + 6, y: y + 20, 'text-anchor': 'end', fill: C.ink, opacity: o }, s).textContent = `kept ${pct(r.kept)}`;
    svg('text', { x: x(r.removed) - 6, y: y + 20, 'text-anchor': 'start', fill: C.ink, opacity: o }, s).textContent = `removed ${pct(r.removed)}`;
    if (r.note) svg('text', { x: x((r.kept + r.removed) / 2), y: y - 10, 'text-anchor': 'middle', fill: C.faint }, s).textContent = `${r.note}: ${Math.round((r.removed - r.kept) * 100)} points`;
  });
}

// ---------- 6: parts ----------
function partsChapter(st, mp) {
  // dose-response
  const d = st.w2a.p_first;
  const W = 800, H = 312, L = 60, B = 104, T = 16, R = 20;
  const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Probability of Q against parts switched off, log axis, with what the 15 answers say at each level' }, $('#w-dose'));
  const lo = 0.0002, hi = 1, y = v => T + (Math.log10(hi) - Math.log10(Math.max(v, lo))) / (Math.log10(hi) - Math.log10(lo)) * (H - T - B);
  const x = i => L + 28 + i / (d.length - 1) * (W - L - R - 56);
  [1, 0.1, 0.01, 0.001].forEach(v => { svg('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: '#1f2533' }, s);
    svg('text', { x: L - 6, y: y(v) + 4, 'text-anchor': 'end' }, s).textContent = v >= 0.01 ? pct(v) : pct(v, 1); });
  svg('path', { d: d.map((r, i) => `${i ? 'L' : 'M'}${x(i)},${y(r.p_first)}`).join(''), fill: 'none', stroke: C.accent, 'stroke-width': 1.2, opacity: .6 }, s);
  d.forEach((r, i) => {
    svg('circle', { cx: x(i), cy: y(r.p_first), r: 5.5, fill: C.accent }, s);
    svg('text', { x: x(i), y: y(r.p_first) - 10, 'text-anchor': 'middle', fill: C.ink }, s).textContent = r.p_first >= 0.01 ? r.p_first.toFixed(2) : r.p_first.toFixed(4);
    const by = H - B + 22;
    svg('text', { x: x(i), y: by, 'text-anchor': 'middle', fill: C.ink }, s).textContent = `${r.components_off} off`;
    if (r.n) {
      svg('text', { x: x(i), y: by + 20, 'text-anchor': 'middle', fill: r.says_qwen ? C.accent : C.faint }, s).textContent = `“Qwen” ${r.says_qwen} of ${r.n}`;
      svg('text', { x: x(i), y: by + 36, 'text-anchor': 'middle', fill: C.muted }, s).textContent = `assistant ${r.assistant} of ${r.n}`;
      if (r.broken) svg('text', { x: x(i), y: by + 52, 'text-anchor': 'middle', fill: C.prelim }, s).textContent = `broken ${r.broken} of ${r.n}`;
    }
  });
  svg('text', { x: W - R, y: H - 2, 'text-anchor': 'end', fill: C.faint }, s).textContent = 'log axis · measured points joined in order';

  // abliteration ladder
  const a = mp.abl, n = a.layers.length;
  const Wa = 800, Ha = 170, La = 104, Ra = 14, Ta = 14, cw = (Wa - La - Ra) / n;
  const s2 = svg('svg', { viewBox: `0 0 ${Wa} ${Ha}`, role: 'img', 'aria-label': 'Relative change per layer of the abliteration edit' }, $('#w-abl'));
  const mx = 0.03, yh = v => (v / mx) * 50;
  [['attn', 'attention output', 60], ['mlp', 'feed-forward output', 130]].forEach(([part, lab, base]) => {
    svg('text', { x: La - 6, y: base - 22, 'text-anchor': 'end', 'font-size': 11 }, s2).textContent = lab.split(' ')[0];
    a.layers.forEach((l, i) => {
      const v = a[part].ours[i] || 0;
      svg('rect', { x: La + i * cw + 1, y: base - yh(v), width: cw - 2, height: Math.max(v ? 1 : 0, yh(v)), fill: v ? C.accent : C.bg3 }, s2);
      if (!v) svg('rect', { x: La + i * cw + 1, y: base - 1, width: cw - 2, height: 1, fill: C.line }, s2);
    });
  });
  [0, 17, 51, 63].forEach(l => svg('text', { x: La + l * cw + cw / 2, y: Ha - 4, 'text-anchor': 'middle' }, s2).textContent = l);
  $('#w-abl-cap').innerHTML = `27B weights (revision 739e3c5b). Each bar: how much the edit changed that layer's output matrix (‖ΔW‖/‖W‖, about 2%; full height = 3%). Layers ${a.edited.ours.join(' to ')} changed, all along one direction; the others are untouched. In the original model, the direction's high end points at words such as ${a.top_words.map(w => `“${esc(w)}”`).join(', ')}. Word reading: 12 of the top 20 words fall on a word list fixed before the check, against at most 1 for any of 100 random directions.<sup class="c"><a href="#claim-C31">C31</a></sup>`;

  // nulls
  const rows = mp.nulls, el = $('#w-null');
  el.innerHTML = rows.map(r => {
    const lo2 = r.null_lo ?? null, hi2 = r.null_hi ?? null;
    const top = Math.max(r.real, hi2 ?? 0, 1) * 1.15, X = v => 100 * v / top;
    return `<div class="nullrow"><div class="nt">${esc(r.test)}</div><div class="nbar">
      ${lo2 != null && hi2 != null ? `<span class="band" style="left:${X(lo2)}%;width:${Math.max(1.5, X(hi2) - X(lo2))}%"></span>` : ''}
      <span class="dot" style="left:${X(r.real)}%"></span></div>
      <div class="nv">real ${r.real}${lo2 != null && hi2 != null ? ` · shuffled ${lo2} to ${hi2}` : ''}${r.rule ? ` · ${esc(r.rule)}` : ''}</div></div>`;
  }).join('');
}

// ---------- 7: Glimmer ----------
function glimmerChapter(mp) {
  const g = mp.glimmer;
  $('#g-waffle').innerHTML = g.unseeded_first_words.map(w => `<i class="${w.toLowerCase() === 'glimmer' ? 'g' : ''}" title="${esc(w)}"></i>`).join('');
  $('#g-side').innerHTML = `<div class="big">${g.unseeded_glimmer} of ${g.n_unseeded}</div><p>unhinted inventions begin with “Glimmer”.</p>
    <p>Across all ${g.n_all.toLocaleString()} inventions kept, ${g.distinct_folded_names.toLocaleString()} distinct names, led by:</p>
    <ol>${g.all_top5.map(([w, c]) => `<li>${esc(w)} · ${c}</li>`).join('')}</ol>`;
  $('#g-glimpses').innerHTML = `<p class="examples"><b>Three of the Glimmers, in the model's own words:</b> ${g.glimpses.map(t => `<q>${esc(t)}</q>`).join(' ')}</p>`;
}

// ---------- open questions ----------
const OPEN = [
  ['q-27b-push', 'Would pushing fail the same way on the 27B?', 'No steering has run on the main model.', 'Designed in outline.'],
  ['q-instruction', 'Is the reread about who the model is, or about any instruction?', 'Repeat the copy tests with system instructions that are not characters: answer in French, a favourite number, a fixed sign-off.', 'One 27B load, about $0.3 to $0.5.'],
  ['q-layers', 'Does it matter which layers are copied, or only how many?', 'Copy from below, and every other layer.', 'Same load.'],
  ['q-memories', 'Does the 27B keep kinds and rare names in two different memories?', 'In a five-character first look, the compact memory gave the rare demon Gusion only “a spirit from the Ars Goetia… a powerful duke commanding a host of demons”, without his name, while the look-back memory carried rare names. ◐ Preliminary · 27B · 5 characters. Is that familiarity, or how far back the name sits in the prompt, or how many tokens the name takes? Move the name from the start of the prompt to the end, under each memory.', 'Same load.'],
  ['q-coords', 'Can the map\'s own coordinates write the memory?', 'Writing coordinates at the prompt\'s positions was designed and never run. It is the bridge from where a character sits to summoning it from there.', 'Designed.'],
  ['q-validity', 'Does a character\'s place on the map predict where its replies land?', 'The registered validity test: prompt-side position against reply-side position, held out.', 'Designed.'],
  ['q-groups', 'Are there groups our census could not see?', 'A power check with planted clusters, and the census on the uncentred map.', 'Free, on data in hand.'],
  ['q-poles', 'Does the map have recurring directions beyond what its wording alone would give?', 'The search with a shuffled-text null and a text-embedding null, its threshold fixed in advance. No names or counts are shown until it reports.', 'Pre-registered, about $1.3; running.'],
  ['q-name-parts', 'Do the same late parts make other names?', 'Switch them off while the model plays a character, with larger samples than 15 answers.', 'Not yet designed.'],
  ['q-wells', 'Are the snaps the edges of wells, and where are the wells?', 'More pairs; a density test on the map; where drifting conversations end up. Is Glimmer one?', 'Not yet designed.'],
  ['q-audit', 'Would a human agree with the judge?', 'A blind audit of about 100 labels, stratified by cell.', 'Planned.'],
];
function openQuestions() {
  $('#oq').innerHTML = OPEN.map(([id, q, how, st]) => `<div id="${id}"><span class="chip str open">○ Open</span><b>${esc(q)}</b><p>${esc(how)}</p><p class="st">${esc(st)}</p></div>`).join('');
}

// ---------- the ledger: docs/paper.md rows; site notes without a row are listed after ----------
const statusClass = st => /withdrawn/i.test(st) ? 'failed' : /^(supported|robust)/i.test(st) ? 'supported' : /^open/i.test(st) ? 'open' : 'pending';
async function ledger() {
  const [paper, notes] = await Promise.all([getJSON('paper.json'), getJSON('notes.json').catch(() => [])]);
  const rows = new Map(paper.rows.map(r => [r.id, r]));
  document.querySelectorAll('sup.c a').forEach(a => {
    const id = a.getAttribute('href').replace('#claim-', '');
    const r = rows.get(id) || notes.find(n => n.id === id);
    if (!r) { a.parentElement.remove(); return; }
    if (!a.textContent) a.textContent = rows.has(id) ? id : 'note';
    a.title = r.claim;
  });
  const short = st => (st.match(/^[A-Za-z]+/) || [st])[0];
  let html = paper.rows.map(r => `<div class="lrow" id="claim-${esc(r.id)}"><div class="lhead"><span class="lid">${esc(r.id)}</span>
    <span class="lclaim">${esc(r.claim)}</span><span class="badge ${statusClass(r.status)}">${esc(short(r.status))}</span></div>
    <div class="lmeta">${esc(r.status)} · Evidence: ${r.evidence && r.evidence !== '—' ? `<code>${esc(r.evidence)}</code>` : 'none yet'}${r.needed && r.needed !== '—' ? ` · Still needed: ${esc(r.needed)}` : ''}</div></div>`).join('');
  if (notes.length) html += `<div class="lrow"><div class="lhead"><span class="lid">note</span><span class="lclaim">Numbers on this page that have no ledger row yet</span></div><ul class="ldetails">${notes.map(n => `<li id="claim-${esc(n.id)}">${esc(n.claim)}<span class="scope">${esc(n.scope || '')} · <code>${esc(n.source)}</code></span></li>`).join('')}</ul></div>`;
  $('#ledger-body').innerHTML = html;
  if (location.hash.startsWith('#claim-')) document.getElementById(location.hash.slice(1))?.scrollIntoView();
}

// ---------- boot ----------
async function main() {
  const skim = $('#skim');
  skim.onclick = () => { const on = !document.body.classList.contains('skim'); document.body.classList.toggle('skim', on); skim.setAttribute('aria-pressed', on); };
  ledger().catch(e => console.error('ledger', e));
  latest().catch(e => console.error('latest', e));
  openQuestions();
  const [steer, st, mp] = await Promise.all([getJSON('steer.json'), getJSON('story_steer.json'), getJSON('story_map.json')]);
  const run = (name, f) => { try { f(); } catch (e) { console.error(name, e); } };
  run('opening', () => opening(steer));
  run('insets', () => mapInsets(mp));
  run('push', () => pushChapter(st, steer));
  run('memory', () => memoryChapter(steer, st));
  run('snap', () => snapChapter(st));
  run('name', () => nameFirst(steer));
  run('parts', () => partsChapter(st, mp));
  run('glimmer', () => glimmerChapter(mp));
  loadMap().then(mapChapter).catch(e => console.error('map', e));
  const links = [...document.querySelectorAll('#toc a')];
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) links.forEach(a => a.classList.toggle('on', a.getAttribute('href') === '#' + e.target.id)); }), { rootMargin: '-40% 0px -55% 0px' });
  document.querySelectorAll('section.ch, section.latest').forEach(s => io.observe(s));
}
main();
