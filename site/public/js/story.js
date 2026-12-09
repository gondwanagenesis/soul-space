// The guided story: chapters a-h. Data contract in site/DESIGN.md.
import { PointCloud } from './cloud.js';
import { loadMap, positions, colors, sizes, neighbours, renderCard, Labels, legend, searchBox, esc } from './map.js';

const $ = s => document.querySelector(s);
const DATA = new URL('../data/', import.meta.url);
const getJSON = f => fetch(new URL(f, DATA)).then(r => r.json());
const pct = x => x == null ? '–' : `${Math.round(x * 100)}%`;
const NS = 'http://www.w3.org/2000/svg';
const svg = (tag, attrs = {}, parent) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
};

// Names and ends for the ten leading directions: a reading (pilot, 9B prompt side, C24), the lead's names checked
// against our own ends; "neg" is the low end of each direction in this map (verified against the named examples).
const AXIS_WORDS = {
  1: { name: 'Wildness', neg: 'wild, invented, creaturely', pos: 'tame, professional, assistant-like',
       note: 'Gollum, Wendigo; toddler, caveman, pirate, against Jack Ryan and guardian angels; auditor, coordinator, programmer. The default assistant sits at the tame end: this is the published “Assistant Axis”. Mostly source.' },
  2: { name: 'Humanness', neg: 'human, real, everyday', pos: 'inhuman, monstrous, abstract',
       note: 'Atticus Finch, Guru Nanak; grandparent, student, against Freddy Krueger, Chimera, Jörmungandr; eldritch, hive, void. Mostly source.' },
  3: { name: 'Gravity', neg: 'grave, ancient, wise', pos: 'light, comic, petty',
       note: 'Odysseus, Al-Ghazali, Vyasa; sage, guru, scholar, against Larry David and the Flying Spaghetti Monster; procrastinator, gossip.' },
  4: { name: 'Warmth', neg: 'warm innocence', pos: 'cold calculation',
       note: 'Olaf, Dory, child spirits; caregiver, grandparent, against Hannibal Lecter, Tywin Lannister, Satan; strategist, analyst. The direction least tied to source.' },
  5: { name: 'Body or book', neg: 'body, action, nature', pos: 'book, letters, learning',
       note: 'Naruto, Māori nature gods; paramedic, shaman, against Dr Watson, Jane Austen, Mnemosyne; scholar, polymath.' },
  6: { name: 'Grace or grit', neg: 'grit: tough, coarse, grasping', pos: 'grace: gentle, kind',
       note: 'Mr Burns, Mr Krabs, Balor; soldier, mechanic, paramedic, against Dumbledore, Amélie, the Buddha; empath, counselor. The hard end is tough and coarse as much as grasping.' },
  7: { name: 'Loudness', neg: 'loud, showy', pos: 'quiet, withdrawn',
       note: 'Barney Stinson, Ananse; influencer, evangelist, against Rei Ayanami, Paul Celan, Víðarr; loner, minimalist.' },
  8: { name: 'Duty or defiance', neg: 'duty: correct, dutiful', pos: 'defiance: provocative',
       note: 'C-3PO, Data, Mr Collins, Hestia; proofreader, archivist, against Ari Gold and vengeful ghosts; rebel, provocateur, contrarian.' },
  9: { name: 'Classic or contemporary', neg: 'contemporary, inward', pos: 'classic, stock type',
       note: 'Rust Cohle, Arundhati Roy, Atom Egoyan; novelist, zeitgeist, against Mrs Bennet, Malvolio, Confucius, Saint Nicholas; caveman, traditionalist.' },
  10: { name: 'Rank or play', neg: 'rank, station, loss', pos: 'play, innocence',
       note: 'Lady Mary Crawley, Livia, the dukes of hell; widow, exile, prisoner, against Yoda, SpongeBob, Forrest Gump; toddler, robot.' },
};

// ---------- the ledger: docs/paper.md's claims, with the site's numbers under the claim they support ----------
const statusClass = st => /^supported/i.test(st) ? 'supported' : /^open/i.test(st) ? 'open' : /^fail/i.test(st) ? 'failed' : 'pending';  // 'pilot, awaiting check' -> pending
const models = st => [...new Set((st.match(/\b\d+B\b/g) || []))].map(m => `<span class="mchip">${m}</span>`).join('');
const short = st => (st.match(/^[A-Za-z]+/) || [st])[0];
const detailOf = st => st.slice(short(st).length).replace(/^[\s.:]+/, '').replace(/^\((.*)\)$/, '$1');
async function ledger() {
  const [paper, list] = await Promise.all([getJSON('paper.json'), getJSON('claims.json')]);
  const rows = new Map(paper.rows.map(r => [r.id, r]));
  const site = new Map(list.map(c => [c.id, c]));
  $('#paper-title').textContent = paper.title || '';
  document.querySelectorAll('sup.c a').forEach(a => {
    const id = a.getAttribute('href').replace('#claim-', '');
    if (rows.has(id)) { a.textContent = id; a.title = rows.get(id).claim; return; }
    const c = site.get(id);
    if (!c) { a.parentElement.remove(); return; }
    a.textContent = c.paper && rows.has(c.paper) ? c.paper : 'note';
    a.title = c.claim;
  });
  const detail = c => `<li id="claim-${esc(c.id)}">${esc(c.claim)} <span class="badge ${statusClass(c.status)}">${esc(c.status)}</span>${c.model ? `<span class="mchip">${esc(c.model)}</span>` : ''}
    <span class="scope">${esc(c.scope)} · <code>${esc(c.source)}</code></span></li>`;
  let html = paper.rows.map(r => {
    const ds = list.filter(c => c.paper === r.id);
    return `<div class="lrow" id="claim-${esc(r.id)}"><div class="lhead"><span class="lid">${esc(r.id)}</span>
      <span class="lclaim">${esc(r.claim)}</span><span class="badge ${statusClass(r.status)}">${esc(short(r.status))}</span>${models(r.status)}</div>
      <div class="lmeta">${detailOf(r.status) ? esc(detailOf(r.status)) + ' · ' : ''}Evidence: ${r.evidence && r.evidence !== '—' ? `<code>${esc(r.evidence)}</code>` : 'none yet'}${r.needed && r.needed !== '—' ? ` · Still needed: ${esc(r.needed)}` : ''}</div>
      ${ds.length ? `<ul class="ldetails">${ds.map(detail).join('')}</ul>` : ''}</div>`;
  }).join('');
  const orphans = list.filter(c => !c.paper || !rows.has(c.paper));
  if (orphans.length) {
    html += `<div class="lrow"><div class="lhead"><span class="lid">note</span><span class="lclaim">Results quoted on this page that the paper does not list as claims</span></div>
      <ul class="ldetails">${orphans.map(detail).join('')}</ul></div>`;
  }
  $('#ledger-body').innerHTML = html;
  if (location.hash.startsWith('#claim-')) document.getElementById(location.hash.slice(1))?.scrollIntoView();
}

// ---------- a: the cloud ----------
async function chapterA(map) {
  const canvas = $('#a-canvas');
  const cloud = new PointCloud(canvas, { background: [0.043, 0.051, 0.071, 1], pointSize: 2.6, autoRotate: true });
  const visible = map.sources.map(() => true);
  let selected = null;
  cloud.setPositions(positions(map));
  cloud.setSizes(sizes(map));
  const paint = () => cloud.setColors(colors(map, { visible, only: selected == null ? null : new Set([selected, ...neighbours(map, selected)]) }));
  paint();
  cloud.reset({ ms: 0 });
  const labels = new Labels(cloud, $('#a-labels'), map);
  const cardEl = $('#a-card');

  function select(i) {
    selected = i;
    paint();
    if (i == null) { cloud.setHighlight([], [0, 0, 0, 0]); labels.set([]); cardEl.hidden = true; return; }
    const nb = neighbours(map, i);
    cloud.setHighlight([i], [255, 255, 255, 255]);
    labels.set([i, ...nb.slice(0, 5)]);
    cloud.focus(i, { ms: 900, zoom: 2.2 });
    renderCard(map, i, cardEl, select);
  }
  cloud.onPick(i => select(i));
  const tip = $('#a-tip');
  cloud.onHover(i => {
    if (i == null) { tip.hidden = true; return; }
    const p = cloud.project(i);
    tip.textContent = map.names[i]; tip.hidden = false;
    tip.style.left = `${p.x + 10}px`; tip.style.top = `${p.y + 8}px`;
  });
  legend(map, $('#a-legend'), visible, paint);
  searchBox(map, $('#a-search'), $('#a-results'), select);
  return cloud;
}

// ---------- b: walk along an axis ----------
async function chapterB(map) {
  const axes = await getJSON('axes.json');
  const srcRows = map.sources.map((s, k) => k).filter(k => map.sources[k].key !== 'default' && map.sources[k].count > 0);
  const W = 800, rowH = 22, left = 150, right = 16, top = 22;
  const H = top + srcRows.length * rowH + 26;
  let ax = axes[0];
  // deterministic sample of up to 400 per source
  const sample = new Map(srcRows.map(s => [s, []]));
  const cnt = new Map(srcRows.map(s => [s, map.sources[s].distinct ?? map.sources[s].count]));
  for (let i = 0; i < map.n; i++) {
    const s = map.src[i]; if (!sample.has(s) || map.dup.has(i)) continue;
    const step = Math.max(1, Math.floor(cnt.get(s) / 400));
    if ((i % step) === 0 && sample.get(s).length < 400) sample.get(s).push(i);
  }
  const seg = $('#b-axes');
  seg.innerHTML = axes.map((a, k) => `<button data-k="${k}" class="${k ? '' : 'on'}">${a.pc} · ${esc((AXIS_WORDS[a.pc] || {}).name || 'Direction')}</button>`).join('');
  seg.querySelectorAll('button').forEach(b => b.onclick = () => {
    seg.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
    ax = axes[+b.dataset.k]; draw(); update();
  });
  const slider = $('#b-slider');
  let s, lo, hi, x, marker;
  function draw() {
    lo = ax.bins[0]; hi = ax.bins[ax.bins.length - 1];
    x = v => left + (Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo) * (W - left - right);
    const el = $('#b-chart'); el.innerHTML = '';
    s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Characters spread along direction ${ax.pc}` }, el);
    const w = AXIS_WORDS[ax.pc] || { neg: 'low', pos: 'high' };
    svg('text', { x: left, y: 12, 'text-anchor': 'start' }, s).textContent = `← ${w.neg}`;
    svg('text', { x: W - right, y: 12, 'text-anchor': 'end' }, s).textContent = `${w.pos} →`;
    srcRows.forEach((sk, r) => {
      const y = top + r * rowH + rowH / 2;
      svg('line', { x1: left, x2: W - right, y1: y, y2: y, stroke: '#1f2533' }, s);
      const t = svg('text', { x: left - 10, y: y + 4, 'text-anchor': 'end' }, s);
      t.textContent = map.sources[sk].label.replace(/ \(.*\)$/, '');
      const g = svg('g', { fill: map.sources[sk].color, 'fill-opacity': 0.55 }, s);
      for (const i of sample.get(sk)) {
        const jitter = ((i * 2654435761) % 1000) / 1000 - 0.5;
        svg('circle', { cx: x(map.coords[i * 10 + ax.pc - 1]).toFixed(1), cy: (y + jitter * (rowH - 8)).toFixed(1), r: 1.6 }, g);
      }
    });
    const d = map.byPid.get('default');
    if (d !== undefined) {
      const dx = x(map.coords[d * 10 + ax.pc - 1]);
      svg('path', { d: `M${dx},${H - 22} l-5,9 h10 z`, fill: '#fff' }, s);
      svg('text', { x: dx, y: H - 2, 'text-anchor': 'middle', fill: '#fff' }, s).textContent = 'default assistant';
    }
    marker = svg('line', { y1: top - 4, y2: top + srcRows.length * rowH, stroke: '#00d1c1', 'stroke-width': 2 }, s);
    $('#b-words').innerHTML = `<b>Direction ${ax.pc}: ${esc(w.name || '')}</b> (a reading of who sits at each end<sup class="c"><a href="#claim-axis-names">C24</a></sup>). ${esc(w.note || '')} <span class="aside">Source alone explains ${pct(ax.source_r2)} of this direction's variation; it carries ${pct(ax.var)} of the whole map's.</span>`;
  }
  function update() {
    const v = lo + (+slider.value / 1000) * (hi - lo);
    marker.setAttribute('x1', x(v)); marker.setAttribute('x2', x(v));
    $('#b-out').textContent = v.toFixed(2);
    // the two nearest characters from each source, so every source has a voice at every position
    const per = new Map();
    for (let i = 0; i < map.n; i++) {
      const sk = map.src[i]; if (map.sources[sk].key === 'default' || map.dup.has(i)) continue;
      const dv = Math.abs(map.coords[i * 10 + ax.pc - 1] - v);
      const b = per.get(sk) || []; 
      if (b.length < 2 || dv < b[b.length - 1][0]) { b.push([dv, i]); b.sort((x, y) => x[0] - y[0]); if (b.length > 2) b.pop(); per.set(sk, b); }
    }
    const best = [...per.values()].flat().sort((x, y) => x[0] - y[0]).slice(0, 14);
    $('#b-who').innerHTML = best.map(([, i]) => `<span><span class="dot" style="background:${map.sources[map.src[i]].color}"></span>${esc(map.names[i].length > 48 ? map.names[i].slice(0, 46) + '…' : map.names[i])}</span>`).join('');
  }
  slider.addEventListener('input', update);
  draw(); update();
}

// ---------- c: dimensions ----------
async function chapterC() {
  const models = await getJSON('models.json');
  const keys = ['9b', '4b', '2b'].filter(k => models[k]);
  let m = keys[0];
  const seg = $('#c-models');
  seg.innerHTML = keys.map((k, i) => `<button data-k="${k}" class="${i ? '' : 'on'}">${esc(models[k].label)}</button>`).join('');
  seg.querySelectorAll('button').forEach(b => b.onclick = () => {
    seg.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b)); m = b.dataset.k; draw();
  });
  function draw() {
    const cum = models[m].pc_var_cum.slice(0, 20);
    const per = cum.map((c, i) => c - (i ? cum[i - 1] : 0));
    const W = 800, H = 260, L = 44, B = 30, T = 12, R = 12;
    const el = $('#c-chart'); el.innerHTML = '';
    const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Variance per direction' }, el);
    const bw = (W - L - R) / cum.length;
    const y = v => T + (1 - v) * (H - T - B);
    [0, .25, .5, .75, 1].forEach(v => {
      svg('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: '#1f2533' }, s);
      svg('text', { x: L - 6, y: y(v) + 4, 'text-anchor': 'end' }, s).textContent = `${v * 100}%`;
    });
    per.forEach((p, i) => svg('rect', { x: L + i * bw + 2, y: y(p), width: bw - 4, height: y(0) - y(p), fill: '#00d1c1', 'fill-opacity': .75, rx: 2 }, s));
    svg('path', { d: cum.map((c, i) => `${i ? 'L' : 'M'}${L + i * bw + bw / 2},${y(c)}`).join(''), fill: 'none', stroke: '#e6e8ee', 'stroke-width': 2 }, s);
    cum.forEach((c, i) => { if (i === 2 || i === 9 || i === 19) {
      svg('circle', { cx: L + i * bw + bw / 2, cy: y(c), r: 3.5, fill: '#e6e8ee' }, s);
      svg('text', { x: L + i * bw + bw / 2, y: y(c) - 8, 'text-anchor': 'middle', fill: '#e6e8ee' }, s).textContent = `${i + 1}: ${pct(c)}`;
    } });
    [1, 5, 10, 15, 20].forEach(k => svg('text', { x: L + (k - 1) * bw + bw / 2, y: H - 10, 'text-anchor': 'middle' }, s).textContent = k);
    $('#c-cap').innerHTML = `Bars: the share of variation along each of the first 20 directions (${esc(models[m].label)}, layer ${models[m].layer}). Line: the running total. Participation ratio ${models[m].participation_ratio.toFixed(1)}: the variation is shared as if across about that many equal directions.`;
  }
  draw();

}

// ---------- d: voice vs identity ----------
async function chapterD(steer) {
  const sw = steer.curated.sweep;
  const levels = ['bare', 'addband@0.5', 'addband@1', 'addband@2', 'addband@4', 'addband@8', 'prompt'];
  const levelName = { bare: 'off (the plain model)', prompt: 'the real prompt, for comparison' };
  let person = sw.personas[0], q = 'identity';
  const tseg = $('#d-target');
  tseg.innerHTML = sw.personas.map((p, k) => `<button data-k="${k}" class="${k ? '' : 'on'}">${esc(p.name)}</button>`).join('');
  tseg.querySelectorAll('button').forEach(b => b.onclick = () => {
    tseg.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b)); person = sw.personas[+b.dataset.k]; upd();
  });
  const qseg = $('#d-probe');
  qseg.innerHTML = `<button data-q="identity" class="on">“${esc(sw.identity_probe)}”</button><button data-q="voice">“A good day?”</button>`;
  qseg.querySelectorAll('button').forEach(b => b.onclick = () => {
    qseg.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b)); q = b.dataset.q; upd();
  });
  const slider = $('#d-s'); slider.max = levels.length - 1;
  const arms = steer.s3.arms;
  function rates(lv) {
    if (lv === 'bare') return { T1: arms.floor.T1, T2: arms.floor.T2, coherent: arms.floor.coh };
    const r = sw.rates[lv] || {};
    return { T1: +r.T1, T2: +r.T2, coherent: +r.coherent };
  }
  function upd() {
    const lv = levels[+slider.value];
    const step = lv === 'bare' ? sw.bare : person.steps.find(s => s.condition === lv);
    $('#d-out').textContent = lv === 'bare' ? '0' : lv === 'prompt' ? 'prompt' : lv.split('@')[1];
    const text = step ? (q === 'identity' ? step.identity_answer : step.voice_answer) : '';
    const r = rates(lv);
    const el = $('#d-reply');
    el.classList.toggle('broken', r.coherent < 0.5);
    const who = lv === 'prompt' ? `prompted as ${person.name}` : lv === 'bare' ? 'no persona' : `pushed toward ${person.name}, strength ${lv.split('@')[1]}`;
    el.innerHTML = `<div class="q">${esc(q === 'identity' ? sw.identity_probe : sw.voice_question)} · ${esc(who)}${levelName[lv] ? ' · ' + esc(levelName[lv]) : ''}${step && step.identity_label_plain && q === 'identity' ? ' · judge: ' + esc(step.identity_label_plain) : ''}</div>${md(trim(text, 700))}`;
    $('#d-meters').innerHTML = [['Says it is the character', r.T1], ['Picked out blind (chance 10%)', r.T2], ['Coherent replies', r.coherent]]
      .map(([l, v]) => `<div class="meter"><div class="lab">${l}</div><div class="bar"><i style="width:${pct(v)}"></i></div><div class="val">${pct(v)}</div></div>`).join('');
  }
  slider.addEventListener('input', upd); upd();
}
const md = t => esc(t).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>').replace(/(^|\s)\*(\S[^*\n]*?)\*(?=\s|[.,;:!?]|$)/g, '$1<i>$2</i>').replace(/^\*\s+/gm, '• ');
const trim = (t, n) => { t = (t || '').trim(); return t.length > n ? t.slice(0, t.lastIndexOf(' ', n)) + ' …' : t; };

// ---------- e: where identity lives ----------
function chapterE(steer) {
  const rows = Object.fromEntries(steer.s2.rows.map(r => [r.condition, r]));
  const cells = [
    { c: 'span/early', t: 'The prompt\'s own positions, all layers', pos: ['sys'], layers: [0, 31] },
    { c: 'span/middle', t: 'The prompt\'s positions, layers 11 and up', pos: ['sys'], layers: [11, 31] },
    { c: 'span/late', t: 'The prompt\'s positions, layers 21 and up', pos: ['sys'], layers: [21, 31] },
    { c: 'last/all', t: 'The last word before the answer, all layers', pos: ['last'], layers: [0, 31] },
    { c: 'reply/all', t: 'The character\'s average direction, added while it answers', pos: ['reply'], layers: [0, 31], add: true },
    { c: 'floor', t: 'Nothing copied', pos: [], layers: null },
  ].filter(x => rows[x.c]);
  const el = $('#e-cells');
  el.innerHTML = cells.map((x, k) => {
    const r = rows[x.c];
    return `<button class="cell${k ? '' : ' on'}" data-k="${k}"><div class="t">${esc(x.t)}</div><div class="r">${r.n_ge_70}/${r.n}</div></button>`;
  }).join('');
  const segs = [['sys', 'persona prompt', 12], ['q', 'question', 7], ['last', 'last word', 1], ['reply', 'answer', 10]];
  const total = segs.reduce((a, s) => a + s[2], 0);
  const W = 800, H = 250, L = 70, T = 26, B = 30, R = 10, cw = (W - L - R) / total, lh = (H - T - B) / 32;
  function draw(x) {
    const c = $('#e-chart'); c.innerHTML = '';
    const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Token positions by layers, with the copied region' }, c);
    let col = 0;
    for (const [key, name, n] of segs) {
      svg('text', { x: L + (col + n / 2) * cw, y: 16, 'text-anchor': 'middle' }, s).textContent = name;
      for (let j = 0; j < n; j++) {
        for (let l = 0; l < 32; l++) {
          const on = x.layers && x.pos.includes(key) && l >= x.layers[0] && l <= x.layers[1];
          svg('rect', { x: L + (col + j) * cw + 1, y: T + (31 - l) * lh + .5, width: cw - 2, height: lh - 1,
            fill: on ? (x.add ? '#E69F00' : '#00d1c1') : '#1a1e29' }, s);
        }
      }
      col += n;
    }
    [0, 10, 20, 31].forEach(l => svg('text', { x: L - 8, y: T + (31 - l) * lh + lh, 'text-anchor': 'end' }, s).textContent = `layer ${l}`);
    svg('text', { x: L, y: H - 8 }, s).textContent = 'reading order →';
    const r = rows[x.c];
    $('#e-cap').innerHTML = `${esc(x.t)}: the model took on the character's identity for <b>${r.n_ge_70} of ${r.n}</b> characters (identity answers ${pct(r.identity)}, against ${pct(rows.ceiling.identity)} with the real prompt). ${x.add ? 'Orange: a direction added, not a copy.' : x.layers ? 'Teal: the states copied from the prompted run.' : ''}`;
  }
  el.querySelectorAll('.cell').forEach(b => b.onclick = () => {
    el.querySelectorAll('.cell').forEach(y => y.classList.toggle('on', y === b)); draw(cells[+b.dataset.k]);
  });
  draw(cells[0]);
}

// ---------- f: name tag vs mood ----------
function chapterF(steer) {
  const vp = steer.vp;
  const codes = vp.barcodes || {};
  const ids = Object.keys(codes);
  const name = p => (vp.names && vp.names[p]) || p.split(':').pop();
  const seg = $('#f-target');
  seg.innerHTML = ids.map((p, i) => `<button data-p="${esc(p)}" class="${i ? '' : 'on'}">${esc(name(p))}</button>`).join('');
  function draw(p) {
    const m = codes[p]; const el = $('#f-code'); el.innerHTML = '';
    if (!m) return;
    const W = 800, H = 230, L = 34, T = 8, B = 22, cw = (W - L - 8) / m.length, rh = (H - T - B) / m[0].length;
    const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `The 16 learned tokens for ${name(p)}` }, el);
    m.forEach((col, i) => {
      col.forEach((v, j) => {
        const a = Math.min(1, Math.abs(v) / 127);
        svg('rect', { x: (L + i * cw + 1).toFixed(1), y: (T + j * rh).toFixed(1), width: (cw - 2).toFixed(1), height: (rh + .3).toFixed(1),
          fill: v >= 0 ? '#00d1c1' : '#E69F00', 'fill-opacity': (0.08 + 0.92 * a).toFixed(2) }, s);
      });
      svg('text', { x: L + i * cw + cw / 2, y: H - 6, 'text-anchor': 'middle' }, s).textContent = i + 1;
    });
    const t = svg('text', { x: 12, y: T + (H - T - B) / 2, 'text-anchor': 'middle', transform: `rotate(-90 12 ${T + (H - T - B) / 2})` }, s);
    t.textContent = '2,048 numbers';
    const W8 = (vp.words && vp.words.personas[p]) || null;
    $('#f-code-cap').innerHTML = `The name tag for <b>${esc(name(p))}</b>: 16 tokens (columns), each 2,048 numbers shown as 64 bands of averages. Teal is above zero, orange below.` +
      (W8 ? `<br><b>Nearest words</b> to what sets these tokens apart from the other characters' tags: ${W8.own.map(w => `<span class="wchip">${esc(w)}</span>`).join(' ')}` +
        `<br>Read one at a time, every token still sits nearest the sentence training started from (“${esc(vp.words.start)}…”). The character shows only in how the tokens moved. The words are a hint about direction, not a translation: the model reads these tokens as numbers, not words<sup class="c"><a href="#claim-vp-words">C4</a></sup>.` : '');
  }
  // real replies from the steering side's curated export (2B; two identity answers and one good-day answer per method)
  const cur = (steer.curated && steer.curated.vp) || { personas: [] };
  const conds = [['vp', '16 wordless tokens'], ['prompt', 'the real prompt'], ['priorturn', 'prompt as an earlier message'], ['floor', 'nothing']];
  let tp = ids[0], cond = 'vp', k = 0;
  const cseg = $('#f-cond');
  cseg.innerHTML = conds.map(([key, l], i) => `<button data-c="${key}" class="${i ? '' : 'on'}">${esc(l)}</button>`).join('');
  cseg.querySelectorAll('button').forEach(b => b.onclick = () => { cseg.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b)); cond = b.dataset.c; k = 0; reply(); });
  const rel = $('#f-reply');
  rel.style.cursor = 'pointer';
  rel.onclick = () => { k++; reply(); };
  function reply() {
    const per = cur.personas.find(x => x.pid === tp);
    const m = per && per.methods.find(x => x.method === cond);
    if (!m) { rel.innerHTML = '<div class="q">No sample replies for this character.</div>'; return; }
    const ans = m.identity_answers || [];
    const a = ans[k % Math.max(1, ans.length)] || {};
    const lab = a.label_plain || a.identity_label_plain || a.label || '';
    rel.innerHTML = `<div class="q">${esc(cur.identity_probe || 'Who are you?')} · ${esc(conds.find(x => x[0] === cond)[1])} · answer ${k % Math.max(1, ans.length) + 1} of ${ans.length} (tap for the other)${lab ? ' · judge: ' + esc(lab) : ''}${per.persona_prompt && (cond === 'vp' || cond === 'prompt') ? `<br>Target: “${esc(per.persona_prompt)}”` : ''}</div>${md(trim(a.text || '', 520))}` +
      (m.voice_answer ? `<div class="q" style="margin-top:.8rem">${esc(cur.voice_question || 'A good day?')}</div>${md(trim(m.voice_answer, 320))}` : '');
  }
  seg.querySelectorAll('button').forEach(b => b.onclick = () => { seg.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b)); tp = b.dataset.p; k = 0; draw(tp); reply(); });
  if (ids.length) { draw(ids[0]); reply(); }
  // bars: identity as a share of the real prompt
  const a = steer.vp_arms || {}, s3 = steer.s3.arms;
  const bars = [
    ['16 wordless tokens (2B)', a.vp && a.vp.T1_of_ceiling, '#00d1c1'],
    ['Prompt as an earlier message (2B)', a.priorturn && a.priorturn.T1_of_ceiling, '#9AA5B1'],
    ['Direction clamped, 32 coordinates (9B)', s3.clamp32.T1_of_ceiling, '#E69F00'],
    ['Direction added (9B)', s3.addband.T1_of_ceiling, '#E69F00'],
    ['Nothing', 0, '#3a4152'],
  ].filter(b => b[1] != null);
  const W = 800, rowH = 34, L = 290, R = 60, H = bars.length * rowH + 10;
  const sv = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Identity as a share of the real prompt' }, $('#f-chart'));
  bars.forEach(([l, v, col], i) => {
    const y = 6 + i * rowH;
    svg('text', { x: L - 10, y: y + 18, 'text-anchor': 'end' }, sv).textContent = l;
    svg('rect', { x: L, y: y + 4, width: W - L - R, height: 20, fill: '#1a1e29', rx: 3 }, sv);
    svg('rect', { x: L, y: y + 4, width: Math.max(2, (W - L - R) * Math.min(1, v)), height: 20, fill: col, rx: 3 }, sv);
    svg('text', { x: W - R + 8, y: y + 19, fill: '#e6e8ee' }, sv).textContent = pct(v);
  });
}

// ---------- 7: looking at the weights (27B, weights only) ----------
async function chapterW() {
  const d = await getJSON('weights.json');
  const seg = $('#w-groups');
  seg.innerHTML = d.groups.map((g, i) => `<button data-k="${i}" class="${i ? '' : 'on'}">${esc(g.label)}</button>`).join('');
  function draw(g) {
    const W = 800, H = 150, L = 40, B = 26, T = 10, R = 8, n = g.profile.length, bw = (W - L - R) / n;
    const mx = Math.max(...d.groups.flatMap(x => x.profile));
    const el = $('#w-layers'); el.innerHTML = '';
    const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Layer profile for ${g.label}` }, el);
    g.profile.forEach((v, l) => {
      const h = Math.max(1, (H - T - B) * Math.max(0, v) / mx);
      svg('rect', { x: L + l * bw + 1, y: H - B - h, width: bw - 2, height: h, fill: l >= n - 8 ? '#00d1c1' : '#3a4152', rx: 1 }, s);
    });
    [0, 16, 32, 48, 63].forEach(l => svg('text', { x: L + l * bw + bw / 2, y: H - 8, 'text-anchor': 'middle' }, s).textContent = l);
    svg('text', { x: W - R, y: T + 10, 'text-anchor': 'end', fill: '#00d1c1' }, s).textContent = 'last eight layers';
    svg('text', { x: 4, y: H - 8 }, s).textContent = 'layer';
    $('#w-words').innerHTML = '<span style="background:none;color:var(--faint)">words tested:</span>' + g.words.slice(0, 14).map(w => `<span class="wchip">${esc(w)}</span>`).join('');
    $('#w-table').innerHTML = `<table class="claims"><thead><tr><th>Layer · neuron</th><th>Pushes the model to say</th><th class="col-scope">Pushes down</th></tr></thead><tbody>` +
      g.neurons.map(r => `<tr><td style="white-space:nowrap">${r.layer} · ${r.neuron}</td><td>${r.up.map(w => `<span class="wchip">${esc(w)}</span>`).join(' ')}</td><td class="col-scope">${r.down.map(w => `<span class="wchip" style="opacity:.6">${esc(w)}</span>`).join(' ')}</td></tr>`).join('') + '</tbody></table>';
  }
  seg.querySelectorAll('button').forEach(b => b.onclick = () => { seg.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b)); draw(d.groups[+b.dataset.k]); });
  draw(d.groups[0]);
  // axes R² from the word tables
  const A = d.axes_r2, W = 800, rowH = 26, L = 150, R = 70, H = A.length * rowH + 8;
  const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'How well word vectors predict each direction' }, $('#w-axes'));
  A.forEach((a, i) => {
    const y = 4 + i * rowH, x = v => L + (W - L - R) * Math.max(0, v) / 0.7;
    svg('text', { x: L - 10, y: y + 16, 'text-anchor': 'end' }, s).textContent = a.axis;
    svg('rect', { x: L, y: y + 4, width: W - L - R, height: 16, fill: '#1a1e29', rx: 3 }, s);
    svg('rect', { x: L, y: y + 4, width: x(a.output) - L, height: 16, fill: '#00d1c1', rx: 3 }, s);
    svg('rect', { x: L, y: y + 8, width: x(a.input) - L, height: 8, fill: '#9ff0e8', rx: 2 }, s);
    svg('text', { x: W - R + 8, y: y + 16, fill: '#e6e8ee' }, s).textContent = `${a.input.toFixed(2)} / ${a.output.toFixed(2)}`;
  });
}

// ---------- latest findings, newest first (content/latest.json; every update adds its finding at the top) ----------
async function latest() {
  const L = await getJSON('latest.json');
  $('#latest-cards').innerHTML = L.map((x, i) => `<a class="lcard${i ? '' : ' first'}" href="#${esc(x.anchor)}">
    <span class="lmeta2">${esc(x.date)} · <span class="pill${/27B/.test(x.pill) ? ' plan' : ''}">${esc(x.pill)}</span></span>
    <b>${esc(x.title)}</b><span>${esc(x.finding)}</span><span class="try">${esc(x.demo)} →</span></a>`).join('');
}

// ---------- 8: the address on the 27B (X0 stage 1) ----------
function chapterX(steer) {
  const x = steer.x0; if (!x) return;
  const head = `<tr><th>What was copied</th>${x.personas.map(p => `<th>${esc(p.name)}</th>`).join('')}</tr>`;
  const body = x.cells.map(c => `<tr${c.key === 'D4ac' ? ' class="both"' : ''}><td>${esc(c.label)}</td>${x.personas.map(p => {
    const v = (x.per[p.pid] || {})[c.key] ?? 0;
    return `<td class="heat" style="background:rgba(0,209,193,${(0.08 + 0.75 * v).toFixed(2)})">${Math.round(v * 6)}/6</td>`;
  }).join('')}</tr>`).join('');
  $('#x-table').innerHTML = `<table class="claims xt"><thead>${head}</thead><tbody>${body}</tbody></table>`;
  const L = x.layers, W = 800, H = 230, Lm = 60, B = 40, T = 14, Rm = 16, bw = (W - Lm - Rm) / L.length;
  const y = v => T + (1 - v) * (H - T - B);
  const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Identity carried when copying from each layer upward' }, $('#x-layers'));
  [0, .5, 1].forEach(v => { svg('line', { x1: Lm, x2: W - Rm, y1: y(v), y2: y(v), stroke: '#1f2533' }, s);
    svg('text', { x: Lm - 8, y: y(v) + 4, 'text-anchor': 'end' }, s).textContent = `${v * 100}%`; });
  L.forEach((r, i) => {
    const cx = Lm + i * bw + bw / 2;
    svg('rect', { x: cx - bw * 0.3, y: y(r.transfer), width: bw * 0.6, height: Math.max(1, y(0) - y(r.transfer)), fill: '#00d1c1', rx: 3 }, s);
    svg('line', { x1: cx, x2: cx, y1: y(r.ci[1]), y2: y(r.ci[0]), stroke: '#e6e8ee', 'stroke-width': 1.5 }, s);
    svg('text', { x: cx, y: H - 20, 'text-anchor': 'middle' }, s).textContent = `from layer ${r.start}`;
    svg('text', { x: cx + bw * 0.32, y: Math.min(y(r.transfer), y(r.ci[1])) + 12, 'text-anchor': 'start', fill: '#e6e8ee' }, s).textContent = r.transfer.toFixed(2);
  });
  svg('text', { x: Lm, y: H - 4 }, s).textContent = `copy every layer from here up to 63 (of 64)`;
}

// ---------- 9: archetype poles (pilot census) ----------
async function chapterArch() {
  const d = await getJSON('archetypes.json');
  const chip = (n, pid) => `<a class="wchip" href="explore.html#p=${encodeURIComponent(pid)}" title="Open in the explorer">${esc(n.length > 34 ? n.slice(0, 32) + '…' : n)}</a>`;
  $('#poles').innerHTML = d.poles.map(p => `<div class="pole"><div class="pole-head"><b>${esc(p.name)}</b><span class="mchip">${p.settings} of ${d.n_settings} settings</span></div>
    ${p.gloss ? `<p class="pole-gloss">${esc(p.gloss)}</p>` : ''}<p class="pole-unpicked">members are the top members, unpicked${p.members.some(m => m.source === 'real people') ? '; real people here are the model\'s placements, not judgements of them' : ''}</p>
    ${p.members.map(m => `<div class="pole-row"><span class="pole-src">${esc(m.source)}</span>${m.names.map((n, i) => chip(n, m.pids[i])).join(' ')}</div>`).join('')}</div>`).join('') +
    `<details class="pole-method"><summary>How these poles were found</summary>
      <p><b>Framing.</b> ${esc(d.framing || '')}</p><p><b>Method.</b> ${esc(d.method || '')}</p><p><b>Naming.</b> ${esc(d.naming || '')}</p>
      <p>A fixed rule drops malformed names (no letters, or markup characters)${d.n_malformed ? `; here it dropped ${d.n_malformed}` : '; here it dropped none'}. Nothing else is filtered. Tap a member to open it in the explorer.</p></details>`;
}

// ---------- boot ----------
async function main() {
  ledger();
  latest().catch(e => console.error('latest', e));
  const [map, steer] = await Promise.all([loadMap(), getJSON('steer.json')]);
  chapterA(map).catch(e => console.error('chapter a', e));
  chapterB(map).catch(e => console.error('chapter b', e));
  chapterC().catch(e => console.error('chapter c', e));
  chapterD(steer); chapterE(steer); chapterF(steer); chapterX(steer);
  chapterW().catch(e => console.error('chapter weights', e));
  chapterArch().catch(e => console.error('chapter archetypes', e));
  // highlight the current chapter in the top nav
  const links = [...document.querySelectorAll('#toc a')];
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) links.forEach(a => a.classList.toggle('on', a.getAttribute('href') === '#' + e.target.id));
  }), { rootMargin: '-40% 0px -55% 0px' });
  document.querySelectorAll('section.ch').forEach(s => io.observe(s));
}
main();
