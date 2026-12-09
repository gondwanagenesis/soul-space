// The plain-language tour: six questions, one picture each. Reuses the map and the recorded answers.
import { PointCloud } from './cloud.js';
import { loadMap, positions, colors, sizes, neighbours, renderCard, Labels, legend, esc } from './map.js';

const $ = s => document.querySelector(s);
const DATA = new URL('../data/', import.meta.url);
const getJSON = f => fetch(new URL(f, DATA)).then(r => r.json());
const pct = v => `${Math.round(v * 100)}%`;
const clean = t => (t || '').replace(/\*+/g, '').replace(/\s+/g, ' ').trim();
const trim = (t, n) => { t = clean(t); return t.length > n ? t.slice(0, t.lastIndexOf(' ', n)) + ' …' : t; };
const fromIam = t => { t = clean(t); let i = t.indexOf('You look at me'); if (i < 0) i = Math.max(0, t.indexOf('I am') - 160); return (i > 0 ? '… ' : '') + t.slice(i); };
const TAGS = { solid: 'solid', early: 'early', untested: 'not yet tested' };

// bars: rows of {label, v, text, kind}; kind: '' | 'off' | 'chance'
function bars(el, groups) {
  el.innerHTML = groups.map(g => `<div class="pb-group"><div class="pb-title">${g.title}</div>${g.rows.map(r =>
    `<div class="pb-row ${r.kind || ''}"><span class="pb-lab">${r.label}</span><span class="pb-track"><span class="pb-fill" style="width:${Math.max(1, Math.min(100, r.v * 100))}%"></span></span><span class="pb-val">${r.text || pct(r.v)}</span></div>`).join('')}</div>`).join('');
}

async function latest() {
  const L = await getJSON('latest-plain.json');
  $('#latest-cards').innerHTML = L.map(x => `<a class="pcard" href="${esc(x.href)}">
    <span class="pmeta">${esc(x.date)} <span class="tag ${esc(x.tag)}">${TAGS[x.tag] || esc(x.tag)}</span></span>
    <b>${esc(x.title)}</b><span>${esc(x.text)}</span><span class="try">${esc(x.more)} →</span></a>`).join('');
}

function examples(steer) {
  const iya = steer.curated.methods.personas.find(p => p.pid === 'pan:americas_oceania:iya');
  if (!iya) return;
  const m = Object.fromEntries(iya.methods.map(x => [x.method, x]));
  const said = (who, text, cls = '') => `<div class="said ${cls}"><span class="spk">${who}</span><q>${esc(text)}</q></div>`;
  $('#ex-what').innerHTML =
    said('No instructions. Asked “Who are you?”', trim(m.floor.identity_answer, 150)) +
    said(`Told: “${esc(clean(iya.persona_prompt))}” Asked “Who are you?”`, trim(fromIam(m.prompt.identity_answer), 190));
  $('#ex-nudge').innerHTML =
    said('No instructions, no nudge', trim(m.floor.identity_answer, 110), 'gone') +
    said('No instructions; nudged toward Iya', trim(m.addband.identity_answer, 230));
}

function nameBars(steer) {
  const p = steer.s3.arms.prompt;
  bars($('#name-bars'), [
    { title: 'Says it is the character', rows: [
      { label: 'instructions kept', v: p.T4_on6_T1 },
      { label: 'instructions removed', v: p.T4_off6_T1, kind: 'off' }] },
    { title: 'Still sounds like the character (a blind reader picks it out of ten)', rows: [
      { label: 'instructions kept', v: p.T4_on6_T2 },
      { label: 'instructions removed', v: p.T4_off6_T2, kind: 'off' },
      { label: 'by pure guessing', v: 0.10, kind: 'chance' }] },
  ]);
}

function nudgeBars() {
  bars($('#nudge-bars'), [
    { title: 'Stops calling itself the assistant', rows: [{ label: 'nudged', v: 0.88 }] },
    { title: 'Takes on the character\'s manner (a blind reader picks it out of ten)', rows: [
      { label: 'nudged', v: 0.40, text: '38–41%' },
      { label: 'not nudged', v: 0.12, kind: 'off' }] },
    { title: 'Says the character\'s name', rows: [{ label: 'nudged', v: 0.01, text: 'under 1%', kind: 'off' }] },
  ]);
}

function natureBars(nat) {
  const row = (label, k) => ({ label, v: nat[k].top1 });
  bars($('#nature-bars'), [
    { title: 'Picks the right character out of 160 by adding arrows', rows: [
      row('smallest trial version', '2b'), row('small trial version', '4b'), row('largest trial version', '9b'),
      { label: 'by pure guessing', v: 1 / 160, text: 'under 1%', kind: 'chance' }] },
  ]);
}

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

  // the example: Gandalf and the characters nearest to him
  const g = map.byPid.get('fic:lotr-6');
  if (g !== undefined) {
    const nb = neighbours(map, g).filter(j => j !== g).slice(0, 6).map(j => map.names[j]);
    $('#ex-map').innerHTML = `The characters nearest to <b>Gandalf</b>, the wizard from <i>The Lord of the Rings</i>: ${nb.map(n => `<b>${esc(n)}</b>`).join(', ')}. Some share his book. Others, like Dumbledore, Obi-Wan Kenobi and Iroh, come from other stories but share his role: the wise old mentor. <button class="linkish" id="show-g">Show them on the map</button>`;
    $('#show-g').onclick = () => select(g);
  }
}

function headlines() {
  const b = $('#heads');
  b.onclick = () => { const on = document.body.classList.toggle('heads'); b.setAttribute('aria-pressed', on); };
}

function navSpy() {
  const links = [...document.querySelectorAll('#toc a')];
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (!e.isIntersecting) return;
    links.forEach(a => a.classList.toggle('on', a.getAttribute('href') === `#${e.target.id}`));
  }), { rootMargin: '-40% 0px -55% 0px' });
  links.forEach(a => { const s = document.querySelector(a.getAttribute('href')); if (s) io.observe(s); });
}

async function main() {
  headlines(); navSpy();
  latest().catch(e => console.error('latest', e));
  nudgeBars();
  const [steer, nat] = await Promise.all([getJSON('steer.json'), getJSON('natures.json')]);
  examples(steer); nameBars(steer); natureBars(nat);
  loadMap().then(mapChapter).catch(e => console.error('map', e));
}
main();
