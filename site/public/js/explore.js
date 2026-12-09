// Full-screen explorer: chapter a without the story. State in the URL hash: #p=<pid>&ax=0,1,2&m=9b
import { PointCloud } from './cloud.js';
import { loadMap, loadAligned, positions, colors, sizes, neighbours, renderCard, Labels, legend, searchBox } from './map.js';

const $ = s => document.querySelector(s);

async function newest() {
  const L = await fetch('data/latest.json').then(r => r.json());
  const a = $('#x-new'); if (!L.length) return;
  a.href = `researchers.html#${L[0].anchor}`; a.textContent = `New: ${L[0].title} →`; a.hidden = false;
}

async function main() {
  newest().catch(() => {});
  const map = await loadMap();
  const cloud = new PointCloud($('#x-canvas'), { background: [0.043, 0.051, 0.071, 1], pointSize: 2.4 });
  const visible = map.sources.map(() => true);
  const labels = new Labels(cloud, $('#x-labels'), map);
  const cardEl = $('#x-card');
  const st = { ax: [0, 1, 2], m: '9b', sel: null, fade: true };

  // restore from hash
  const h = new URLSearchParams(location.hash.slice(1));
  if (h.get('ax')) { const a = h.get('ax').split(',').map(Number); if (a.length === 3 && a.every(x => x >= 0 && x < 10)) st.ax = a; }
  if (['9b', '4b', '2b', 'reply'].includes(h.get('m'))) st.m = h.get('m');

  const sels = [$('#x-ax0'), $('#x-ax1'), $('#x-ax2')];
  sels.forEach((s, j) => {
    s.innerHTML = map.pc_var.map((v, k) => `<option value="${k}">Direction ${k + 1} (${Math.round(v * 100)}%)</option>`).join('');
    s.value = st.ax[j];
    s.onchange = () => { st.ax[j] = +s.value; st.m = '9b'; $('#x-model').value = '9b'; place(600); };
  });
  $('#x-model').value = st.m;
  $('#x-model').onchange = () => { st.m = $('#x-model').value; place(800); };
  $('#x-fade').onchange = () => { st.fade = $('#x-fade').checked; paint(); };
  $('#x-reset').onclick = () => { select(null); cloud.reset({ ms: 600 }); };

  let reply = null;   // {rows: Set, pos: Float32Array n*3} for the reply-side map (576 personas)
  async function loadReply() {
    if (!reply) {
      const r = await fetch('data/reply576.json').then(x => x.json());
      const pos = new Float32Array(map.n * 3);
      r.rows.forEach((i, k) => { pos[i * 3] = r.xyz[k * 3]; pos[i * 3 + 1] = r.xyz[k * 3 + 1]; pos[i * 3 + 2] = r.xyz[k * 3 + 2]; });
      reply = { rows: new Set(r.rows), pos };
    }
    return reply;
  }
  async function place(ms) {
    if (st.m === 'reply') {
      const r = await loadReply();
      paint();
      cloud.setPositions(r.pos, { animate: ms });
    } else {
      const al = st.m === '9b' ? null : await loadAligned(map, st.m);
      paint();
      cloud.setPositions(positions(map, st.ax, al), { animate: ms });
    }
    if (ms) cloud.reset({ ms });
    writeHash();
  }
  function paint() {
    const only = st.sel == null ? null : new Set([st.sel, ...neighbours(map, st.sel)]);
    const c = colors(map, { visible, fadeUnstable: st.fade && st.m !== 'reply', only });
    if (st.m === 'reply' && reply) for (let i = 0; i < map.n; i++) if (!reply.rows.has(i)) c[i * 4 + 3] = 0;
    cloud.setColors(c);
  }
  function writeHash() {
    const p = new URLSearchParams();
    if (st.sel != null) p.set('p', map.ids[st.sel]);
    if (st.ax.join() !== '0,1,2') p.set('ax', st.ax.join());
    if (st.m !== '9b') p.set('m', st.m);
    history.replaceState(null, '', p.toString() ? '#' + p : location.pathname);
  }
  function select(i) {
    st.sel = i; paint(); writeHash();
    if (i == null) { cloud.setHighlight([], [0, 0, 0, 0]); labels.set([]); cardEl.hidden = true; return; }
    cloud.setHighlight([i], [255, 255, 255, 255]);
    labels.set([i, ...neighbours(map, i).slice(0, 6)]);
    cloud.focus(i, { ms: 900, zoom: 2.4 });
    renderCard(map, i, cardEl, select);
  }

  cloud.setSizes(sizes(map));
  await place(0);
  cloud.reset({ ms: 0 });
  cloud.onPick(select);
  const tip = $('#x-tip');
  cloud.onHover(i => {
    if (i == null) { tip.hidden = true; return; }
    const p = cloud.project(i);
    tip.textContent = map.names[i]; tip.hidden = false;
    tip.style.left = `${p.x + 10}px`; tip.style.top = `${p.y + 8}px`;
  });
  legend(map, $('#x-legend'), visible, paint);
  searchBox(map, $('#x-search'), $('#x-results'), select);
  const pid = h.get('p');
  if (pid && map.byPid.has(pid)) select(map.byPid.get(pid));
}
main();
