const buttons = [...document.querySelectorAll('[data-filter]')], query = document.querySelector('#query');
const groups = [...document.querySelectorAll('.group')], entries = [...document.querySelectorAll('details[data-status]')];
let active = 'all';
function apply() {
  const q = query.value.trim().toLowerCase();
  let shown = 0;
  entries.forEach(e => {
    e.hidden = (active !== 'all' && e.dataset.status !== active) || (q && !e.textContent.toLowerCase().includes(q));
    if (!e.hidden) shown++;
  });
  groups.forEach(g => g.hidden = ![...g.querySelectorAll('details')].some(e => !e.hidden));
  document.querySelector('#result').textContent = shown + ' / ' + entries.length + ' gates';
  buttons.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.filter === active)));
}
buttons.forEach(b => b.addEventListener('click', () => { active = b.dataset.filter; apply(); }));
query.addEventListener('input', apply);
function reveal() {
  const el = document.getElementById(decodeURIComponent(location.hash.slice(1)));
  if (el && el.matches('details')) {
    active = 'all'; query.value = ''; apply(); el.open = true;
    el.scrollIntoView({ block: 'start', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' });
  }
}
addEventListener('hashchange', reveal);
document.querySelectorAll('.deps a').forEach(a => a.addEventListener('click', () => { if (location.hash === a.hash) reveal(); }));
apply();
if (location.hash) reveal();
const graph = JSON.parse(document.getElementById('graph-data').textContent), byId = new Map(graph.map(x => [x.id, x]));
const matrix = document.querySelector('.matrix-scroll .matrix'), panel = document.getElementById('trace-panel');
let focus = null;
function text(tag, value, cls) { const el = document.createElement(tag); el.textContent = value; if (cls) el.className = cls; return el; }
function trace(id) {
  focus = byId.get(id) || null;
  const up = new Set(focus ? focus.up : []), down = new Set(focus ? focus.down : []);
  matrix.querySelectorAll('[data-row],[data-col]').forEach(el => {
    const key = el.dataset.row || el.dataset.col;
    el.classList.toggle('dim', !!focus && key !== id && !up.has(key) && !down.has(key));
    el.classList.toggle('active', !!focus && key === id);
    el.classList.toggle('upstream', up.has(key));
    el.classList.toggle('downstream', down.has(key));
  });
  matrix.querySelectorAll('[data-dependent]').forEach(el => {
    const a = el.dataset.dependent, b = el.dataset.prerequisite;
    const related = !!focus && ((a === id || up.has(a)) && up.has(b) || (down.has(a) && (b === id || down.has(b))));
    el.classList.toggle('selected-edge', related);
    el.classList.toggle('dim', !!focus && !related);
  });
  panel.replaceChildren(text('div', focus ? 'TRACE / ' + focus.code : 'TRACE / SELECT ANY MILESTONE', 'mono'));
  if (!focus) { panel.append(text('p', 'Select a milestone to isolate its upstream prerequisites and downstream dependents.')); return; }
  panel.append(text('h2', focus.name), text('p', focus.up.length + ' upstream · ' + focus.down.length + ' downstream · dependency depth ' + focus.depth + ' · ' + focus.out + ' direct dependents.'));
  const lists = text('div', '', 'trace-lists');
  for (const [title, values] of [['Upstream prerequisites', focus.up], ['Downstream dependents', focus.down]]) {
    const section = text('div', ''); section.append(text('h3', title));
    if (!values.length) section.append(text('p', 'None in this register.'));
    values.forEach(key => { const item = byId.get(key), a = text('a', item.code + ' ' + item.name); a.href = '#' + key; a.addEventListener('click', () => trace(key)); section.append(a); });
    lists.append(section);
  }
  panel.append(lists);
  const link = text('a', 'Open scope, acceptance gate and evidence'); link.href = '#' + focus.id; panel.append(link);
}
matrix.querySelectorAll('[data-select]').forEach(a => a.addEventListener('click', e => { e.preventDefault(); trace(a.dataset.select); }));
document.getElementById('clear-focus').addEventListener('click', () => trace(null));
document.getElementById('matrix-scale').addEventListener('click', e => {
  const expanded = document.querySelector('.matrix-scroll').classList.toggle('expanded');
  e.currentTarget.setAttribute('aria-pressed', String(expanded));
  e.currentTarget.textContent = expanded ? 'Fit plate' : 'Expand plate';
});
addEventListener('hashchange', () => { const id = location.hash.slice(1); if (byId.has(id)) trace(id); });
if (byId.has(location.hash.slice(1))) trace(location.hash.slice(1));
