// Deterministic generator of the development atlas: assets/roadmap.svg and
// docs/index.html, both derived from roadmap.json.
//
// Node is a documentation tool, not a NEX runtime dependency. Every letter in
// the plate is a path drawn with the NEX stroke font (scripts/stroke.mjs reads
// art/sketch/font.nex), so the output uses no fonts and no external assets.
//
// Visual rules, in the language of the graphite plates:
//   - Graphite on paper. State is carried by shape first, tone second; one
//     red-chalk accent marks the longest chain and blocked gates.
//   - Tone encodes depth: the deeper a gate sits in the dependency graph,
//     the darker its mark. Nothing is typed by hand: every number is
//     computed from the register.
import fs from 'node:fs';
import * as font from './stroke.mjs';

const STATUS = {
  verified: ['Verified', 'Verificado', '#2b2a28'],
  validation: ['Validation', 'Validación', '#6a5a33'],
  development: ['Development', 'Desarrollo', '#3f566b'],
  planned: ['Planned', 'Planeado', '#8b8679'],
  blocked: ['Blocked', 'Bloqueado', '#8c3a2b'],
};
const PAPER = '#e9e4d5';
const INK = '#2b2a28';
const CHALK = '#8c3a2b';

// Graphite ramp: u in [0,1] -> hex colour, light pencil to firm pencil.
function heat(u) {
  u = Math.max(0, Math.min(1, u));
  const a = [0xa8, 0xa2, 0x94], b = [0x2b, 0x2a, 0x28];
  return '#' + a.map((v, k) => Math.round(v + (b[k] - v) * u).toString(16).padStart(2, '0')).join('');
}

const esc = s => String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
const geom = n => Number(n.toFixed(2));
// The stroke font has no ampersand or typographic punctuation: spell them.
const plain = s => String(s).replaceAll('&', 'AND').replaceAll('–', '-').replaceAll('·', '*').toUpperCase();

function generate(d) {
  const all = d.groups.flatMap(g => g.items);
  const ids = new Map(all.map(x => [x.id, x]));
  if (d.schema !== 1 || ids.size !== all.length || !/^[0-9a-f]{40}$/.test(d.sourceCommit)) throw Error('invalid manifest');
  for (const x of all) {
    if (!STATUS[x.status] || !x.criterion || !x.evidence || !x.requires.every(y => ids.has(y))) throw Error('invalid milestone ' + x.id);
    if (x.status === 'verified' && x.requires.some(y => ids.get(y).status !== 'verified')) throw Error('verified milestone has unfinished prerequisite ' + x.id);
  }
  const seen = new Set(), onStack = new Set();
  const visit = id => {
    if (onStack.has(id)) throw Error('cycle ' + id);
    if (seen.has(id)) return;
    onStack.add(id);
    ids.get(id).requires.forEach(visit);
    onStack.delete(id);
    seen.add(id);
  };
  all.forEach(x => visit(x.id));

  const url = x => `https://github.com/juanlop159/NEX/${/^(pull|releases)\//.test(x.evidence) ? x.evidence : 'blob/' + d.sourceCommit + '/' + x.evidence}`;
  const colors = Object.keys(STATUS);
  const count = k => all.filter(x => x.status === k).length;

  // ---- graph measurements -------------------------------------------------
  const codes = new Map(), position = new Map(), groupStarts = [];
  let index = 0;
  for (const g of d.groups) {
    groupStarts.push({ g, start: index });
    g.items.forEach((x, j) => { codes.set(x.id, g.id + '.' + String(j + 1).padStart(2, '0')); position.set(x.id, index++); });
  }
  const edgeCount = all.reduce((n, x) => n + x.requires.length, 0);
  const ancestors = id => {
    const set = new Set();
    (function walk(i) { for (const r of ids.get(i).requires) if (!set.has(r)) { set.add(r); walk(r); } })(id);
    return set;
  };
  const depth = new Map();
  const level = id => {
    if (!depth.has(id)) depth.set(id, ids.get(id).requires.reduce((n, r) => Math.max(n, level(r) + 1), 0));
    return depth.get(id);
  };
  all.forEach(x => level(x.id));
  const longest = Math.max(...depth.values());
  const fanout = id => all.filter(x => x.requires.includes(id)).length;
  const maxFan = Math.max(...all.map(x => fanout(x.id)));
  // One longest chain, deepest gate first found, walked back through
  // prerequisites that are exactly one level shallower.
  const chain = [];
  for (let cur = all.find(x => depth.get(x.id) === longest); cur;) {
    chain.unshift(cur);
    cur = cur.requires.map(r => ids.get(r)).find(r => depth.get(r.id) === depth.get(cur.id) - 1);
  }

  // ---- plate geometry -----------------------------------------------------
  const W = 1280, X = 492, Y = 300, C = 17.3;
  const border = X + all.length * C, bottom = Y + all.length * C;
  const H = Math.ceil(bottom + 168);
  const cx = i => X + (i + 0.5) * C, cy = i => Y + (i + 0.5) * C;

  // Text as stroke-font paths. `cap` is the cap height in px.
  const text = (s, x, y, cap, o = {}) => {
    const t = plain(s), track = o.track ?? 0.3;
    const w = font.width(t, cap, track);
    const x0 = o.anchor === 'end' ? x - w : o.anchor === 'middle' ? x - w / 2 : x;
    return `<path class="p-tx ${o.cls || ''}" stroke-width="${geom(Math.max(0.6, cap * 0.12))}" d="${font.path(t, x0, y, cap, track)}"/>`;
  };
  const glyph = (k, x, y, r = 5) => {
    const c = STATUS[k][2], p = geom;
    if (k === 'verified') return `<circle cx="${p(x)}" cy="${p(y)}" r="${r}" fill="${c}"/><circle cx="${p(x)}" cy="${p(y)}" r="${p(r + 2.2)}" fill="none" stroke="${c}" stroke-opacity=".8" stroke-width=".7"/>`;
    if (k === 'planned') return `<circle cx="${p(x)}" cy="${p(y)}" r="${r}" fill="${PAPER}" stroke="${c}" stroke-width="1.15"/>`;
    if (k === 'blocked') return `<path d="M${p(x - r)} ${p(y - r)}L${p(x + r)} ${p(y + r)}M${p(x + r)} ${p(y - r)}L${p(x - r)} ${p(y + r)}" stroke="${c}" stroke-width="1.8" stroke-linecap="round"/>`;
    return `<path d="M${p(x)} ${p(y - r - 1)}L${p(x + r + 1)} ${p(y)}L${p(x)} ${p(y + r + 1)}L${p(x - r - 1)} ${p(y)}Z" fill="${c}"/>`;
  };
  // NEX wordmark as polygons; the period carries the one red-chalk accent.
  const wordmark = (k = 1) => `<g transform="scale(${k})"><path d="M0 23V0H4L21 17V0H25V23H21L4 6V23ZM33 0H55V4H37V10H51V14H37V19H55V23H33ZM63 0H68L76 9L84 0H89L79 11.5L89 23H84L76 14L68 23H63L73 11.5Z" fill="${INK}"/><rect x="95" y="17" width="6" height="6" fill="${CHALK}"/></g>`;

  const style = `
.p-tx{fill:none;stroke:#5f5b52;stroke-linecap:round;stroke-linejoin:round}
.p-cream{stroke:${INK}}.p-mute{stroke:#7d786d}.p-hot{stroke:${CHALK}}
.p-guide{stroke:${INK};stroke-opacity:.1;stroke-width:.5}
.p-rule{stroke:${INK};stroke-opacity:.45;stroke-width:.9}
.p-row-hit{fill:transparent}
.matrix-link{cursor:pointer}
.matrix-link:hover .p-row-hit,.matrix-link:focus .p-row-hit{fill:rgba(43,42,40,.08)}
.matrix-link:hover .p-name,.matrix-link:focus .p-name{stroke:#000}`;

  // ---- plate --------------------------------------------------------------
  const rows = all.map((x, i) => {
    const y = cy(i);
    const deps = x.requires.map(id => {
      const j = position.get(id);
      const hot = heat(0.25 + 0.75 * depth.get(x.id) / longest);
      return `<g class="dep-mark" data-dependent="${x.id}" data-prerequisite="${id}"><title>${esc(codes.get(x.id) + ' ' + x.en + ' requires ' + codes.get(id) + ' ' + ids.get(id).en)}</title><rect x="${geom(cx(j) - 3.1)}" y="${geom(y - 3.1)}" width="6.2" height="6.2" transform="rotate(45 ${geom(cx(j))} ${geom(y)})" class="edge" fill="${hot}"/></g>`;
    }).join('');
    const diag = `<g data-diagonal="${x.id}"><title>${esc(x.en + ' / ' + STATUS[x.status][0])}</title>${glyph(x.status, cx(i), y)}</g>`;
    return `<g class="matrix-row" data-row="${x.id}"><path d="M50 ${geom(Y + i * C)}H${geom(border)}" class="p-guide"/><a href="#${x.id}" class="matrix-link" data-select="${x.id}" aria-label="${esc(codes.get(x.id) + ' ' + x.en + ', ' + STATUS[x.status][0])}"><rect x="48" y="${geom(Y + i * C)}" width="${geom(border - 48)}" height="${C}" class="p-row-hit row-hit"/>${text(codes.get(x.id), 62, y + 3.6, 7, { cls: 'p-mute' })}${glyph(x.status, 112, y, 3.4)}${text(x.en, 126, y + 4.4, 8.8, { cls: 'p-name p-cream', track: 0.2 })}${text(String(x.requires.length).padStart(2, '0'), 460, y + 3.6, 7, { cls: 'p-mute', anchor: 'end' })}</a>${diag}${deps}</g>`;
  }).join('');

  const columns = all.map((x, i) => `<g class="matrix-col" data-col="${x.id}"><path d="M${geom(X + i * C)} ${Y}V${geom(bottom)}" class="p-guide"/><a href="#${x.id}" class="matrix-link" data-select="${x.id}" aria-label="${esc(x.en)}"><g transform="rotate(-65 ${geom(cx(i))} ${Y - 12})">${text(codes.get(x.id), cx(i), Y - 12, 6.6, { cls: 'p-mute' })}</g></a></g>`).join('');

  const rules = groupStarts.map(({ g, start }, i) => {
    const end = start + g.items.length, y = Y + start * C, x = X + start * C;
    return `<g><rect x="30" y="${geom(y + 1)}" width="12" height="${geom(g.items.length * C - 2)}" fill="${INK}" fill-opacity="${i % 2 ? 0.28 : 0.5}"/><g transform="translate(40 ${geom(y + g.items.length * C / 2)}) rotate(-90)"><g style="stroke:${PAPER}">${text(g.id, 0, 3.2, 6.6, { anchor: 'middle' }).replace('class="p-tx "', 'class="p-tx" style="stroke:' + PAPER + '"')}</g></g><path d="M48 ${geom(y)}H${geom(border)}M${geom(x)} ${Y - 31}V${geom(bottom)}" class="p-rule"/><path d="M${geom(x + 1)} ${Y - 48}H${geom(X + end * C - 1)}" stroke="${INK}" stroke-opacity=".6" stroke-width="1.2"/>${text(g.id, (x + X + end * C) / 2, Y - 54, 7, { cls: 'p-hot', anchor: 'middle' })}</g>`;
  }).join('');

  // Glow under the matrix: verified gates and the critical chain, blurred.
  const route = chain.map((n, t) => t === 0 ? `M${geom(cx(position.get(n.id)))} ${geom(cy(position.get(n.id)))}` : `V${geom(cy(position.get(n.id)))}H${geom(cx(position.get(n.id)))}`).join('');
  const glowLayer = () => '';
  const chainPath = `<path d="${route}" fill="none" stroke="${CHALK}" stroke-width="1.5" stroke-linejoin="round" aria-hidden="true"/>`;

  // The chain, listed where the matrix is empty (above the diagonal).
  const lx = X + 26 * C, ly = Y + 2.4 * C;
  const chainList = `<g aria-hidden="true">${text('CRITICAL PATH * ' + longest + ' LINKS', lx, ly, 7.6, { cls: 'p-hot' })}${chain.map((n, t) => text(codes.get(n.id), lx, ly + 20 + t * 14.5, 6.4, { cls: 'p-mute' }) + text(n.en, lx + 38, ly + 20 + t * 14.5, 7.4, { cls: 'p-cream', track: 0.2 })).join('')}</g>`;

  // Marginal histogram: how many gates depend directly on each gate.
  const barTop = bottom + 12, barMax = 34;
  const bars = all.map((x, i) => { const n = fanout(x.id), h = n ? Math.max(3, barMax * n / maxFan) : 1.2; return `<rect x="${geom(cx(i) - 2.6)}" y="${barTop}" width="5.2" height="${geom(h)}" fill="${heat(n / maxFan)}" fill-opacity="${n ? 0.95 : 0.35}"><title>${esc(codes.get(x.id) + ' ' + x.en + ': ' + n + ' direct dependents')}</title></rect>`; }).join('');
  const barLabels = text('DIRECT DEPENDENTS PER GATE', X - 8, barTop + 9, 6.6, { cls: 'p-mute', anchor: 'end' }) + text('MAX ' + maxFan, X - 8, barTop + 22, 6.6, { cls: 'p-hot', anchor: 'end' });

  const stats = Object.keys(STATUS).map((k, i) => {
    const x = 52 + i * 137;
    return `<g>${glyph(k, x + 6, 178, 4)}${text(String(count(k)).padStart(2, '0'), x + 22, 192, 24, { cls: 'p-cream', track: 0.22 })}${text(STATUS[k][0], x, 211, 6.8, { cls: 'p-mute' })}</g>`;
  }).join('');

  const header = `<g transform="translate(52 38)">${wordmark(1.3)}</g>${text('ENGINEERING REGISTER / R-02', 200, 61, 7.2, { cls: 'p-mute' })}${text(d.asOf + '  /  ' + d.sourceCommit.slice(0, 10), 1220, 61, 7.2, { cls: 'p-mute', anchor: 'end' })}`
    + text('DEVELOPMENT ATLAS', 50, 128, 36, { cls: 'p-cream', track: 0.2 })
    + `<rect x="52" y="140" width="64" height="2" fill="${CHALK}"/>`
    + text(all.length + ' GATES  /  ' + edgeCount + ' DIRECT LINKS', 1220, 99, 7.2, { cls: 'p-mute', anchor: 'end' })
    + text('LONGEST DEPENDENCY CHAIN: ' + longest + ' LINKS', 1220, 117, 7.2, { cls: 'p-mute', anchor: 'end' })
    + `<path d="M49 154H1221" class="p-rule"/>` + stats
    + text('READ ACROSS: REQUIRED BY ROW', 1220, 180, 7, { cls: 'p-mute', anchor: 'end' })
    + text('READ DOWN: DEPENDENTS OF COLUMN', 1220, 196, 7, { cls: 'p-mute', anchor: 'end' })
    + text('DIAGONAL: STATE / DIAMOND: DIRECT PREREQUISITE / TONE: DEPTH', 1220, 212, 7, { cls: 'p-mute', anchor: 'end' })
    + text('REF. / GATE', 62, Y - 12, 7, { cls: 'p-mute' }) + text('IN', 460, Y - 12, 7, { cls: 'p-mute', anchor: 'end' });

  const ruleY = geom(bottom + 70);
  const footer = `<path d="M48 ${geom(bottom)}H${geom(border)}M${geom(border)} ${Y}V${geom(bottom)}" class="p-rule"/>${barLabels}${bars}<path d="M48 ${ruleY}H1221" class="p-rule"/>`
    + text('SOURCE-CONTROLLED GATES * NOT A COMPLETION ESTIMATE * IN = DIRECT PREREQUISITES', 52, bottom + 92, 6.8, { cls: 'p-mute' })
    + text('PUBLISHED ' + d.release + '  /  CANDIDATE ' + d.next, 52, bottom + 112, 6.8, { cls: 'p-mute' })
    + text('NEX / SYSTEMS CARTOGRAPHY', 1220, bottom + 112, 6.8, { cls: 'p-hot', anchor: 'end' });

  const plate = (id, titleId) => `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-labelledby="${titleId}-title ${titleId}-desc" class="matrix"><title id="${titleId}-title">NEX dependency structure matrix</title><desc id="${titleId}-desc">${all.length} gates and ${edgeCount} direct prerequisites. Each diagonal symbol indicates state; off-diagonal diamonds indicate direct dependencies, darker for deeper gates. The longest chain, ${longest} links, is highlighted.</desc><style>${style}</style><rect width="${W}" height="${H}" fill="${PAPER}"/><rect x="24" y="24" width="${W - 48}" height="${H - 48}" fill="none" stroke="${INK}" stroke-opacity=".55"/><rect x="30" y="30" width="${W - 60}" height="${H - 60}" fill="none" stroke="${INK}" stroke-opacity=".25" stroke-width=".6"/>${header}${glowLayer()}${columns}${rows}${chainPath}${chainList}${rules}${footer}</svg>\n`;
  const svg = plate('s', 'static');

  // ---- web page -----------------------------------------------------------
  const graphData = all.map(x => ({ id: x.id, code: codes.get(x.id), name: x.en, status: x.status, requires: x.requires, up: [...ancestors(x.id)], down: all.filter(y => ancestors(y.id).has(x.id)).map(y => y.id), depth: depth.get(x.id), out: fanout(x.id) }));

  // Display type: stroke-font paths with a real text alternative for readers.
  const display = (s, cap, o = {}) => {
    const t = plain(s), track = o.track ?? 0.2, pad = cap * 0.2;
    const w = font.width(t, cap, track);
    return `<span class="sr">${esc(s)}</span><svg class="display ${o.cls || ''}" viewBox="0 0 ${geom(w + pad * 2)} ${geom(cap * 1.3)}" aria-hidden="true"><path d="${font.path(t, pad, cap * 1.08, cap, track)}" fill="none" stroke="currentColor" stroke-width="${geom(cap * 0.12)}" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
  };
  const webMatrix = `<section class="cartography" aria-labelledby="matrix-heading"><div class="plate-header"><div><div class="mono">PLATE R-02 / DEPENDENCY STRUCTURE MATRIX</div><h2 id="matrix-heading">${display('A map of the work.', 26)}</h2><p>Read a row to discover its direct prerequisites; read a column to see which milestones depend on it. Select a milestone to trace its complete dependency chain.</p></div><div class="plate-tools"><button id="clear-focus" type="button">Clear trace</button><button id="matrix-scale" type="button" aria-pressed="false">Expand plate</button></div></div><div class="matrix-scroll">${plate('w', 'web')}</div><aside id="trace-panel" class="trace-panel" aria-live="polite"><div class="mono">TRACE / SELECT ANY MILESTONE</div><p>The register contains ${edgeCount} direct dependency relationships. A trace highlights upstream prerequisites and downstream dependents, including indirect links.</p></aside></section>`;

  const css = `
:root{color-scheme:light;--paper:${PAPER};--ink:${INK};--muted:#6f6a60;--line:rgba(43,42,40,.22);--ember:${CHALK};--mono:ui-monospace,"SF Mono","JetBrains Mono","Cascadia Mono",Menlo,Consolas,monospace}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.65 -apple-system,"Segoe UI",system-ui,sans-serif}
a{color:inherit;text-underline-offset:4px}button,input,select{font:inherit;color:inherit}
button,select,input{background:transparent;border:1px solid var(--line);border-radius:0;padding:.55rem .8rem}
button{cursor:pointer}button:hover{border-color:var(--ember)}
button[aria-pressed=true]{background:var(--ember);color:var(--paper);border-color:var(--ember)}
:focus-visible{outline:2px solid var(--ember);outline-offset:3px}
main,header,footer{max-width:1280px;margin:auto;padding:24px clamp(18px,5vw,70px)}
header{display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid var(--line);gap:18px}
.mono,small,.index,.state,.metric span{font:11px/1.5 var(--mono);letter-spacing:.1em;text-transform:uppercase}
.wordmark svg{width:104px;height:26px;display:block}
header nav{display:flex;gap:18px;flex-wrap:wrap;font:11px var(--mono);letter-spacing:.1em;text-transform:uppercase}
header nav a{text-decoration:none;color:var(--muted)}header nav a:hover{color:var(--ember)}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
.display{display:block;width:100%;height:auto;color:var(--ink)}
h1,h2{margin:0;font-weight:400}h1 .display{max-width:760px;margin:26px 0 8px}h2 .display{max-width:520px;margin:6px 0}
h3{font:600 15px/1.35 -apple-system,"Segoe UI",system-ui,sans-serif;margin:0}p{margin:8px 0 16px}
.hero{padding:35px 0 24px}.hero p{max-width:780px;color:var(--muted)}.hero .mono{color:var(--muted)}.hero .mono b{color:var(--ember);font-weight:400}
.metrics{display:grid;grid-template-columns:repeat(5,1fr);border-block:1px solid var(--line)}
.metric{padding:18px 12px;border-right:1px solid var(--line)}.metric:last-child{border:0}
.metric .display{width:auto;height:clamp(40px,5.4vw,66px);max-width:100%;color:inherit;margin:0}
.metric span{display:block;margin-top:6px;color:var(--muted)}
.controls{display:flex;gap:8px;flex-wrap:wrap;margin:28px 0 12px;border-top:1px solid var(--line);padding-top:16px}.controls input{min-width:170px;flex:1}
.group{display:grid;grid-template-columns:minmax(150px,25%) 1fr;gap:30px;border-top:1px solid var(--line);padding:28px 0}
.grouphead{position:sticky;top:10px;align-self:start;border-left:2px solid var(--ember);padding-left:14px}.grouphead .mono{color:var(--muted)}.strip{display:none}
.entries{border-top:1px solid var(--line)}
details{border-bottom:1px solid var(--line);padding:0;scroll-margin-top:16px}details[open]{background:linear-gradient(90deg,rgba(43,42,40,.06),transparent 60%)}
summary{display:grid;grid-template-columns:10px 1fr auto;gap:14px;align-items:center;cursor:pointer;padding:15px 6px;list-style:none}
summary::-webkit-details-marker{display:none}summary:after{content:"+";font:20px var(--mono);grid-column:4;color:var(--muted)}details[open] summary:after{content:"−";color:var(--ember)}
.dot{width:8px;height:8px;background:var(--tone);transform:rotate(45deg);border:1px solid var(--tone)}.planned .dot{background:transparent}
.state{color:var(--tone);letter-spacing:.12em}.index{color:var(--muted);margin-right:.5em}small{color:var(--muted)}
.body{padding:0 12px 18px 30px}.body p{max-width:740px;color:var(--muted)}
.deps{display:flex;flex-wrap:wrap;gap:6px}.deps a{border:1px solid var(--line);font-size:12px;padding:3px 7px;text-decoration:none}.deps a:hover{border-color:var(--ember);color:var(--ember)}
.evidence{display:inline-block;margin:12px 0 0;color:var(--ember)}
.note{border-left:2px solid var(--ember);padding-left:14px;color:var(--muted)}
[hidden]{display:none!important}
footer{border-top:1px solid var(--line);color:var(--muted)}footer a{color:var(--ember)}
.reveal{animation:enter .35s ease both}@keyframes enter{from{opacity:.4;transform:translateY(5px)}to{opacity:1;transform:none}}
.cartography{margin:38px 0 40px}.plate-header{display:flex;align-items:end;justify-content:space-between;gap:20px;margin-bottom:16px}.plate-header p{max-width:700px;color:var(--muted)}.plate-tools{display:flex;gap:8px;flex-wrap:wrap}
.matrix-scroll{overflow:auto;border:1px solid var(--line);background:var(--paper)}.matrix-scroll .matrix{display:block;width:100%;min-width:930px;height:auto}.matrix-scroll.expanded .matrix{width:1600px;max-width:none}
.trace-panel{padding:20px 0;border-bottom:1px solid var(--line)}.trace-panel .mono{color:var(--ember)}.trace-panel h2{font:600 22px/1.2 -apple-system,"Segoe UI",system-ui,sans-serif}
.trace-panel .trace-lists{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.trace-panel a{display:inline-block;padding:4px 8px;margin:3px 3px 0 0;border-bottom:1px solid var(--line);font-size:13px;text-decoration:none}.trace-panel a:hover{border-color:var(--ember);color:var(--ember)}
.matrix-row,.matrix-col,.dep-mark{transition:opacity .22s ease}.matrix .dim{opacity:.18}
.matrix .active .p-row-hit{fill:rgba(140,58,43,.2)}.matrix .upstream .p-row-hit{fill:rgba(43,42,40,.1)}.matrix .downstream .p-row-hit{fill:rgba(63,86,107,.14)}
.matrix .selected-edge .edge{fill:${CHALK};stroke:${CHALK};stroke-width:1}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}.reveal{animation:none}.matrix-row,.matrix-col,.dep-mark{transition:none}}
@media(max-width:650px){.group{grid-template-columns:1fr;gap:12px}.grouphead{position:static}.metrics{grid-template-columns:repeat(3,1fr)}.metric:nth-child(3){border-right:0}.metric:nth-child(-n+3){border-bottom:1px solid var(--line)}summary{gap:8px}.state{font-size:9px}header{align-items:flex-start}.plate-header{display:block}.trace-panel .trace-lists{grid-template-columns:1fr}.matrix-scroll .matrix{min-width:1000px}}`;

  const js = `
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
if (location.hash) reveal();`;

  const traceJS = `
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
`;

  const sections = d.groups.map(g => `<section class="group" id="area-${g.id}"><div class="grouphead"><div class="mono">SYSTEM ${g.id} / ${g.items.filter(x => x.status === 'verified').length} OF ${g.items.length} VERIFIED</div><h2>${display(g.en, 20)}</h2><p>${esc(g.es)}</p><div class="strip" aria-hidden="true">${g.items.map(x => `<span class="${x.status}" style="--tone:${STATUS[x.status][2]}"></span>`).join('')}</div></div><div class="entries">${g.items.map((x, j) => `<details id="${x.id}" data-status="${x.status}" class="${x.status}" style="--tone:${STATUS[x.status][2]}"><summary><span class="dot" aria-hidden="true"></span><h3><span class="index">${g.id}.${String(j + 1).padStart(2, '0')}</span> ${esc(x.en)}<br><small>${esc(x.es)}</small></h3><span class="state">${STATUS[x.status][0]}</span></summary><div class="body"><div class="mono">Scope / acceptance gate</div><p>${esc(x.criterion)}</p><div class="mono">Prerequisites</div><div class="deps">${x.requires.length ? x.requires.map(id => `<a href="#${id}">${esc(ids.get(id).en)}</a>`).join('') : '<small>None in this register</small>'}</div><a class="evidence" href="${url(x)}">${x.status === 'verified' ? 'Inspect evidence' : 'Inspect plan or candidate'} ↗</a></div></details>`).join('')}</div></section>`).join('');

  const html = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NEX — Development atlas</title><meta name="description" content="Evidence-linked engineering roadmap for NEX."><style>${css}</style></head><body><header><div class="wordmark" aria-label="NEX"><svg viewBox="0 0 102 24" aria-hidden="true">${wordmark(1)}</svg></div><nav aria-label="Project"><a href="https://github.com/juanlop159/NEX">Repository</a><a href="https://github.com/juanlop159/NEX/blob/main/ROADMAP.md">Technical roadmap</a><a href="https://github.com/juanlop159/NEX/releases">Releases</a></nav></header><main><section class="hero"><div class="mono">ENGINEERING REGISTER / R-02 / ${d.asOf}</div><h1>${display('Development atlas.', 40)}</h1><p>Eight systems, one language. Track the actual capability gates from the current hosted implementation toward an independent native compiler and integrated scientific and creative computation.</p><p class="mono"><b>${all.length}</b> gates &nbsp;/&nbsp; <b>${edgeCount}</b> direct links &nbsp;/&nbsp; longest chain <b>${longest}</b> &nbsp;/&nbsp; Published: ${esc(d.release)} &nbsp;/&nbsp; Candidate: ${esc(d.next)} &nbsp;/&nbsp; <a href="https://github.com/juanlop159/NEX/commit/${d.sourceCommit}">Baseline ${d.sourceCommit.slice(0, 12)}</a></p></section><div class="metrics">${colors.map(k => `<div class="metric" style="color:${STATUS[k][2]}">${display(String(count(k)).padStart(2, '0'), 38, { track: 0.22 })}<span>${STATUS[k][0]} / ${STATUS[k][1]}</span></div>`).join('')}</div><p class="note">${all.length} tracked gates, not a completion estimate. Verified means the stated bounded scope was checked and integrated, not production stability. Status is a versioned snapshot, not live CI. Independent human review remains separate.</p>${webMatrix}<div class="controls" aria-label="Filter milestones">${['all', ...colors].map(k => `<button type="button" data-filter="${k}" aria-pressed="${k === 'all'}">${k === 'all' ? 'All' : STATUS[k][0]}</button>`).join('')}<input type="search" id="query" aria-label="Search milestones" placeholder="Search milestones / Buscar"></div><div class="mono" id="result" aria-live="polite"></div><noscript><p>All milestones remain readable without JavaScript; search and filters require it.</p></noscript><div class="reveal">${sections}</div></main><footer><div class="mono">NEX / OPEN LANGUAGE RESEARCH</div><p>Source-controlled milestone evidence. No telemetry, external fonts or dependencies; display type is drawn from the NEX stroke font. Counts are derived from the register, never assigned as progress percentages.</p><a href="https://github.com/juanlop159/NEX/blob/main/roadmap.json">Read the data manifest</a></footer><script id="graph-data" type="application/json">${JSON.stringify(graphData).replaceAll('<', '\\u003c')}</script><script>${js}\n${traceJS}</script></body></html>\n`;
  return { 'assets/roadmap.svg': svg, 'docs/index.html': html };
}

const data = JSON.parse(fs.readFileSync('roadmap.json', 'utf8'));
for (const [path, content] of Object.entries(generate(data))) {
  if (process.argv.includes('--check')) { if (fs.readFileSync(path, 'utf8') !== content) throw Error('Stale generated file: ' + path); }
  else fs.writeFileSync(path, content);
}
