// Typesetting with the NEX monoline stroke font.
//
// The glyph programs live in art/sketch/font.nex, where the graphite plates
// rasterise them in NEX. This module reads that same file, so the plates and
// the web atlas share one source of truth: no font file, no system font, and the
// output is identical on every machine.
//
// A glyph program is a sequence of
//   M x,y                      move
//   L x,y                      line
//   A cx,cy,rx,ry,a0,a1        elliptical arc about (cx,cy), degrees
// in a unit square (cap top y=0, baseline y=1, y down).
import fs from 'node:fs';

const FONT = new URL('../art/sketch/font.nex', import.meta.url);

function loadPrograms() {
  const programs = new Map();
  const source = fs.readFileSync(FONT, 'utf8');
  for (const m of source.matchAll(/if c==(\d+) \{return "([^"]*)";\}/g)) programs.set(Number(m[1]), m[2]);
  // Digits and capitals are the minimum the atlas needs to be typeset.
  for (const code of [...'0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'].map(c => c.charCodeAt(0)))
    if (!programs.has(code)) throw new Error('stroke font incomplete in ' + FONT.pathname + ': missing ' + String.fromCharCode(code));
  return programs;
}

const programs = loadPrograms();
const num = n => Number(n.toFixed(2)).toString();

// Parse one program into subpaths: [{ kind: 'M'|'L'|'A', ... }].
function parse(src) {
  const ops = [];
  for (const part of src.trim().split(/\s+(?=[MLA])/)) {
    const kind = part[0];
    const v = part.slice(1).split(',').map(Number);
    ops.push({ kind, v });
  }
  return ops;
}

const arcPoint = (v, deg) => [v[0] + v[2] * Math.cos(deg * Math.PI / 180), v[1] + v[3] * Math.sin(deg * Math.PI / 180)];

// Horizontal extent of the ink, by sampling arcs.
function extent(ops) {
  let lo = Infinity, hi = -Infinity;
  const see = x => { lo = Math.min(lo, x); hi = Math.max(hi, x); };
  for (const { kind, v } of ops) {
    if (kind === 'A') {
      const steps = Math.max(2, Math.ceil(Math.abs(v[5] - v[4]) / 7.5));
      for (let k = 0; k <= steps; k++) see(arcPoint(v, v[4] + (v[5] - v[4]) * k / steps)[0]);
    } else see(v[0]);
  }
  return [lo, hi];
}

const cache = new Map();
function glyph(code) {
  if (cache.has(code)) return cache.get(code);
  const src = programs.get(code);
  let g = null;
  if (src !== undefined) {
    const ops = parse(src);
    const [lo, hi] = extent(ops);
    g = { ops, lo, hi };
  }
  cache.set(code, g);
  return g;
}

export const hasGlyph = code => code === 32 || glyph(code) !== null;

// Width of `text` at cap height `cap`, with tracking `track` (fraction of cap).
export function width(text, cap, track = 0.3) {
  let x = 0;
  for (const ch of text) {
    const code = ch.codePointAt(0);
    if (code === 32) { x += 0.34 * cap + track * cap; continue; }
    const g = glyph(code);
    if (!g) throw new Error('no glyph for ' + JSON.stringify(ch));
    x += (g.hi - g.lo + track) * cap;
  }
  return Math.max(0, x - track * cap);
}

// SVG path data for `text` with its baseline at y and its left edge at x.
// Arcs are emitted as native SVG arcs (quarter steps), so curves stay exact
// at any size.
export function path(text, x, y, cap, track = 0.3) {
  const d = [];
  let pen = x;
  for (const ch of text) {
    const code = ch.codePointAt(0);
    if (code === 32) { pen += 0.34 * cap + track * cap; continue; }
    const g = glyph(code);
    if (!g) throw new Error('no glyph for ' + JSON.stringify(ch));
    const ox = pen - g.lo * cap, oy = y - cap;
    const P = (px, py) => num(ox + px * cap) + ' ' + num(oy + py * cap);
    let at = [0, 0];
    for (const { kind, v } of g.ops) {
      if (kind === 'M') { d.push('M' + P(v[0], v[1])); at = v; }
      else if (kind === 'L') {
        // A zero-length line is a dot (period, colon, bullet): give it body.
        if (Math.abs(v[0] - at[0]) + Math.abs(v[1] - at[1]) < 0.03) d.push('M' + P(v[0] - 0.035, v[1]) + 'L' + P(v[0] + 0.035, v[1]));
        else d.push('L' + P(v[0], v[1]));
        at = v;
      }
      else {
        const [a0, a1] = [v[4], v[5]];
        const pieces = Math.max(1, Math.ceil(Math.abs(a1 - a0) / 90));
        const [sx, sy] = arcPoint(v, a0);
        d.push('M' + P(sx, sy));
        for (let k = 1; k <= pieces; k++) {
          const [ex, ey] = arcPoint(v, a0 + (a1 - a0) * k / pieces);
          d.push('A' + num(v[2] * cap) + ' ' + num(v[3] * cap) + ' 0 0 ' + (a1 > a0 ? 1 : 0) + ' ' + P(ex, ey));
        }
      }
    }
    pen += (g.hi - g.lo + track) * cap;
  }
  return d.join('');
}
