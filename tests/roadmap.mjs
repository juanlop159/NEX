// Independent checks against the manifest and generated static artifacts.
import assert from 'node:assert/strict';
import fs from 'node:fs';
const d=JSON.parse(fs.readFileSync('roadmap.json','utf8'));
const nodes=d.groups.flatMap(g=>g.items);
const svg=fs.readFileSync('assets/roadmap.svg','utf8');
const page=fs.readFileSync('docs/index.html','utf8');
const byId=new Map(nodes.map(n=>[n.id,n]));
const expected=new Set(nodes.flatMap(n=>n.requires.map(r=>n.id+'|'+r)));
const marks=[...svg.matchAll(/data-dependent="([^"]+)" data-prerequisite="([^"]+)"/g)].map(m=>m[1]+'|'+m[2]);
assert.equal(marks.length,expected.size,'one plotted mark per dependency');
assert.deepEqual(new Set(marks),expected);
const diagonal=[...svg.matchAll(/data-diagonal="([^"]+)"/g)].map(m=>m[1]);
assert.deepEqual(diagonal,nodes.map(n=>n.id),'one diagonal marker per gate');
const rows=[...svg.matchAll(/data-row="([^"]+)"/g)].map(m=>m[1]);
const cols=[...svg.matchAll(/data-col="([^"]+)"/g)].map(m=>m[1]);
assert.deepEqual(rows,diagonal);assert.deepEqual(cols,diagonal);
const graph=JSON.parse(page.match(/<script id="graph-data" type="application\/json">([\s\S]*?)<\/script>/)[1]);
function reachable(id,reverse=false){
 const visited=new Set(),q=[id];
 while(q.length){
  const next=q.shift();
  const neighbors=reverse?nodes.filter(n=>n.requires.includes(next)).map(n=>n.id):byId.get(next).requires;
  for(const other of neighbors)if(!visited.has(other)){visited.add(other);q.push(other);}
 }
 return visited;
}
assert.equal(graph.length,nodes.length);
for(const n of graph){
 assert.deepEqual(new Set(n.up),reachable(n.id));
 assert.deepEqual(new Set(n.down),reachable(n.id,true));
 assert.deepEqual(n.requires,byId.get(n.id).requires);
 assert.equal(n.status,byId.get(n.id).status);
 assert.equal(n.out,nodes.filter(x=>x.requires.includes(n.id)).length);
 assert.ok(page.includes('id="'+n.id+'" data-status='),'missing evidence destination');
 if(!/^(pull|releases)\//.test(byId.get(n.id).evidence))assert.ok(fs.existsSync(byId.get(n.id).evidence),'missing evidence path');
}
assert.ok(!/<script\b/.test(svg),'static plate must not execute script');
assert.ok(!/<text\b|font-family/.test(svg),'static plate is typeset with paths: no text elements, no font dependency');
assert.ok(page.includes('prefers-reduced-motion'));
assert.ok(page.includes('aria-live="polite"'));
for(const m of page.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)){
 if(m[0].includes('application/json'))continue;
 // Compile syntax without running browser-dependent code.
 new Function(m[1]);
}
console.log('PASS '+nodes.length+' rows and columns, '+marks.length+' direct dependencies, all transitive traces, evidence paths and script syntax');
