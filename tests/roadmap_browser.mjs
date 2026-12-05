import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {spawnSync} from 'node:child_process';
const chrome=process.env.CHROME||'google-chrome';
const dir=fs.mkdtempSync(path.join(os.tmpdir(),'nex-atlas-'));
const html=fs.readFileSync('docs/index.html','utf8');
const script=String.raw`
<script>
try{
 const check=(b,m)=>{if(!b)throw Error(m)};
 const select=id=>document.querySelector('.matrix [data-select="'+id+'"]').dispatchEvent(new MouseEvent('click',{bubbles:true,cancelable:true}));
 select('fixedpoint');
 check(document.getElementById('trace-panel').textContent.includes('Native compiler fixed point'),'trace title');
 check(document.querySelector('[data-row="fixedpoint"]').classList.contains('active'),'selected row');
 check(document.querySelector('[data-row="syntax"]').classList.contains('upstream'),'transitive prerequisite');
 check(document.querySelector('[data-row="stable"]').classList.contains('downstream'),'transitive dependent');
 document.getElementById('clear-focus').click();
 check(!document.querySelector('.matrix .dim'),'clear trace');
 document.getElementById('matrix-scale').click();
 check(document.querySelector('.matrix-scroll').classList.contains('expanded'),'expanded plate');
 document.getElementById('matrix-scale').click();
 document.querySelector('[data-filter="blocked"]').click();
 check([...document.querySelectorAll('details[data-status]')].filter(e=>!e.hidden).length===2,'filter');
 document.querySelector('[data-filter="all"]').click();
 const q=document.getElementById('query');q.value='NEX Lab';q.dispatchEvent(new Event('input'));
 check([...document.querySelectorAll('details[data-status]')].filter(e=>!e.hidden).some(e=>e.id==='lab'),'search');
 document.body.dataset.browserTest='pass';
}catch(e){document.body.dataset.browserTest='fail';document.body.dataset.browserError=e.message}
</script>
`;
try{
 const f=path.join(dir,'test.html');fs.writeFileSync(f,html.replace('</body>',script+'</body>'));
 const flags=['--headless','--no-sandbox','--disable-gpu','--disable-dev-shm-usage'];
 const r=spawnSync(chrome,[...flags,'--dump-dom',pathToFileURL(f).href],{encoding:'utf8',maxBuffer:4*1024*1024,timeout:60000});
 assert.equal(r.status,0,r.stderr||String(r.error));
 assert.ok(r.stdout.includes('data-browser-test="pass"'),r.stdout.match(/data-browser-error="[^"]*"/)?.[0]||'browser checks did not pass');
 fs.mkdirSync('dist/atlas',{recursive:true});
 for(const [file,out,window] of [['assets/roadmap.svg','plate.png','1280,1100'],['docs/index.html','desktop.png','1440,1100'],['docs/index.html','mobile.png','390,844']]){
  const screenshot=spawnSync(chrome,[...flags,'--window-size='+window,'--screenshot='+path.resolve('dist/atlas',out),pathToFileURL(path.resolve(file)).href],{encoding:'utf8',timeout:60000});
  assert.equal(screenshot.status,0,screenshot.stderr||String(screenshot.error));
  assert.ok(fs.statSync(path.join('dist/atlas',out)).size>1000);
 }
 console.log('PASS real Chromium trace, filters, search, clear and expansion; three render captures');
}finally{fs.rmSync(dir,{recursive:true,force:true})}
