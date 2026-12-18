// Preview 1 host for trusted jobs. Node WASI is not a security sandbox.
import { WASI } from 'node:wasi';
import { readFile } from 'node:fs/promises';

const wasi = new WASI({
  version: 'preview1',
  args: ['nex', ...process.argv.slice(2)],
  env: {PWD: '/', NEX_NO_UPDATE: '1'},
  preopens: {'/': process.cwd()},
  returnOnExit: true,
});
const bytes = await readFile(new URL('./nex.wasm', import.meta.url));
const {instance} = await WebAssembly.instantiate(bytes, wasi.getImportObject());
process.exitCode = wasi.start(instance);
