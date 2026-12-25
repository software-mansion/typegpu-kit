// Six more mutants for each module with a large suite, against its own tests alone.
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { ts } from './graph.mjs';
import { sites } from './mutants.mjs';
const ROOT = process.env.ROOT, PER = Number(process.env.PER ?? 40), KIT = 'packages/typegpu-kit/';
let seed = 97; const rnd = () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const modules = ['testing','profiler','native/runtimes','targets','table','owner','hosting','readback','render/lighting','render/ao','picker','machines','passes','pipelines','cameras','coroutines','gltf/read','gltf/skin','history','web','native/react','native/host','animate','frames','render/instances','render/meshPool','render/poses','particles/particles','post/taa','post/finish','post/dof','debug/instrument','debug/recorder','grid','lists','render/environment','images'];
const old = ['passes', 'passPlan', 'pipelines', 'targets', 'cameras', 'table', 'machines', 'coroutines', 'hosting', 'web', 'native/host', 'native/react', 'readback', 'history', 'bindings', 'grid', 'picker', 'testing', 'lists', 'animate', 'render/instances', 'render/lighting', 'render/areaLights', 'render/ao', 'render/poses', 'render/impostors', 'render/lines', 'render/meshPool', 'render/splats', 'render/splats/readers', 'render/materials', 'render/environment', 'gltf/read', 'gltf/skin', 'gltf/draco', 'particles/particles', 'particles/trails', 'post/finish', 'post/taa', 'post/dof', 'post/tone', 'text/text', 'text/typeset', 'debug/instrument', 'debug/recorder', 'debug/observe', 'debug/gpuDebug', 'debug/graphLayout', 'debug/profiling', 'debug/measure', 'debug/commands'];
const more = { passPlan: ['passes'], 'render/splats': ['splats', 'reversed'], 'render/splats/readers': ['splats', 'splatFiles'], 'render/materials': ['render/lighting', 'render/instances'], 'debug/recorder': ['profiler', 'debug/profiling', 'debug/measure'], 'debug/commands': ['profiler', 'debug/observe', 'debug/instrument'], 'debug/gpuDebug': ['debug/gpuDebugPanel', 'debug/observe', 'profiler'], 'debug/profiling': ['profiler'], 'debug/instrument': ['profiler', 'debug/observe'], 'debug/observe': ['debug/observeDouble'], 'native/host': ['native', 'native/runtimes', 'native/worklets'], 'native/react': ['native/runtimes'], hosting: ['web', 'native/host'], 'text/typeset': ['text/text'], 'render/lighting': ['render/shadow', 'reversed'], targets: ['resolution'], 'post/tone': ['post/finish'] };
const have = new Set();
const kit = join(ROOT, KIT);
const cfg = ts.parseJsonConfigFileContent(ts.readConfigFile(join(kit, 'tsconfig.json'), ts.sys.readFile).config, ts.sys, kit);
const over = new Map(); let ver = 0; const names = cfg.fileNames.filter((f) => !f.includes('/tests/'));
const host = { getScriptFileNames: () => names, getScriptVersion: (f) => over.has(f) ? 'm' + ver : '0', getScriptSnapshot: (f) => { const t = over.get(f) ?? ts.sys.readFile(f); return t === undefined ? undefined : ts.ScriptSnapshot.fromString(t); }, getCurrentDirectory: () => kit, getCompilationSettings: () => cfg.options, getDefaultLibFileName: (o) => ts.getDefaultLibFilePath(o), ...ts.sys, fileExists: ts.sys.fileExists, readFile: ts.sys.readFile };
const service = ts.createLanguageService(host);
const typed = (file, text) => { const f = join(ROOT, file); over.set(f, text); ver++; const n = service.getSemanticDiagnostics(f).length + service.getSyntacticDiagnostics(f).length; over.delete(f); ver++; return n === 0; };
const picked = [], kinds = ['sign', 'bound', 'negate', 'missing', 'leak', 'swap', 'off-by-one', 'flag', 'binding'];
for (const m of modules) {
  const file = [`${KIT}src/${m}.ts`, `${KIT}src/${m}.tsx`].find((f) => existsSync(join(ROOT, f))); if (!file) { console.log('no', m); continue; }
  const tests = [m, ...(more[m] ?? [])].flatMap((t) => [`${KIT}tests/${t}.test.ts`, `${KIT}tests/${t}.test.gpu.ts`]).filter((t) => existsSync(join(ROOT, t)));
  if (!tests.length) { console.log('no tests', m); continue; }
  const text = readFileSync(join(ROOT, file), 'utf8'), all = sites(file).filter((s) => !have.has(s.file + s.start)); let n = 0, tries = 0;
  while (n < PER && tries++ < 400) {
    const pool = all.filter((s) => s.kind === kinds[Math.floor(rnd() * kinds.length)]); if (!pool.length) continue;
    const s = pool[Math.floor(rnd() * pool.length)]; if (have.has(s.file + s.start)) continue; have.add(s.file + s.start);
    if (!typed(file, text.slice(0, s.start) + s.to + text.slice(s.end))) continue;
    const line = text.slice(0, s.start).split('\n').length; n++;
    picked.push({ id: `D${String(picked.length + 1).padStart(4, '0')}`, ...s, line, from: text.slice(s.start, s.end), context: text.split('\n')[line - 1].trim(), module: m, tests: tests.filter((t) => !t.includes('.gpu.')) });
  }
}
writeFileSync('dense.json', JSON.stringify(picked, null, 1)); console.log(picked.length);
