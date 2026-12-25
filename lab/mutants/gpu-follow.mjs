// Runs 5 seeded-random unit survivors of each weak module against its GPU tests, then the pictures. Appends, skips finished.
import { readFileSync, writeFileSync, appendFileSync, existsSync } from 'node:fs'; import { spawnSync } from 'node:child_process';
const S = process.env.S, ROOT = `${S}/tooling-mut2`, out = `${S}/study/gpu-follow.jsonl`;
const all = JSON.parse(readFileSync(`${S}/study/dense.json`));
const tests = { grid: ['tests/grid'], 'debug/instrument': ['tests/debug'] };
const modules = ['grid', 'post/finish', 'post/dof', 'post/taa', 'render/environment', 'particles/particles', 'render/poses', 'render/ao', 'render/lighting', 'render/instances', 'render/meshPool', 'debug/instrument'];
let seed = 7; const rnd = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
const done = new Set(existsSync(out) ? readFileSync(out, 'utf8').trim().split('\n').filter(Boolean).map((l) => JSON.parse(l).id) : []);
const run = (args) => { const r = spawnSync('/Users/konradreczko/Projects/TypeGPU/kit-0.3-lab/vt', ['timeout', '300', 'gpu-lock', 'load', 'run', '--max-wait', '200s', 'lab-tooling-dev', '--', 'npx', 'vitest', 'run', ...args, '--maxWorkers=3'], { cwd: ROOT, encoding: 'utf8' });
  const t = r.stdout + r.stderr; const files = /Test Files .*/.exec(t)?.[0]; return { status: r.status, files, failed: [...new Set([...t.matchAll(/FAIL +\|?[^|]*\|? *(.*)/g)].map((m) => m[1].slice(0, 120)))].slice(0, 6) }; };
for (const module of modules) {
  const left = all.filter((m) => m.module === module && existsSync(`${S}/study/dense/${m.id}.json`)).filter((m) => { const r = JSON.parse(readFileSync(`${S}/study/dense/${m.id}.json`)); return !r.failed.length && !r.broken.length && !r.hung; });
  const picked = []; while (picked.length < 5 && left.length) picked.push(left.splice(Math.floor(rnd() * left.length), 1)[0]);
  for (const m of picked) { if (done.has(m.id)) continue;
    const file = `${ROOT}/${m.file}`, t = readFileSync(file, 'utf8'); if (t.slice(m.start, m.end) !== m.from) throw new Error('moved ' + m.id);
    writeFileSync(file, t.slice(0, m.start) + m.to + t.slice(m.end)); let own, looks;
    try { own = run([...(tests[module] ?? [`tests/${module}`]), '--project', 'typegpu-kit (gpu)']); if (own.files && own.status === 0) looks = run(['tests/looks', '--project', 'typegpu-kit-examples (gpu)']); } finally { writeFileSync(file, t); }
    if (!own.files || (looks && !looks.files)) { console.log(m.id, 'no result', own.status); continue; }
    appendFileSync(out, JSON.stringify({ id: m.id, module, context: m.context.slice(0, 120), from: m.from.slice(0, 60), to: m.to.slice(0, 60), own, looks }) + '\n');
    console.log(m.id, module, own.status ? 'GPU' : looks?.status ? 'LOOKS' : 'survives', m.context.slice(0, 90)); } }
