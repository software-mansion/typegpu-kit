// Runs the look test against mutants and keeps each scene's distance from its picture.
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const ROOT = process.env.ROOT, OUT = 'looks'; mkdirSync(OUT, { recursive: true });
const ids = process.argv.slice(2);
const muts = JSON.parse(readFileSync('mutants.json', 'utf8'));
for (const id of ids) {
  const out = join(OUT, id + '.json'); if (existsSync(out)) continue;
  const m = muts.find((x) => x.id === id); const path = m && join(ROOT, m.file); const text = m && readFileSync(path, 'utf8');
  if (m) writeFileSync(path, text.slice(0, m.start) + m.to + text.slice(m.end));
  const at = Date.now(); let r; const log = join(process.cwd(), OUT, id + '.log'); writeFileSync(log, '');
  try { r = spawnSync('/Users/konradreczko/Projects/TypeGPU/kit-0.3-lab/vt', ['timeout', '400', 'gpu-lock', 'load', 'run', 'lab-tooling-looks', '--', 'npx', 'vitest', 'run', '--project', 'typegpu-kit-examples (gpu)', 'looks'], { cwd: ROOT, encoding: 'utf8', timeout: 3_600_000, env: { ...process.env, LOOK_LOG: log } }); }
  finally { if (m) writeFileSync(path, text); }
  const scenes = {}; for (const [, name, worst, mean, off] of readFileSync(log, 'utf8').matchAll(/LOOK (\S+) worst (\d+) mean (\S+) off (\S+)/g)) scenes[name] = [+worst, +mean, +off];
  const failed = [...r.stdout.matchAll(/× (\S+) looks/g)].map(([, n]) => n);
  writeFileSync(out, JSON.stringify({ id, seconds: (Date.now() - at) / 1000, scenes, failed }));
  const bad = Object.entries(scenes).filter(([, s]) => s[2] > 1).map(([n, s]) => `${n}:${s.join('/')}`);
  console.log(id, m?.file.replace('packages/typegpu-kit/src/', ''), m?.line, 'crashed', failed.length, 'off', bad.length, bad.slice(0, 6).join(' '), `${((Date.now() - at) / 1000).toFixed(0)}s`);
}
