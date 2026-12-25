// prove.mjs <id> <test file>: whether a test now catches a dense mutant, in the worktree
import { readFileSync, writeFileSync } from 'node:fs'; import { spawnSync } from 'node:child_process';
const all = JSON.parse(readFileSync(`${process.env.S}/study/dense.json`));
for (const pair of process.argv.slice(2)) { const [id, test] = pair.split(':'); const m = all.find((x) => x.id === id), t = readFileSync(m.file, 'utf8'); let at = m.start; if (t.slice(m.start, m.end) !== m.from) throw new Error('moved ' + id);
  writeFileSync(m.file, t.slice(0, at) + m.to + t.slice(m.end)); let r; try { r = spawnSync('/Users/konradreczko/Projects/TypeGPU/kit-0.3-lab/vt', ['timeout', '100', 'npx', 'vitest', 'run', `packages/typegpu-kit/tests/${test}`, '--project', 'typegpu-kit (unit)', '--maxWorkers=1'], { encoding: 'utf8' }); } finally { writeFileSync(m.file, t); }
  console.log(id, m.context.slice(0, 70), r.status === 0 ? 'SURVIVES' : 'caught', (r.stdout.match(/Tests .*/) ?? [''])[0]); }
