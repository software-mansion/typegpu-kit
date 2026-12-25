// For each module: mutants, kills, and its tests by how many mutants they caught and how many they alone caught
import { readFileSync, readdirSync } from 'node:fs';
const all = JSON.parse(readFileSync('dense.json')); const mods = [...new Set(all.map((m) => m.module))]; const want = process.argv[2];
let N = 0, K = 0, T = 0, idle = 0, never = 0;
for (const m of mods) {
  const ran = readdirSync('dense').filter((f) => /^D/.test(f)).map((f) => JSON.parse(readFileSync('dense/' + f))).filter((r) => r.module === m); if (!ran.length) continue;
  let tests; try { tests = JSON.parse(readFileSync(`dense/${m.replaceAll('/', '_')}.tests.json`)); } catch { console.log(m, 'no tests'); continue; }
  const killed = ran.filter((r) => r.hang || r.failed.length || r.broken.length), c = new Map(tests.map((t) => [t, [0, 0, 0]]));
  for (const r of ran) for (const t of r.failed ?? []) { const e = c.get(t); if (!e) continue; e[0]++; if (r.failed.length === 1) e[1]++; if (r.failed.length === 2) e[2]++; }
  const z = [...c].filter(([, e]) => e[0] === 0), a = [...c].filter(([, e]) => e[0] > 0 && e[1] === 0);
  N += ran.length; K += killed.length; T += c.size; idle += z.length; never += a.length;
  console.log(`${m}: ${killed.length}/${ran.length} killed, ${ran.filter((r) => r.hang).length} hung, ${ran.filter((r) => r.broken?.length && !r.failed.length).length} broke the file; ${c.size} tests, ${z.length} caught nothing, ${a.length} never alone`);
  if (want && (want === 'all' || want === m)) for (const [t, e] of [...c].sort((x, y) => x[1][0] - y[1][0] || x[1][1] - y[1][1])) if (want !== 'all' || !e[1]) console.log('   ', String(e[0]).padStart(2), String(e[1]).padStart(2), t.replace('packages/typegpu-kit/tests/', '').slice(0, 170));
}
console.log(`total ${K}/${N} killed; ${T} tests, ${idle} caught nothing, ${never} never alone`);
