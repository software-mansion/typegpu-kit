// Greedy smallest set of a module's tests that keeps every kill; the rest are candidates to read, not to delete unread
import { readFileSync, readdirSync } from 'node:fs';
const mods = [...new Set(JSON.parse(readFileSync('dense.json')).map((m) => m.module))]; const want = process.argv.slice(2); let out = 0, all = 0;
for (const m of mods) {
  if (want.length && !want.includes(m)) continue;
  const ran = readdirSync('dense').filter((f) => /^D/.test(f)).map((f) => JSON.parse(readFileSync('dense/' + f))).filter((r) => r.module === m && r.failed?.length); if (!ran.length) continue;
  const tests = JSON.parse(readFileSync(`dense/${m.replaceAll('/', '_')}.tests.json`)); const left = new Set(ran), kept = [];
  while (left.size) { let best, n = 0; for (const t of tests) { const k = [...left].filter((r) => r.failed.includes(t)).length; if (k > n) { n = k; best = t; } } if (!best) break; kept.push([best, n]); for (const r of [...left]) if (r.failed.includes(best)) left.delete(r); }
  const keep = new Set(kept.map(([t]) => t)); const rest = tests.filter((t) => !keep.has(t)); out += rest.length; all += tests.length;
  console.log(`\n${m}: ${keep.size} of ${tests.length} tests keep all ${ran.length} kills`);
  if (want.length) for (const t of rest) console.log('   ', String(ran.filter((r) => r.failed.includes(t)).length).padStart(2), t.replace('packages/typegpu-kit/tests/', '').slice(0, 190));
}
console.log(`\n${all - out} of ${all} tests keep every kill`);
