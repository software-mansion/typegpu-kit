import { existsSync, readFileSync, readdirSync } from 'node:fs';
const res = readdirSync('results').filter((f) => /^[AB]\d+.json$/.test(f)).map((f) => JSON.parse(readFileSync(`results/${f}`, 'utf8')));
const group = (f) => f.includes('examples/tests') ? 'examples' : f.includes('conformance') ? 'conformance' : f.includes('docs/tests') ? 'docs' : f.includes('.gpu.') ? 'kit gpu' : 'kit unit';
const by = new Map(); const add = (g, id, alone) => { const e = by.get(g) ?? { hits: 0, alone: [] }; e.hits++; if (alone) e.alone.push(id); by.set(g, e); };
let withLooks = 0, looksRun = 0, any = 0;
for (const r of res) {
  const gs = new Set([...r.unit.failed, ...r.gpu.failed].map((f) => group(f.file)));
  const f = `looks/${r.id}.json`; if (existsSync(f)) { const l = JSON.parse(readFileSync(f)); if (Object.keys(l.scenes ?? {}).length || l.failed.length) { looksRun++; if (l.failed.length || Object.entries(l.scenes).some(([s, v]) => v[2] > (/stampede|fishtank|slime|open-roads/.test(s) ? 10 : 1))) { gs.add('looks'); } } }
  if (gs.size) any++; if (gs.size === 1 && gs.has('looks')) withLooks++;
  for (const g of gs) add(g, r.id, gs.size === 1);
}
console.log(res.length, 'killed', any, 'looks ran on', looksRun, 'new from looks', withLooks);
for (const [g, e] of by) console.log(g, e.hits, 'alone', e.alone.length, e.alone.join(' '));
