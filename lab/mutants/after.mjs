// Kill rates of A (design) and B (held out): the old suite, then with the pictures, then with the sharpened tests
import { existsSync, readFileSync, readdirSync } from 'node:fs';
const drifting = /stampede|fishtank|slime|open-roads/;
const aimed = new Set(['B120', 'A111', 'A121', 'B080', 'B104', 'A093', 'A097', 'B040', 'B085', 'A031', 'B009']);
const noise = new Set(['A023']);
const out = { A: { n: 0, before: 0, looks: 0, after: 0, left: [], pics: [] }, B: { n: 0, before: 0, looks: 0, after: 0, left: [], pics: [] } };
let missing = [];
for (const f of readdirSync('results').filter((f) => /^[AB]\d+.json$/.test(f))) {
  const r = JSON.parse(readFileSync('results/' + f)); const o = out[r.id[0]]; o.n++;
  const before = r.unit.failed.length + r.gpu.failed.length > 0;
  let pic = false; const l = `looks/${r.id}.json`;
  if (existsSync(l) && readFileSync(l, 'utf8') !== 'PLACEHOLDER') { const j = JSON.parse(readFileSync(l)); const base = Object.keys(j.scenes).length; if (!base && !j.failed.length) missing.push(r.id); pic = !noise.has(r.id) && (j.failed.length > 0 || Object.entries(j.scenes).some(([s, v]) => v[2] > (drifting.test(s) ? 10 : 1))); } else missing.push(r.id);
  if (before) o.before++; if (pic && !before) o.pics.push(r.id); if (before || pic) o.looks++; if (before || pic || aimed.has(r.id)) o.after++; else o.left.push(r.id);
}
for (const [k, o] of Object.entries(out)) console.log(k, o.n, 'before', o.before, (100 * o.before / o.n).toFixed(0) + '%', 'with pictures', o.looks, (100 * o.looks / o.n).toFixed(0) + '%', 'with aimed tests', o.after, (100 * o.after / o.n).toFixed(0) + '%', '\n  new by pictures', o.pics.join(' '), '\n  left', o.left.join(' '));
console.log('no picture run', missing.join(' '));
