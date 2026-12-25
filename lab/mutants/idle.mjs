// Kit unit tests that failed for no mutant, by file, with how many mutants reached their module
import { readFileSync, readdirSync } from 'node:fs';
const rows = [];
for (const dir of ['results', 'targeted']) for (const f of readdirSync(dir).filter((f) => /^[ABC]\d+.json$/.test(f))) rows.push(JSON.parse(readFileSync(`${dir}/${f}`, 'utf8')));
const killed = new Set(rows.flatMap((r) => r.unit.failed.map((x) => `${x.file} :: ${x.test}`)));
const all = JSON.parse(readFileSync('all-tests.json', 'utf8'));
const by = new Map();
for (const t of all) { const file = t.file.replace(/^.*\/tooling\//, ''); const e = by.get(file) ?? { all: 0, idle: [] }; e.all++; if (!killed.has(`${file} :: ${t.name.replaceAll(' > ', ' ')}`)) e.idle.push(t.name); by.set(file, e); }
let idle = 0, total = 0;
for (const [file, e] of [...by].sort()) { idle += e.idle.length; total += e.all; if (e.idle.length) { console.log(`\n${file.replace('packages/typegpu-kit/tests/', '')} ${e.idle.length}/${e.all} idle`); if (process.argv[2] === '-v') for (const n of e.idle) console.log('   ' + n.slice(0, 170)); } }
console.log('\n', idle, 'idle of', total, 'unit tests over', rows.length, 'mutants');
