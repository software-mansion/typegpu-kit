// Bytes an agent reads to answer each question, over a docs tree and its skill.
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
const [dir, skillPath, flag, set = './questions.mjs'] = process.argv.slice(2);
const { held, modules, questions } = await import(set);
const skill = readFileSync(skillPath, 'utf8');
const md = readdirSync(dir, { recursive: true, withFileTypes: true }).filter((e) => e.isFile()).map((e) => join(e.parentPath, e.name));
const docs = md.filter((f) => /\.(md|ts)$/.test(f) && !relative(dir, f).startsWith('examples/')).map((f) => [f, readFileSync(f, 'utf8')]);
const OUTPUT_CAP = 30_000;
const PAGE_CAP = 100_000;
const has = (text, answer) => answer.every((a) => a.test(text));
const re = (words) => new RegExp(words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/[ -]/g, '[ -]?')).join('|'), 'i');
/** The page a link or a bare module name in the index leads to. */
const pageOf = (link) => { const [href, anchor] = link.split('#'); const part = anchor && join(resolve(dirname(skillPath), href).replace(resolve(dirname(skillPath), '../../docs'), resolve(dir)).replace(/\.md$/, ''), anchor + '.md'); if (part && existsSync(part)) return part; let f = resolve(dirname(skillPath), href).replace(resolve(dirname(skillPath), '../../docs'), resolve(dir)); if (!existsSync(f)) return; if (statSync(f).isDirectory()) { f = join(f, 'scene.ts'); if (!existsSync(f)) return; } return f; };
/** The files a line of the index names: its links, or its paths in code. */
const targetsOf = (line) => { const links = [...line.matchAll(/\]\(([^)]+)\)/g)].map(([, href]) => pageOf(href)); if (links.length) return links; return [...line.matchAll(/`((?:api|concepts|examples|kit|programs|recipes|setup)\/[^`]*)`/g)].map(([, p]) => { let f = join(dir, p); if (p.endsWith('/')) f = join(f, 'scene.ts'); return existsSync(f) ? f : undefined; }); };
const named = (name) => ['kit/' + name + '.md', 'kit/' + name.replace(/[A-Z]/g, (c) => '-' + c.toLowerCase()) + '.md', 'api/' + name + '.md'].map((p) => join(dir, p)).find((f) => existsSync(f) && !/^# Moved/.test(readFileSync(f, 'utf8')));
/** Index first: an agent that picks a line naming the right module, best word match first, and reads what it links, whole. */
function byIndex([id, , words, answer]) {
  const mod = new RegExp(`\\b(${modules[id]})\\b`);
  const lines = skill.split('\n').filter((l) => /^\s*- /.test(l) && (mod.test(l) || l.includes('`programs/')));
  const scored = lines.map((l, i) => [words.filter((w) => re([w]).test(l)).length, -i, l]).sort((a, b) => b[0] - a[0] || b[1] - a[1]);
  if (!scored.length || scored[0][0] === 0) return { found: false, bytes: 0, files: 0, miss: 'index' };
  let read = '', bytes = 0, files = 0; const seen = new Set();
  for (const [n, , line] of scored) {
    if (n === 0) break;
    read += line;
    const targets = targetsOf(line);
    if (!targets.length) targets.push(...[...line.matchAll(/`(\w+)/g)].map(([, name]) => named(name)));
    for (const f of targets) {
      if (!f || seen.has(f)) continue; seen.add(f);
      const text = readFileSync(f, 'utf8').slice(0, PAGE_CAP); read += text; bytes += text.length; files++;
      if (has(read, answer)) return { found: true, bytes, files, join: joins(read), read };
      if (files === 4) return { found: false, bytes, files, miss: 'page' };
    }
  }
  return { found: false, bytes, files, miss: 'page' };
}
/** The least an agent reads that understands the index: the smallest file, linked by a line naming the module, that answers. */
function byOracle([id, , , answer]) {
  const mod = new RegExp(`\\b(${modules[id]})\\b`);
  let best = { found: false, bytes: 0, files: 0 };
  for (const line of skill.split('\n').filter((l) => /^\s*- /.test(l) && (mod.test(l) || l.includes('`programs/')))) {
    const targets = targetsOf(line);
    if (!targets.length) targets.push(...[...line.matchAll(/`(\w+)/g)].map(([, name]) => named(name)));
    let read = line, bytes = 0, files = 0;
    for (const f of targets) { if (!f) continue; const text = readFileSync(f, 'utf8').slice(0, PAGE_CAP); read += text; bytes += text.length; files++; if (has(read, answer)) { if (!best.found || bytes < best.bytes) best = { found: true, bytes, files }; break; } }
  }
  return best;
}
/** Search first: grep every page for the words, read the matching lines, then the files with most matches, whole. */
function bySearch([, , words, answer]) {
  const w = re(words); let out = ''; const hits = [];
  for (const [f, text] of docs) {
    let n = 0, title = 0;
    for (const line of text.split('\n')) if (w.test(line)) { n++; if (/^#/.test(line)) title += 3; out += `${relative(dir, f)}:${line}\n`; }
    if (n) hits.push([n + title, f, text]);
  }
  if (!hits.length) return { found: false, bytes: 0, files: 0, miss: 'search' };
  let read = out.slice(0, OUTPUT_CAP), bytes = read.length, files = 0;
  if (has(read, answer)) return { found: true, bytes, files, join: joins(read), read };
  for (const [, , text] of hits.sort((a, b) => b[0] - a[0]).slice(0, 3)) {
    read += text.slice(0, PAGE_CAP); bytes += Math.min(text.length, PAGE_CAP); files++;
    if (has(read, answer)) return { found: true, bytes, files, join: joins(read), read };
  }
  return { found: false, bytes, files, miss: 'page' };
}
const joins = (text) => (process.env.HOP && text.includes('In your own code, ')) || [...text.matchAll(/```tsx?\n([^]*?)```/g)].some(([, c]) => c.includes("'use gpu'")) || (!text.includes('```') && text.includes("'use gpu'"));
const q = (xs, p) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[Math.min(s.length - 1, Math.floor(p * s.length))] : 0; };
const rows = questions.map((each) => ({ id: each[0], held: held.has(each[0]), index: byIndex(each), search: bySearch(each), oracle: byOracle(each) }));
// An agent that misses in the index searches next, and pays for both
for (const r of rows) r.both = r.index.found ? r.index : { found: r.search.found, bytes: r.index.bytes + r.search.bytes, files: r.index.files + r.search.files };
const kb = (n) => (n / 1000).toFixed(1).padStart(6);
if (flag === '-v') for (const r of rows) console.log(r.id.padEnd(15), r.held ? 'H' : ' ', 'index', r.index.found ? 'ok ' : `-- ${r.index.miss}`.padEnd(9), kb(r.index.bytes), ' search', r.search.found ? 'ok ' : `-- ${r.search.miss}`.padEnd(9), kb(r.search.bytes), ' oracle', r.oracle.found ? 'ok' : '--', kb(r.oracle.bytes));
const sum = (name, set) => { for (const p of ['index', 'search', 'both', 'oracle']) { const ok = set.filter((r) => r[p].found); const bytes = set.map((r) => r[p].bytes); console.log(name.padEnd(8), p.padEnd(7), `answered ${ok.length}/${set.length}`, 'median', kb(q(bytes, 0.5)), 'mean', kb(bytes.reduce((a, b) => a + b, 0) / bytes.length), 'p90', kb(q(bytes, 0.9)), 'KB'); } };
sum('design', rows.filter((r) => !r.held)); sum('held out', rows.filter((r) => r.held)); sum('all', rows);
console.log('SKILL.md', skill.length, 'docs', docs.reduce((n, [, t]) => n + t.length, 0));
console.log('answers whose reading holds a shader joined to the module', rows.filter((r) => r.both.found && (r.index.found ? r.index.join : r.search.join)).length, 'of', rows.length);
if (process.env.LIST) for (const r of rows) if (r.both.found && !(r.index.found ? r.index.join : r.search.join)) { const x = r.index.found ? r.index : r.search; const got = questions.find((e) => e[0] === r.id); console.log(r.id.padEnd(16), got[1].slice(0, 60).padEnd(62), r.index.found ? 'index' : 'search', (x.read.match(/^# .*$/gm) ?? []).join(' | ').slice(0, 110)); }
