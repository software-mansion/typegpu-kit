// Which test files can reach a kit source file, following named imports through the index.
import { createRequire } from 'node:module';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
const ROOT = process.env.ROOT;
const KIT = join(ROOT, 'packages/typegpu-kit');
const require = createRequire(join(KIT, 'package.json'));
export const ts = require('typescript');
const pkg = JSON.parse(readFileSync(join(KIT, 'package.json'), 'utf8'));
const parse = new Map();
const isFile = (p) => existsSync(p) && !readdirSafe(p);
const readdirSafe = (p) => { try { readdirSync(p); return true; } catch { return false; } };
const EX = join(ROOT, 'packages/typegpu-kit-examples');
const exPkg = JSON.parse(readFileSync(join(EX, 'package.json'), 'utf8'));
function target(from, spec) {
  if (spec.startsWith('.')) {
    for (const s of ['', '.ts', '.tsx', '/index.ts']) { const p = resolve(dirname(from), spec + s); if (isFile(p)) return p; }
  }
  for (const [name, dir, exp] of [['@typegpu/kit', KIT, pkg.exports], ['typegpu-kit-examples', EX, exPkg.exports ?? {}]]) {
    if (spec === name || spec.startsWith(name + '/')) {
      const key = '.' + spec.slice(name.length);
      let e = exp[key];
      if (!e) for (const [k, v] of Object.entries(exp)) if (k.includes('*')) { const [a, b] = k.split('*'); if (key.startsWith(a) && key.endsWith(b)) e = v.replace('*', key.slice(a.length, key.length - b.length)); }
      if (typeof e === 'string') { const p = join(dir, e); if (isFile(p)) return p; }
    }
  }
}
function read(file) {
  if (parse.has(file)) return parse.get(file);
  const out = { deps: [], named: new Map() }; // deps: [target, names|null]
  parse.set(file, out);
  if (!/\.tsx?$/.test(file)) return out;
  const text = readFileSync(file, 'utf8');
  const sf = ts.createSourceFile(file, text, ts.ScriptTarget.Latest, true);
  const add = (spec, names) => { const t = target(file, spec); if (t) out.deps.push([t, names]); };
  const visit = (n) => {
    if (ts.isImportDeclaration(n) && !n.importClause?.isTypeOnly) {
      const b = n.importClause?.namedBindings;
      if (b && ts.isNamedImports(b)) { const names = b.elements.filter((e) => !e.isTypeOnly).map((e) => (e.propertyName ?? e.name).text); if (names.length) add(n.moduleSpecifier.text, names); }
      else add(n.moduleSpecifier.text, null);
    } else if (ts.isExportDeclaration(n) && n.moduleSpecifier && !n.isTypeOnly) {
      const c = n.exportClause; const t = target(file, n.moduleSpecifier.text);
      if (t) {
        if (c && ts.isNamespaceExport(c)) out.named.set(c.name.text, [t, null]);
        else if (c) for (const e of c.elements) out.named.set(e.name.text, [t, [(e.propertyName ?? e.name).text]]);
        out.deps.push([t, null, true]);
      }
    } else if (ts.isCallExpression(n) && n.expression.kind === ts.SyntaxKind.ImportKeyword && file !== join(EX, 'src/index.ts') && ts.isStringLiteral(n.arguments[0])) add(n.arguments[0].text, null);
    ts.forEachChild(n, visit);
  };
  visit(sf);
  return out;
}
const INDEX = join(KIT, 'src/index.ts');
export function closure(file) {
  const seen = new Set();
  const go = (f, names) => {
    if (f === INDEX && names) { for (const n of names) { const t = read(INDEX).named.get(n); if (t) go(t[0], null); } return; }
    if (seen.has(f)) return; seen.add(f);
    for (const [t, ns] of read(f).deps) go(t, ns);
  };
  go(file, null);
  return seen;
}
const list = (dir) => readdirSync(dir, { recursive: true, withFileTypes: true }).filter((e) => e.isFile() && !e.parentPath.includes('node_modules')).map((e) => join(e.parentPath, e.name));
export const tests = [
  ...list(join(KIT, 'tests')), ...list(join(EX, 'tests')), ...list(join(ROOT, 'apps/typegpu-kit-docs/tests')), ...list(join(ROOT, 'apps/typegpu-kit-native/tests')),
].filter((f) => /\.test(\.gpu)?\.ts$/.test(f));
export const reach = new Map(tests.map((t) => [relative(ROOT, t), new Set([...closure(t)].map((f) => relative(ROOT, f)))]));
export const sources = list(join(KIT, 'src')).filter((f) => /\.tsx?$/.test(f)).map((f) => relative(ROOT, f));
export const testsFor = (src) => [...reach].filter(([, set]) => set.has(src)).map(([t]) => t);
if (process.argv[1].endsWith('graph.mjs')) for (const s of sources) { const t = testsFor(s); console.log(s.replace('packages/typegpu-kit/src/', '').padEnd(34), 'unit', String(t.filter((x) => !x.includes('.gpu.')).length).padStart(3), 'gpu', t.filter((x) => x.includes('.gpu.')).length); }
