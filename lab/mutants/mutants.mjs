// Enumerates mutation sites over the kit's source and samples them, a file at a time.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { ts, sources, testsFor } from './graph.mjs';
const ROOT = process.env.ROOT;
const K = ts.SyntaxKind;
let seed = Number(process.env.SEED ?? 7);
const rnd = () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const swapNames = { x: 'y', y: 'x', width: 'height', height: 'width', near: 'far', far: 'near', min: 'max', max: 'min', read: 'write', write: 'read', previous: 'current', first: 'count', color: 'depth', start: 'end', end: 'start', up: 'right', low: 'high', columns: undefined };
export function sites(file) {
  const text = readFileSync(join(ROOT, file), 'utf8');
  const sf = ts.createSourceFile(file, text, ts.ScriptTarget.Latest, true);
  const out = [];
  const add = (kind, node, replacement, at = node.getStart(sf), end = node.getEnd()) => out.push({ kind, file, start: at, end, to: replacement });
  const visit = (n) => {
    if (ts.isTypeNode(n) || ts.isInterfaceDeclaration(n) || ts.isTypeAliasDeclaration(n) || ts.isThrowStatement(n) || ts.isImportDeclaration(n) || ts.isExportDeclaration(n) || ts.isTemplateExpression(n)) return;
    if (ts.isCallExpression(n) && /\.\$name$|^(console\.|new Error)/.test(n.expression.getText(sf))) { ts.forEachChild(n.expression, visit); return; }
    if (ts.isBinaryExpression(n)) {
      const op = n.operatorToken; const k = op.kind;
      const str = [n.left, n.right].some((e) => ts.isStringLiteralLike(e) || ts.isTemplateExpression(e));
      const undef = [n.left, n.right].some((e) => e.getText(sf) === 'undefined' || ts.isTypeOfExpression(e));
      if (k === K.PlusToken && !str) add('sign', op, '-');
      if (k === K.MinusToken) add('sign', op, '+');
      if (k === K.LessThanToken) add('bound', op, '<=');
      if (k === K.LessThanEqualsToken) add('bound', op, '<');
      if (k === K.GreaterThanToken) add('bound', op, '>=');
      if (k === K.GreaterThanEqualsToken) add('bound', op, '>');
      if (k === K.EqualsEqualsEqualsToken && !undef) add('negate', op, '!==');
      if (k === K.ExclamationEqualsEqualsToken && !undef) add('negate', op, '===');
      if (k === K.AmpersandAmpersandToken) add('negate', op, '||');
      if (k === K.BarBarToken) add('negate', op, '&&');
      if (k === K.PlusEqualsToken) add('sign', op, '=');
    }
    if (ts.isPrefixUnaryExpression(n) && n.operator === K.MinusToken && !ts.isNumericLiteral(n.operand)) add('sign', n, n.operand.getText(sf));
    if (ts.isIfStatement(n)) add('negate', n.expression, `!(${n.expression.getText(sf)})`);
    if (ts.isExpressionStatement(n) && (ts.isCallExpression(n.expression))) { const t = n.expression.getText(sf); add(/destroy|dispose|\.delete\(|\.end\(/.test(t) ? 'leak' : 'missing', n, ts.isBlock(n.parent) || ts.isSourceFile(n.parent) ? '' : ';'); }
    if (ts.isExpressionStatement(n) && ts.isBinaryExpression(n.expression) && n.expression.operatorToken.kind === K.EqualsToken) add('missing', n, ts.isBlock(n.parent) ? '' : ';');
    if (ts.isCallExpression(n) && n.arguments.length >= 2) {
      const [a, b] = n.arguments;
      const fn = (e) => ts.isArrowFunction(e) || ts.isObjectLiteralExpression(e) || ts.isSpreadElement(e) || e.getText(sf) === 'undefined';
      if (!fn(a) && !fn(b) && a.getText(sf) !== b.getText(sf) && !/(^|\.)(max|min|add|mul|dot|allEq)$/.test(n.expression.getText(sf))) add('swap', n, `${b.getText(sf)}, ${a.getText(sf)}`, a.getStart(sf), b.getEnd());
    }
    if (ts.isNumericLiteral(n) && !ts.isPropertyAssignment(n.parent) && /^\d+$/.test(n.text) && Number(n.text) < 64) add('off-by-one', n, String(Number(n.text) + 1));
    if ((n.kind === K.TrueKeyword || n.kind === K.FalseKeyword)) add('flag', n, n.kind === K.TrueKeyword ? 'false' : 'true');
    if (ts.isPropertyAccessExpression(n) && Object.hasOwn(swapNames, n.name.text) && swapNames[n.name.text]) add('binding', n.name, swapNames[n.name.text]);
    ts.forEachChild(n, visit);
  };
  visit(sf);
  return out;
}
if (process.argv[1].endsWith('mutants.mjs')) {
  const count = Number(process.argv[2] ?? 130);
  // type check with a language service, one changed file at a time
  const kit = join(ROOT, 'packages/typegpu-kit');
  const cfg = ts.parseJsonConfigFileContent(ts.readConfigFile(join(kit, 'tsconfig.json'), ts.sys.readFile).config, ts.sys, kit);
  const over = new Map(); let ver = 0;
  const names = cfg.fileNames.filter((f) => !f.includes('/tests/'));
  const host = { getScriptFileNames: () => names, getScriptVersion: (f) => over.has(f) ? 'm' + ver : '0', getScriptSnapshot: (f) => { const t = over.get(f) ?? ts.sys.readFile(f); return t === undefined ? undefined : ts.ScriptSnapshot.fromString(t); }, getCurrentDirectory: () => kit, getCompilationSettings: () => cfg.options, getDefaultLibFileName: (o) => ts.getDefaultLibFilePath(o), fileExists: ts.sys.fileExists, readFile: ts.sys.readFile, readDirectory: ts.sys.readDirectory, directoryExists: ts.sys.directoryExists, getDirectories: ts.sys.getDirectories, realpath: ts.sys.realpath };
  const service = ts.createLanguageService(host);
  const typed = (file, text) => { const f = join(ROOT, file); over.set(f, text); ver++; const n = service.getSemanticDiagnostics(f).length + service.getSyntacticDiagnostics(f).length; over.delete(f); ver++; return n === 0; };
  if (process.env.CHECK) { for (const f of sources) { const d = [...service.getSemanticDiagnostics(join(ROOT, f))]; if (d.length) console.log(f, d.length, ts.flattenDiagnosticMessageText(d[0].messageText, ' ').slice(0, 160)); } process.exit(); }
  const files = sources.filter((f) => !/ltcTables|geometry\/README|\/types\.ts$|text\/data|debug\/panel|gpuDebugPanel/.test(f) && testsFor(f).length).map((f) => ({ f, s: sites(f) })).filter(({ s }) => s.length >= 3);
  const total = files.reduce((n, { s }) => n + s.length, 0);
  const weight = (x) => Math.sqrt(x.s.length);
  const sum = files.reduce((n, x) => n + weight(x), 0);
  const kinds = ['sign', 'bound', 'negate', 'missing', 'leak', 'swap', 'off-by-one', 'flag', 'binding'];
  const picked = []; const taken = new Set(); let typeErrors = 0, tries = 0;
  while (picked.length < count) {
    tries++;
    let r = rnd() * sum; const file = files.find((x) => (r -= weight(x)) < 0) ?? files[0];
    const kind = kinds[Math.floor(rnd() * kinds.length)];
    const pool = file.s.filter((m) => m.kind === kind); if (!pool.length) continue;
    const m = pool[Math.floor(rnd() * pool.length)]; const key = m.file + m.start + m.kind; if (taken.has(key)) continue; taken.add(key);
    const text = readFileSync(join(ROOT, m.file), 'utf8');
    if (!typed(m.file, text.slice(0, m.start) + m.to + text.slice(m.end))) { typeErrors++; continue; }
    const line = text.slice(0, m.start).split('\n').length;
    picked.push({ id: `${picked.length % 5 < 3 ? 'A' : 'B'}${String(picked.length + 1).padStart(3, '0')}`, ...m, line, from: text.slice(m.start, m.end), context: text.split('\n')[line - 1].trim() });
  }
  writeFileSync('mutants.json', JSON.stringify(picked, null, 1));
  console.log({ files: files.length, total, tries, typeErrors, picked: picked.length });
  const by = {}; for (const m of picked) by[m.kind] = (by[m.kind] ?? 0) + 1; console.log(by);
}
