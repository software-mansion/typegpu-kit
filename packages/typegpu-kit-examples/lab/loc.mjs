// Lines per file: all, and code only (without comments and blank lines). node lab/loc.mjs <files…>
import { readFileSync } from 'node:fs';
import ts from 'typescript';

function codeLines(text) {
  const source = ts.createSourceFile('x.ts', text, ts.ScriptTarget.Latest, true);
  const lines = new Set();
  const visit = (node) => {
    const children = [];
    ts.forEachChild(node, (child) => void children.push(child));
    const from = node.getStart(source);
    let at = from;
    const mark = (a, b) => {
      // Token text between children, without its comments
      const between = text
        .slice(a, b)
        .replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g, (c) => c.replace(/[^\n]/g, ' '));
      const line = source.getLineAndCharacterOfPosition(a).line;
      between.split('\n').forEach((part, k) => part.trim() && lines.add(line + k));
    };
    for (const child of children) {
      mark(at, child.getStart(source));
      visit(child);
      at = child.getEnd();
    }
    if (node.kind !== ts.SyntaxKind.EndOfFileToken) mark(at, node.getEnd());
  };
  visit(source);
  return lines.size;
}
let all = 0;
let code = 0;
for (const file of process.argv.slice(2)) {
  const text = readFileSync(file, 'utf8');
  const [a, c] = [text.split('\n').length - 1, codeLines(text)];
  all += a;
  code += c;
  console.log(`${String(a).padStart(6)} ${String(c).padStart(6)}  ${file}`);
}
console.log(`${String(all).padStart(6)} ${String(code).padStart(6)}  total (all, code)`);
