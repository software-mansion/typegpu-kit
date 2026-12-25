// One module's mutants in one Vitest process: each rewrites the source, invalidates it and reruns the module's own unit tests
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createRequire } from 'node:module';
const ROOT = process.env.ROOT, module = process.argv[2];
const { createVitest } = await import(createRequire(join(ROOT, 'package.json')).resolve('vitest/node').replace(/\.cjs$/, '.js'));

process.chdir(ROOT);
const at = process.env.STUDY;
const list = JSON.parse(readFileSync(`${at}/dense.json`, 'utf8')).filter((m) => m.module === module && !existsSync(`${at}/dense/${m.id}.json`));
if (!list.length) process.exit(0);
const v = await createVitest('test', { root: ROOT, watch: false, project: ['!*(gpu)'], maxWorkers: 3, reporters: [{}], testTimeout: 10_000 });
const files = list[0].tests.map((t) => join(ROOT, t));
await v.standalone();
const run = async () => {
  const specs = files.flatMap((f) => v.getModuleSpecifications(f));
  const { testModules } = await v.runTestSpecifications(specs, false);
  const failed = [], tests = []; let broken = [];
  for (const m of testModules) { const name = m.moduleId.replace(ROOT + '/', ''); let bad = 0;
    for (const t of m.children.allTests()) { const k = `${name} :: ${t.fullName}`; tests.push(k); if (t.result().state === 'failed') { failed.push(k); bad++; } }
    if (!bad && m.errors().length) broken.push(name); }
  return { failed, tests, broken };
};
const clean = await run(); if (clean.failed.length || clean.broken.length) { console.log(module, 'not clean', clean); process.exit(2); }
writeFileSync(`${at}/dense/${module.replaceAll('/', '_')}.tests.json`, JSON.stringify(clean.tests));
for (const m of list) {
  const path = join(ROOT, m.file), text = readFileSync(path, 'utf8'); if (text.slice(m.start, m.end) !== m.from) throw new Error('moved ' + m.id);
    writeFileSync(path, text.slice(0, m.start) + m.to + text.slice(m.end)); const t0 = Date.now();
  const watch = setTimeout(() => { writeFileSync(path, text); writeFileSync(`${at}/dense/${m.id}.json`, JSON.stringify({ ...m, hang: true })); process.kill(process.pid, 'SIGTERM'); }, 45_000);
  let r; try { v.invalidateFile(path); r = await run(); } finally { writeFileSync(path, text); clearTimeout(watch); }
  writeFileSync(`${at}/dense/${m.id}.json`, JSON.stringify({ ...m, ...r, tests: undefined, seconds: (Date.now() - t0) / 1000 }));
}
console.log(module, list.length); await v.close(); process.exit(0);
