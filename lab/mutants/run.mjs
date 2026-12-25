// Applies each mutant to the copy, runs the tests that reach it, and records which fail.
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { testsFor } from './graph.mjs';
const ROOT = process.env.ROOT, OUT = process.env.OUT ?? 'results', LIST = process.env.LIST ?? 'mutants.json';
mkdirSync(OUT, { recursive: true });
const only = process.argv.slice(2);
const exec = (cmd, args, ms) => new Promise((done) => {
  const child = spawn(cmd, args, { cwd: ROOT, detached: true, stdio: ['ignore', 'pipe', 'pipe'], env: { ...process.env, CI: '1' } });
  let text = ''; child.stdout.on('data', (d) => (text += d)); child.stderr.on('data', (d) => (text += d));
  const timer = setTimeout(() => { text += '\nTIMEOUT'; try { process.kill(-child.pid, 'SIGKILL'); } catch {} }, ms);
  child.on('exit', (code) => { clearTimeout(timer); done({ code, text }); });
});
const read = (file, run, wanted) => {
  if (!existsSync(file)) return { crashed: run.text.slice(-600), failed: [] };
  const json = JSON.parse(readFileSync(file, 'utf8'));
  const failed = []; let passed = 0;
  for (const f of json.testResults) {
    const name = f.name.replace(ROOT + '/', '');
    const bad = f.assertionResults.filter((a) => a.status === 'failed');
    passed += f.assertionResults.filter((a) => a.status === 'passed').length;
    for (const a of bad) failed.push({ file: name, test: a.fullName, message: (a.failureMessages[0] ?? '').slice(0, 300) });
    if (f.status === 'failed' && !bad.length) failed.push({ file: name, test: '(file)', message: (f.message ?? '').slice(0, 300) });
  }
  return { failed, passed, files: wanted };
};
const SKIP = /posters\.test|compile\.test\.gpu|open-roads\.test\.gpu|censer\.test\.gpu|jump-flood\.test\.gpu|figures\.test\.gpu|chest\.test\.gpu|worklets\.test|source-read|contract\.test\.ts|links\.test/;
async function suite(files, gpu, tag, runs) {
  if (!files.length) return { failed: [], passed: 0, files: 0 };
  const file = join(process.cwd(), OUT, `${tag}.${gpu ? 'gpu' : 'unit'}.json`);
  const args = ['vitest', 'run', `--project=${gpu ? '*(gpu)' : '!*(gpu)'}`, '--maxWorkers=3', '--reporter=json', `--outputFile=${file}`, ...files];
  const run = gpu ? await exec('/Users/konradreczko/Projects/TypeGPU/kit-0.3-lab/vt', ['timeout', '400', 'gpu-lock', 'load', 'run', 'lab-tooling', '--', 'npx', ...args], 3_600_000) : await exec('/Users/konradreczko/Projects/TypeGPU/kit-0.3-lab/vt', ['timeout', '240', 'npx', ...args], 3_600_000);
  runs[gpu ? 'gpu' : 'unit'] = run.code;
  const res = read(file, run, files.length); if (existsSync(file)) (await import('node:fs')).unlinkSync(file);
  return res;
}
for (const m of JSON.parse(readFileSync(LIST, 'utf8'))) {
  if (only.length && !only.includes(m.id)) continue;
  const out = join(OUT, `${m.id}.json`); if (existsSync(out)) continue;
  const path = join(ROOT, m.file); const text = readFileSync(path, 'utf8');
  if (m.start !== undefined && text.slice(m.start, m.end) !== m.from) throw new Error('moved ' + m.id);
  const all = (m.tests ?? testsFor(m.file)).filter((t) => !SKIP.test(t));
  const at = Date.now(); const runs = {};
  writeFileSync(path, m.start === undefined ? text : text.slice(0, m.start) + m.to + text.slice(m.end));
  let unit, gpu;
  try { [unit, gpu] = await Promise.all([suite(all.filter((t) => !t.includes('.gpu.')), false, m.id, runs), suite(process.env.UNIT ? [] : all.filter((t) => t.includes('.gpu.')), true, m.id, runs)]); }
  finally { writeFileSync(path, text); }
  writeFileSync(out, JSON.stringify({ ...m, seconds: (Date.now() - at) / 1000, runs, unit, gpu }, null, 1));
  console.log(m.id, m.kind, m.file.replace('packages/typegpu-kit/src/', ''), m.line, 'unit', unit.failed.length, unit.crashed ? 'CRASH' : '', 'gpu', gpu.failed.length, gpu.crashed ? 'CRASH' : '', `${((Date.now() - at) / 1000).toFixed(0)}s`);
}
