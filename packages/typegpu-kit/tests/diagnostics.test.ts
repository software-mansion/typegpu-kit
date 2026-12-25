import { readdirSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import ts from 'typescript';
import { expect, it } from 'vitest';

const kit = join(dirname(fileURLToPath(import.meta.url)), '..');
const fixtures = join(kit, 'tests/diagnostics');

/** The innermost messages of a diagnostic, which say what is wrong: one per overload tried. */
function reasons(message: string | ts.DiagnosticMessageChain): string[] {
  if (typeof message === 'string') return [message];
  return message.next?.flatMap(reasons) ?? [message.messageText];
}

/** The diagnostics for each fixture, with the innermost reasons. */
function diagnose() {
  const { config } = ts.readConfigFile(join(kit, 'tsconfig.json'), ts.sys.readFile);
  const { options } = ts.parseJsonConfigFileContent(config, ts.sys, kit);
  const files = readdirSync(fixtures)
    .toSorted()
    .map((file) => join(fixtures, file));
  const program = ts.createProgram(files, { ...options, noEmit: true });

  return Object.fromEntries(
    files.map((file) => [
      basename(file),
      ts.getPreEmitDiagnostics(program, program.getSourceFile(file)).map((found) => ({
        line: ts.getLineAndCharacterOfPosition(found.file!, found.start!).line + 1,
        code: found.code,
        message: reasons(found.messageText).join('\n'),
      })),
    ]),
  );
}

it('names the kit constraint at the mistake and contextually types inline hooks', () => {
  const found = diagnose();
  expect(found['bare.ts']).toEqual([]);
  expect(found['hooks.ts'].map(({ line, code }) => [line, code])).toEqual([
    [14, 2339],
    [23, 2339],
    [31, 2339],
  ]);
  const described = found['descriptions.ts'];
  expect(described.map(({ line }) => line)).toEqual([23, 25, 53, 61, 67, 74]);
  for (const [i, words] of [
    "missing the following properties from type 'Attachable<ColorFormat>': view",
    '"depth24plus"',
    "'id' is missing",
    "'uv' does not exist",
    "'v3f' is missing the following properties from type 'v4f'",
    "because property 'color' has conflicting types",
  ].entries()) {
    expect(described[i].message).toContain(words);
  }
  expect(found['rows.ts']).toHaveLength(1);
  expect(found['rows.ts'][0].message).toContain('"Shot"');
  expect(found['rows.ts'][0].message).toContain('"Enemy"');
  for (const [file, key] of [
    ['targets.ts', 'smapled'],
    ['lights.ts', 'extend'],
  ]) {
    expect(found[file]).toHaveLength(2);
    expect(found[file][0].message).toContain(`"${key} is not an option here"`);
  }
  expect(found['inputs.ts']).toHaveLength(11);
  expect(found['inputs.ts'][0].message).toContain('sampled: true');
  expect(found['inputs.ts'][1].message).toContain(
    'Pass a target or { output } instead of a function',
  );
  expect(found['inputs.ts'][2].message).toContain('sampled: true');
  expect(found['inputs.ts'][3].message).toContain(
    'Pass a target or { output } instead of a function',
  );
  expect(found['inputs.ts'][4].message).toContain('sampled: true');
  expect(found['inputs.ts'][5].message).toContain('sampled: true');
  expect(found['inputs.ts'][6].message).toContain('sampled: true');
  expect(found['inputs.ts'][7].message).toContain(
    'Pass a target or { output } instead of a function',
  );
  expect(found['inputs.ts'][8].message).toContain('sampled: true');
  expect(found['inputs.ts'][9].message).toContain('"other"');
  expect(found['inputs.ts'][10].message).toContain('"depth24plus"');
}, 60_000);
