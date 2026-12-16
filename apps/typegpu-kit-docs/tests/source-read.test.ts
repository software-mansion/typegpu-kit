import { readdirSync } from 'node:fs';
import ts from 'typescript';
import { describe, expect, it } from 'vitest';
import { examples, type Example } from 'typegpu-kit-examples';
import { renderExample } from '../src/build/markdown.ts';
import { extractContracts, repo } from '../src/contracts/extract.ts';
import { modulesUsedBy } from '../src/contracts/usage.ts';
import { exampleKeys, kitValues, read } from '../src/source/read.ts';

const examplesDir = new URL('../../../packages/typegpu-kit-examples/src/', import.meta.url);

it.each(exampleKeys())('%s reads into a source page', (key) => {
  const source = read(key);
  const linesOf = (file: string) =>
    source.files.find((each) => each.name === file)!.code.split('\n');

  expect(source.files[0]?.name).toBe('scene.ts');
  expect(source.files.map((file) => file.name).toSorted()).toEqual(
    readdirSync(new URL(`${key}/`, examplesDir))
      .filter((name) => name.endsWith('.ts'))
      .toSorted(),
  );

  for (const [id, entry] of Object.entries(source.traced)) {
    if (entry.kind !== 'local') continue;
    expect(linesOf(entry.file)[entry.line - 1], id).toMatch(
      new RegExp(`\\b${entry.name.replace(/\$/g, '\\$')}\\b`),
    );
    for (const captured of Object.values(entry.captures ?? {}).flat()) {
      expect(Object.hasOwn(source.traced, captured), `${id} captures ${captured}`).toBe(true);
    }
  }

  for (const file of source.files) {
    for (const [offset, id] of file.marks) {
      const written = /^[\w$]+/.exec(file.code.slice(offset))?.[0] ?? '';
      const name = source.traced[id]?.name ?? '';
      // Or renamed where it's imported or destructured
      const renamed = new RegExp(`\\b${name}\\s*(as|:)\\s*${written}\\b`).test(file.code);
      expect(written === name || renamed, `${file.name} at ${offset}: ${written} as ${id}`).toBe(
        true,
      );
    }
    let last = 0;
    for (const [from, to] of file.gpu) {
      expect(from).toBeGreaterThan(last);
      expect(to).toBeGreaterThanOrEqual(from);
      expect(
        file.code
          .split('\n')
          .slice(from - 1, to)
          .join('\n'),
      ).toContain("'use gpu'");
      last = to;
    }
  }
});

/** The kit's names for what a file beside the examples imports from it. */
function valuesOf(code: string) {
  const file = `${repo.examples}/imports.test-d.ts`;
  const options: ts.CompilerOptions = {
    module: ts.ModuleKind.ESNext,
    moduleResolution: ts.ModuleResolutionKind.Bundler,
    target: ts.ScriptTarget.ESNext,
    allowImportingTsExtensions: true,
    noEmit: true,
  };
  const host = ts.createCompilerHost(options);
  const { getSourceFile, fileExists } = host;
  host.fileExists = (name) => name === file || fileExists(name);
  host.getSourceFile = (name, ...rest) =>
    name === file
      ? ts.createSourceFile(name, code, ts.ScriptTarget.ESNext, true)
      : getSourceFile(name, ...rest);
  const program = ts.createProgram([file], options, host);
  const checker = program.getTypeChecker();
  return program
    .getSourceFile(file)!
    .statements.filter(ts.isImportDeclaration)
    .flatMap((statement) => kitValues(statement, checker).map((value) => value.name));
}

const exampleOf = (key: string): Example => examples.find((example) => example.key === key)!;

describe('what an example uses of the kit', () => {
  const { contracts } = extractContracts();
  const namespaces = new Set(contracts.map((contract) => contract.namespace));
  const usedBy = (key: string) =>
    modulesUsedBy(contracts, key).map((contract) => contract.namespace);

  it('takes a subpath by its module, an alias by its own name and no types', () => {
    expect(
      valuesOf(`
        import * as video from '@typegpu/kit/video';
        import * as gltf from '@typegpu/kit/gltf';
        import * as p from '@typegpu/kit/poses';
        import { meshes as shapes, caps } from '@typegpu/kit/geometry';
        import { bloom as glow, type Camera, Particle } from '@typegpu/kit';
        import { unfilled, type Inject } from '@typegpu/kit/inject';
        import type * as impostors from '@typegpu/kit/impostors';
        import type { taa } from '@typegpu/kit';
        import { d } from 'typegpu';
      `),
    ).toEqual(['video', 'gltf', 'poses', 'meshes', 'polylines', 'bloom', 'Particle', 'inject']);
  });

  it('agrees with the contracts, which add what the helpers it shares use', () => {
    for (const key of exampleKeys()) {
      const own = read(key).kit.filter((name) => namespaces.has(name));
      expect(
        own.filter((name) => !usedBy(key).includes(name)),
        key,
      ).toEqual([]);
      expect(
        usedBy(key).filter((name) => !own.includes(name) && name !== 'gltf' && name !== 'images'),
        key,
      ).toEqual([]);
    }
  });

  it.each([
    ['ember-mirror', ['video']],
    ['stampede', ['gltf', 'impostors', 'poses']],
    ['fishtank', ['grid', 'meshes']],
  ])('lists every module of %s in its Markdown, subpaths too', (key, specialists) => {
    expect(usedBy(key)).toEqual(expect.arrayContaining(specialists));
    const sections = new Map(contracts.map((each) => [each.id, `kit/${each.namespace}.md`]));
    const text = renderExample(exampleOf(key), read(key), contracts, sections);
    const listed = /Kit modules: (.*)\.$/m.exec(text)![1];
    expect([...listed.matchAll(/\[`(\w+)`\]/g)].map(([, name]) => name)).toEqual(usedBy(key));
  });
});
