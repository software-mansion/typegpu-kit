import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { extractContracts, repo, type Workspace } from '../src/contracts/extract.ts';

const fixture = fileURLToPath(new URL('fixtures/contracts/', import.meta.url));

/** A small package, each export an edge case of the extractor. */
const workspace: Workspace = {
  package: join(fixture, 'package'),
  examples: join(fixture, 'examples'),
  tsconfig: repo.tsconfig,
  skipped: ['./dev'],
  vendored: ['./vendored'],
  overrides: {
    modules: {
      'fixture/shapes': { summary: 'Shapes.', helpers: ['combine', 'missing'] },
    },
  },
};

const { contracts, usage, issues } = extractContracts(workspace);
const byId = (id: string) => contracts.find((contract) => contract.id === id)!;

describe('the contracts extractor', () => {
  it('finds a module per namespace, flat root export and subpath, but not in skipped ones', () => {
    expect(contracts.map((contract) => [contract.id, contract.specifier, !!contract.flat])).toEqual(
      [
        ['fixture/spinner', '@kit-fixtures/fixture', false],
        ['fixture/wait', '@kit-fixtures/fixture', true],
        ['fixture/shade', '@kit-fixtures/fixture/shade', false],
        ['fixture/tool', '@kit-fixtures/fixture/tool', true],
        ['fixture/shapes', '@kit-fixtures/fixture/vendored', false],
      ],
    );
  });

  it('infers a kind from the code, and takes one from @kind', () => {
    expect(contracts.map((contract) => contract.kind)).toEqual([
      'module',
      'cpu',
      'shader',
      'tool',
      'cpu',
    ]);
    expect(byId('fixture/tool').platform).toBe('web');
  });

  it('counts the modules an example uses: by value, through a namespace, re-exported, imported late, through a shared file or by the @uses of the names it imports', () => {
    expect(usage).toEqual({
      five: ['fixture/shapes', 'fixture/wait'],
      four: ['fixture/spinner'],
      one: ['fixture/spinner', 'fixture/tool'],
      two: ['fixture/shade', 'fixture/wait'],
    });
    expect(byId('fixture/spinner').usedBy).toEqual(['four', 'one']);
  });

  it('reports what it cannot place, and tags where the docs never read them', () => {
    expect(issues.toSorted()).toEqual(
      [
        "A shared file's @uses names fixture/ghost, which is no module.",
        "@kit-fixtures/fixture/vendored: exports loose at its root, which no module covers; gather them into one in its overrides' flat.",
        'fixture/spinner: exports registry, which is no factory, GPU function, accessor, output, schema, constant or helper; mark it @hidden or teach the contracts its kind.',
        "fixture/shapes: its overrides list missing as a helper, a function it doesn't export.",
        'fixture/shade: 2 blocks carry @module; give it one.',
        "src/stray.ts:1: @module in a file that is no module's.",
        'Options.turned (apps/typegpu-kit-docs/tests/fixtures/contracts/package/src/spinner.ts:22) takes a function: tag where it runs, @gpu in a shader or @cpu on the CPU.',
        "src/stray.ts:7: @owns outside a module's block or a factory's JSDoc, where the docs never read it.",
      ].toSorted(),
    );
  });
});
