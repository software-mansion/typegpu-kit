import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { areas, checkAreas } from '../src/components/site/nav.ts';
import { pagesDir } from '../src/contracts/agents.ts';
import { extractContracts } from '../src/contracts/extract.ts';
import { inlineCodeOf, namespaceMembers, unknownMembers } from './prose.ts';

const extraction = extractContracts();
const { contracts } = extraction;

describe('pages and modules', () => {
  it('name current module exports and handle members in inline code', async () => {
    const namespaces = namespaceMembers(extraction, { allowHandleMembers: true });
    const files = readdirSync(pagesDir, { recursive: true, encoding: 'utf8' })
      // The page on moving to this version names what it removed
      .filter((file) => /\.mdx?$/.test(file) && file !== 'migrating-to-0-3.mdx')
      .toSorted();
    const unknown: string[] = [];
    for (const file of files) {
      for (const { code, line } of await inlineCodeOf(join(pagesDir, file))) {
        for (const ref of unknownMembers(code, namespaces)) unknown.push(`${file}:${line}: ${ref}`);
      }
    }

    expect(unknown, 'Use the current export or give the instance a distinct name').toEqual([]);
  });

  it('place each module once in the index areas', () => {
    const placed = areas.flatMap((area) => area.sections.flatMap((section) => section.modules));
    expect(placed.toSorted()).toEqual(contracts.map((contract) => contract.id).toSorted());
    expect(() => checkAreas(contracts)).not.toThrow();
  });
});

describe('the tutorials', () => {
  const folder = new URL('../src/content/docs/tutorials/', import.meta.url);

  it.each(readdirSync(folder))("%s imports nothing from the docs app's example host", (file) => {
    const text = readFileSync(new URL(file, folder), 'utf8');
    const imports =
      /from '(?:[^']*\/(?:contract|settings|ui|hosts)\.ts|typegpu-kit-examples[^']*)'/g;
    expect(text.match(imports)).toBeNull();
  });
});
