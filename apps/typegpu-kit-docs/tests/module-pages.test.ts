import { readFileSync } from 'node:fs';
import { expect, it } from 'vitest';
import { pageFiles } from '../src/contracts/agents.ts';
import { frontmatterOf } from '../src/contracts/markdown.ts';

it('module pages list their modules inline, as the agents docs read them', () => {
  const block = pageFiles()
    .map(({ id, file }) => ({
      id,
      modules: frontmatterOf(readFileSync(file, 'utf8')).fields.get('modules'),
    }))
    .filter(({ modules }) => modules !== undefined && !/^\[[^\]]+\]$/.test(modules));
  expect(block.map((page) => page.id)).toEqual([]);
});
