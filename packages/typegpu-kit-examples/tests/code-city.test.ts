import { readFileSync } from 'node:fs';
import { expect, it } from 'vitest';
import source from '../src/code-city/source.json' with { type: 'json' };

it('shows the source the city is raised by', () => {
  const file = readFileSync(new URL('../src/code-city/city.ts', import.meta.url), 'utf8');
  expect(source).toEqual(file.trimEnd().split('\n'));
});
