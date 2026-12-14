import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { examples } from 'typegpu-kit-examples';
import { describe, expect, it } from 'vitest';
import { withPages } from '../src/components/site/modules.ts';
import type { Page } from '../src/components/site/nav.ts';
import { buildSearchIndex, searchItems } from '../src/components/site/search.ts';
import { loadTaskIndex } from '../src/components/site/task-index.ts';
import { checkedContracts, pagesDir } from '../src/contracts/agents.ts';
import { frontmatterOf, modulesOf } from '../src/contracts/markdown.ts';

function readPages(): Page[] {
  const pages: Page[] = [];
  const walk = (dir: string, prefix = '') => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const full = join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(full, `${prefix}${entry.name}/`);
      } else if (entry.name.endsWith('.mdx') || entry.name.endsWith('.md')) {
        const raw = readFileSync(full, 'utf8');
        const id = `${prefix}${entry.name}`.replace(/\.mdx?$/, '');
        const { fields } = frontmatterOf(raw);
        const mods = modulesOf(raw).map((m) => ({ id: m }));
        pages.push({
          id: id === 'index' ? '' : id,
          title: fields.get('title') ?? id,
          description: fields.get('description'),
          modules: mods.length > 0 ? mods : undefined,
        });
      }
    }
  };
  walk(pagesDir);
  return pages;
}

describe('unified search index', () => {
  const contracts = checkedContracts();
  const pages = readPages();
  const modules = withPages(contracts, pages);
  const tasks = loadTaskIndex();
  const items = buildSearchIndex({ modules, pages, tasks, examples });

  it('ranks exact module and symbol lookups first', () => {
    expect(searchItems(items, 'passes.create')[0]?.title).toBe('passes.create');
    expect(searchItems(items, 'passes.create')[0]?.href).toContain(
      '/kit/passes/#reference-passes-call-create',
    );

    expect(searchItems(items, 'trails.drawOf')[0]?.title).toBe('trails.drawOf');
    expect(searchItems(items, 'ao.from')[0]?.title).toBe('ao.from');
    expect(searchItems(items, 'instances.from')[0]?.title).toBe('instances.from');
    expect(searchItems(items, 'targets.HDR')[0]?.title).toBe('targets.HDR');
  });

  it('finds modules and guides from natural-language tasks', () => {
    const pickHits = searchItems(items, 'click an object');
    expect(pickHits.some((h) => h.href.includes('/kit/picker/'))).toBe(true);

    const howHits = searchItems(items, 'how the kit works');
    expect(howHits[0]?.href).toBe('/concepts/how-the-kit-works/');

    const videoHits = searchItems(items, 'camera feed');
    expect(videoHits.some((h) => h.href.includes('/kit/video/'))).toBe(true);

    const aoHits = searchItems(items, 'ambient occlusion');
    expect(aoHits.some((h) => h.href.includes('/kit/ao/'))).toBe(true);
  });

  it('finds examples by title or module name and deduplicates hrefs', () => {
    const latticeHits = searchItems(items, 'lattice');
    expect(latticeHits.some((h) => h.kind === 'example' && h.href === '/examples/lattice/')).toBe(
      true,
    );

    const hrefs = latticeHits.map((h) => h.href);
    expect(new Set(hrefs).size).toBe(hrefs.length);
  });

  it('returns empty list for blank or unmatched queries', () => {
    expect(searchItems(items, '   ')).toEqual([]);
    expect(searchItems(items, 'definitely-not-a-real-kit-term-xyz')).toEqual([]);
  });
});
