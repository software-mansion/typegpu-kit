import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  convertSkillHref,
  loadTaskIndex,
  parseTaskIndex,
  splitCode,
} from '../src/components/site/task-index.ts';
import { pagesDir, skillFile } from '../src/contracts/agents.ts';
import { headingsOf } from '../src/contracts/markdown.ts';
import { examples } from 'typegpu-kit-examples';

const groups = loadTaskIndex(skillFile);
const items = groups.flatMap((group) => group.items);
const exampleKeys = new Set(examples.map((example) => example.key));

describe('task index parser', () => {
  it('parses every group and item from SKILL.md cleanly', () => {
    expect(groups.map((group) => group.heading)).toEqual([
      'Start',
      'Look',
      'Things in the scene',
      'Input',
      'Simulation',
      'Running well',
    ]);
    expect(items.length).toBeGreaterThanOrEqual(70);

    for (const group of groups) {
      expect(group.id).toMatch(/^[a-z0-9-]+$/);
      expect(group.items.length).toBeGreaterThan(0);
      for (const item of group.items) {
        expect(item.need.length).toBeGreaterThan(0);
        expect(item.search.length).toBeGreaterThan(0);
        // Every item should offer at least one code span, guide link, or example link
        expect(
          item.modules.length + item.guideLinks.length + item.exampleLinks.length,
        ).toBeGreaterThan(0);
      }
    }
  });

  it('converts every guide link to a real docs page and anchor with no leftover relative paths', () => {
    const guideLinks = items.flatMap((item) => item.guideLinks);
    expect(guideLinks.length).toBeGreaterThan(30);

    for (const { href, label } of guideLinks) {
      expect(label.length).toBeGreaterThan(0);
      expect(href).toMatch(/^\/[a-z0-9/-]*\/(?:#[a-z0-9-]+)?$/);
      expect(href).not.toContain('..');
      expect(href).not.toContain('.md');
      expect(href).not.toContain('.ts');

      const [pathPart, anchor] = href.split('#');
      const slug = pathPart!.replace(/^\/|\/$/g, '');
      const mdxPath = join(pagesDir, `${slug || 'index'}.mdx`);
      expect(existsSync(mdxPath), `Missing docs page for ${href}`).toBe(true);

      if (anchor) {
        const anchors = headingsOf(readFileSync(mdxPath, 'utf8'));
        expect(anchors.has(anchor), `Missing anchor #${anchor} in ${mdxPath}`).toBe(true);
      }
    }
  });

  it('converts every example link to a real /examples/<key>/ route', () => {
    const exampleLinks = items.flatMap((item) => item.exampleLinks);
    expect(exampleLinks.length).toBeGreaterThan(10);

    for (const { href, label } of exampleLinks) {
      expect(label.length).toBeGreaterThan(0);
      expect(href).toMatch(/^\/examples\/[a-z0-9-]+\/$/);
      expect(href).not.toContain('..');
      const key = href.slice('/examples/'.length, -1);
      expect(exampleKeys.has(key), `Unknown example key ${key} from ${href}`).toBe(true);
    }
  });

  it('deduplicates recipe file links against their recipe guide page', () => {
    const finished = groups
      .find((group) => group.heading === 'Look')
      ?.items.find((item) => item.need === 'Many models, finished');
    expect(finished).toBeDefined();
    expect(finished?.guideLinks).toEqual([
      { label: 'the finished look', href: '/recipes/lit-models/' },
    ]);
  });

  it('keeps colons inside inline code spans intact when splitting need from guidance', () => {
    const mrt = groups
      .find((group) => group.heading === 'Things in the scene')
      ?.items.find((item) => item.need.includes('out: pass.out'));
    expect(mrt).toBeDefined();
    expect(mrt?.need).toBe(
      'Native MRT pipelines with `out: pass.out` and `...pass.state`, or `depthTest` with sampled depth',
    );
    expect(mrt?.modules).toEqual(['out: pass.out', '...pass.state', 'depthTest']);
    expect(mrt?.guideLinks).toEqual([{ label: 'passes', href: '/kit/passes/' }]);
  });

  it('maps individual relative href forms and splits inline code spans', () => {
    expect(convertSkillHref('../../docs/kit/ao.md')).toEqual({ kind: 'guide', href: '/kit/ao/' });
    expect(convertSkillHref('../../docs/setup.md#setting-up-a-project')).toEqual({
      kind: 'guide',
      href: '/setup/#setting-up-a-project',
    });
    expect(convertSkillHref('../../docs/examples/fireworks/lake.ts')).toEqual({
      kind: 'example',
      href: '/examples/fireworks/',
    });
    expect(() => convertSkillHref('https://example.com')).toThrow(/Expected a \.\.\/\.\.\/docs\//);

    expect(splitCode('`ao` under an MSAA scene')).toEqual([
      { text: 'ao', code: true },
      { text: ' under an MSAA scene', code: false },
    ]);

    expect(() => parseTaskIndex('# Empty')).toThrow(/Find it before you build it/);
  });
});
