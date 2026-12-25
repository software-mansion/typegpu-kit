import { readFileSync } from 'node:fs';
import { join, posix } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  exampleFiles,
  exampleLinks,
  pathsOf,
  renderDocs,
  renderPages,
  skillFile,
} from '../src/contracts/agents.ts';
import type { ModuleContract } from '../src/contracts/contract.ts';
import { extractContracts, repoRoot } from '../src/contracts/extract.ts';
import { anchorsOf, convertPage, linksOf } from '../src/contracts/markdown.ts';
import { inlineCodeOf, namespaceMembers, unknownMembers } from './prose.ts';

const extraction = extractContracts();
const { contracts } = extraction;
const site = renderPages(contracts);
const docs = renderDocs(contracts);
const skill = readFileSync(skillFile, 'utf8');

/** The kit's guide and docs/, by path from the kit's root. */
const kit = new Map([
  ['skills/typegpu-kit/SKILL.md', skill],
  ...[...docs.files].map(([path, text]) => [`docs/${path}`, text] as const),
]);
const pages = [...kit.keys()].filter((path) => path.endsWith('.md'));
const kitHas = (path: string) =>
  path.endsWith('/') ? [...kit.keys()].some((each) => each.startsWith(path)) : kit.has(path);

const spans = await inlineCodeOf(skillFile);
const namespaces = namespaceMembers(extraction);
/** How code names a module: its namespace, or the names it exports flat. */
const namesOf = (contract: ModuleContract) =>
  contract.flat
    ? [...contract.factories.map((each) => each.name), ...contract.functions]
    : [contract.namespace];

describe("the kit's guide", () => {
  it('keeps its rules under 8 KB and each line of its index under 256 bytes', () => {
    const body = skill.replace(/^---\n[\s\S]*?\n---\n/, '');
    const index = body.match(/^## Find it before you build it\n[\s\S]*?(?=^## )/m)![0];
    const long = index.split('\n').filter((line) => Buffer.byteLength(line) > 256);

    expect(
      Buffer.byteLength(body.replace(index, '')),
      'Rules are obeyed less as they multiply: move one to its page, or to the index if it routes',
    ).toBeLessThanOrEqual(8 * 1024);
    expect(long, 'An index line names one need: split it').toEqual([]);
  });

  it('and its docs link only to files and headings that are there', () => {
    const broken = pages.flatMap((from) =>
      linksOf(kit.get(from)!)
        .filter((href) => !/^[a-z]+:/.test(href))
        .filter((href) => {
          const [path = '', anchor] = href.split('#');
          const target = path ? posix.normalize(posix.join(posix.dirname(from), path)) : from;
          // A directory: an example, or all of them.
          if (path.endsWith('/')) return !kitHas(target);
          const text = kit.get(target);
          if (text === undefined) return true;
          return anchor !== undefined && !anchorsOf(text).has(anchor);
        })
        .map((href) => `${from}: ${href}`),
    );

    expect(broken).toEqual([]);
    expect(pathsOf(skill).filter((path) => !kitHas(`docs/${path}`))).toEqual([]);
  });

  it('keeps a Markdown file at every published page', () => {
    const published: string[] = JSON.parse(
      readFileSync(join(repoRoot, 'apps/typegpu-kit-docs/src/build/addresses.json'), 'utf8'),
    );
    // Examples, their sources and the map are pages of the site alone
    const gone = published
      .filter((address) => !/#|^\/(examples|source|map)\//.test(address))
      .map((address) => (address === '/' ? 'index.md' : `${address.slice(1, -1)}.md`))
      .filter((path) => !site.files.has(path));

    expect(gone, 'Name where a moved page is in src/build/moved.ts').toEqual([]);
  });

  it('routes every module', () => {
    const named = new Set(spans.flatMap(({ code }) => code.match(/\w+/g) ?? []));
    const unrouted = contracts
      .filter((each) => !namesOf(each).some((name) => named.has(name)))
      .map((each) => each.id);

    expect(unrouted, 'Say what each is for in "Find it before you build it"').toEqual([]);
  });

  it('joins the modules to a shader of the author’s own in all but the starter and character programs', () => {
    const plain = [...docs.files]
      .filter(([path, text]) => path.startsWith('programs/') && !text.includes("'use gpu'"))
      .map(([path]) => path);

    expect(plain.toSorted()).toEqual([
      'programs/character.ts',
      'programs/finished.ts',
      'programs/lit-box.ts',
    ]);
  });

  it('names only members its modules export', () => {
    const unknown = spans.flatMap(({ code }) => unknownMembers(code, namespaces));

    expect(unknown).toEqual([]);
  });

  it('links examples that use every module named before them', () => {
    const files = [...exampleFiles()];
    const sourceOf = (href: string) => {
      return files
        .filter(([each]) => (href.endsWith('/') ? each.startsWith(href) : each === href))
        .map(([, text]) => text)
        .join('\n');
    };
    const stale = exampleLinks(skill).flatMap(({ href, names }) => {
      const modules = names.filter((name) => namespaces.has(name));
      // A module's calls when the sentence names one, otherwise any name it puts in code
      const uses =
        modules.length > 0
          ? modules.map((each) => new RegExp(`\\b${each}\\.`))
          : names.map((each) => new RegExp(`\\b${each}\\b`));
      const source = sourceOf(href);
      return modules.length > 0
        ? uses.filter((use) => !use.test(source)).map((use) => `${href} never calls ${use.source}`)
        : uses.length > 0 && !uses.some((use) => use.test(source))
          ? [`${href} uses none of ${names.join(', ')}`]
          : [];
    });

    expect(stale).toEqual([]);
  });

  it('rejects an unknown component holding content rather than silently dropping prose', () => {
    const pageOpts = { card: () => '', index: 'index.md' };
    expect(() => convertPage('x', '<Callout>\nA rule to keep.\n</Callout>', pageOpts)).toThrow(
      '<Callout> at line 1 holds content',
    );
    expect(convertPage('x', '<Callout />\n\nText.', pageOpts).text).toBe('# x\n\nText.\n');
  });
});
