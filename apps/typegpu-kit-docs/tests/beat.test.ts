import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { fileSoFar, sliceStarter } from '../src/components/viz/beat.ts';
import { convertPage, headingsOf } from '../src/contracts/markdown.ts';

const read = (path: string) => readFileSync(join(import.meta.dirname, '..', path), 'utf8');
const starter = (scene: string) =>
  read(`../../packages/typegpu-create-kit/scenes/${scene}/scene.ts`);

const options = { module: () => '', index: 'modules.md' };
const tour = read('src/content/docs/tutorials/lit-scene-tour.mdx');

/** The Tour's beats, each with its attributes by name and what it holds. */
const beats = [...tour.matchAll(/<Beat\n([\s\S]*?)\n>\n([\s\S]*?)\n<\/Beat>/g)].map(
  ([, tag, prose]) => {
    const props = Object.fromEntries(
      [...tag!.matchAll(/^\s*(\w+)=(?:"([^"]*)"|\{(\d+)\})$/gm)].map(([, key, text, number]) => [
        key!,
        text ?? number!,
      ]),
    );
    return { ...props, prose: prose!.trim() } as Record<
      'n' | 'of' | 'title' | 'scene' | 'from' | 'to' | 'says' | 'prose',
      string
    >;
  },
);

/** Markdown without its links' targets. */
const unlinked = (markdown: string) => markdown.replace(/\]\([^)]*\)/g, ']');

const beatOf = (attributes: string, body = 'Prose.') =>
  `<Beat ${attributes}>\n\n${body}\n\n</Beat>`;

/** Converts `page` when called, for what it throws. */
const converting = (page: string) => () => convertPage('x', page, options);

describe('cutting a starter', () => {
  it('runs to the end of the statement that the last marker starts', () => {
    expect(sliceStarter('lit', 'const pool =', 'const box =')).toBe(
      [
        '  const pool = meshPool.create(root, { capacity: 1 });',
        '  const box = pool.add(meshes.box());',
      ].join('\n'),
    );
    expect(sliceStarter('lit', 'const scene =', 'const scene =')).toMatch(
      /^ {2}const scene = passes\n[\s\S]*\n {4}\.beneath\(light\.inject\(\)\);$/,
    );
    expect(sliceStarter('lit', 'frame(frame: Frame) {', 'frame(frame: Frame) {')).toMatch(
      /scene\.record\(frame, shown\);\n {4}\},$/,
    );
  });

  it('throws on a marker that is missing, ambiguous or out of order, and on an unknown starter', () => {
    expect(() => sliceStarter('lit', 'const fog =', 'const pool =')).toThrow(
      '"const fog =" is on no line of the starter lit/scene.ts',
    );
    expect(() => sliceStarter('lit', 'const pool =', 'things.add(')).toThrow(
      '"things.add(" is on lines 30, 31 of the starter lit/scene.ts',
    );
    expect(() => sliceStarter('lit', '', 'const pool =')).toThrow('"" is on no line');
    expect(() => sliceStarter('lit', 'const pool =', 'const light =')).toThrow(
      '"const light =" comes before "const pool ="',
    );
    expect(() => fileSoFar('lit', 'const fog =')).toThrow('is on no line');
    expect(() => sliceStarter('fog', 'const pool =', 'const box =')).toThrow('scenes/fog/scene.ts');
  });

  it('gives the file from its first line, whole once only brackets are left', () => {
    const lit = starter('lit');
    const part = fileSoFar('lit', 'const light =');

    expect(lit.startsWith(`${part}\n`)).toBe(true);
    expect(part.endsWith(sliceStarter('lit', 'const light =', 'const light ='))).toBe(true);
    expect(fileSoFar('lit', 'return {')).toBe(lit.trimEnd());
  });
});

describe('the lit scene Tour', () => {
  it('has six beats in order', () => {
    expect(beats.map(({ n, of }) => `${n}/${of}`)).toEqual(
      ['1', '2', '3', '4', '5', '6'].map((n) => `${n}/6`),
    );
    expect(beats.map(({ scene }) => scene)).toEqual([
      ...Array.from({ length: 4 }, () => 'lit'),
      ...Array.from({ length: 2 }, () => 'finished'),
    ]);
  });

  it.each(beats)('beat $n cuts at most 20 lines, with at most 90 words', (beat) => {
    const code = sliceStarter(beat.scene, beat.from, beat.to);
    expect(code.trim()).not.toBe('');
    expect(`\n${starter(beat.scene)}`).toContain(`\n${code}\n`);
    expect(code.split('\n').length).toBeLessThanOrEqual(20);

    const words = unlinked(beat.prose).split(/\s+/);
    expect(words.length).toBeLessThanOrEqual(90);
  });

  it('cuts each part without a gap, through the end of its file', () => {
    const cut = (scene: string) =>
      beats
        .filter((beat) => beat.scene === scene)
        .map(({ from, to }) => sliceStarter(scene, from, to))
        .join('\n');

    const lit = starter('lit');
    expect(`${cut('lit')}\n}\n`).toBe(lit.slice(lit.indexOf('export async function')));
    expect(starter('finished')).toContain(cut('finished'));
    const last = beats.at(-1)!;
    expect(fileSoFar(last.scene, last.to)).toBe(starter('finished').trimEnd());
  });

  it('keeps every beat whole in Markdown, in order', () => {
    const { text } = convertPage('tutorials/lit-scene-tour', tour, options);
    const site = headingsOf(tour);
    const exported = headingsOf(text);

    let at = 0;
    for (const { title, says, scene, from, to, prose } of beats) {
      const code = sliceStarter(scene, from, to);
      const head = `### ${title}\n\n${says}\n\n\`\`\`ts title="src/scene.ts"\n${code}\n\`\`\`\n\n`;
      const found = text.indexOf(head, at);
      expect(found, title).toBeGreaterThanOrEqual(0);
      // Links change to files, and nothing else does
      expect(unlinked(text.slice(found + head.length))).toMatch(
        new RegExp(`^${unlinked(prose).replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\n`),
      );
      at = found + head.length;
    }
    for (const [anchor, title] of site) expect(exported.get(anchor)).toBe(title);
    expect(text).not.toMatch(/<\/?(?:Beat|StarterScene)/);
  });
});

describe('a <Beat> in Markdown', () => {
  const whole = 'title="A box" scene="lit" from="const box =" to="const box =" says="One box."';

  it('becomes a heading, what it says, its code and its prose', () => {
    const page = [
      "import Beat from '../../../components/viz/Beat.astro';",
      '',
      '## Part 1',
      '',
      beatOf(`n={1} of={2} ${whole}`, 'Why, at [meshes](/kit/meshes/).\n\n- One\n- Two'),
      '',
      'After.',
    ].join('\n');

    expect(converting(page)().text).toBe(
      [
        '# x',
        '',
        '## Part 1',
        '',
        '### A box',
        '',
        'One box.',
        '',
        '```ts title="src/scene.ts"',
        '  const box = pool.add(meshes.box());',
        '```',
        '',
        'Why, at [meshes](kit/meshes.md).',
        '',
        '- One',
        '- Two',
        '',
        'After.',
        '',
      ].join('\n'),
    );
  });

  it('rejects one without its props, its end or an anchor of its own, and unknown containers', () => {
    expect(converting(beatOf('title="A box" scene="lit"'))).toThrow(
      'needs a scene, from, to and says',
    );
    expect(converting(beatOf(whole.replace('title="A box" ', '')))).toThrow(
      '<Beat> at line 1 needs',
    );
    expect(converting(beatOf(whole.replaceAll('box =', 'fog =')))).toThrow('is on no line');
    expect(converting(`<Beat ${whole}>\nProse.`)).toThrow('<Beat> at line 1 has no end');
    expect(converting(`${beatOf(whole)}\n\n${beatOf(whole)}`)).toThrow('the anchor "a-box"');
    expect(converting(`## A box\n\nText.\n\n${beatOf(whole)}`)).toThrow('shares "a-box"');
    expect(converting('<Beats>\nProse.\n</Beats>')).toThrow('holds content');
  });
});
