import { ExpressiveCode, ExpressiveCodeTheme } from '@astrojs/starlight/expressive-code';
import { describe, expect, it } from 'vitest';
import { extractFullSnippet, fullSnippetPlugin } from '../src/build/full-snippet.mjs';
import { instrument } from '../src/styles/instrument.mjs';

describe('extractFullSnippet', () => {
  it('returns cleaned full source when hidden setup is runnable code', () => {
    const raw = [
      "import { tgpu } from 'typegpu';",
      "import { targets } from '@typegpu/kit';",
      'const root = await tgpu.init();',
      '// ---cut---',
      'const screen = targets.create(root, { width: 800, height: 600 }, { hdr: targets.HDR });',
    ].join('\n');

    const result = extractFullSnippet(raw);
    expect(result).not.toBeNull();
    expect(result?.lines).toBe(4);
    expect(result?.code).not.toContain('---cut---');
    expect(result?.code).toContain('const root = await tgpu.init();');
    expect(result?.code).toContain('targets.create');
  });

  it('strips cut-start, cut-end, cut-after and @ directives', () => {
    const raw = [
      '// @filename: scene.ts',
      "import { tgpu } from 'typegpu';",
      'export async function createScene() {',
      '  const root = await tgpu.init();',
      '  // ---cut---',
      '  return root;',
      '  // ---cut-after---',
      '}',
    ].join('\n');

    const result = extractFullSnippet(raw);
    expect(result).not.toBeNull();
    expect(result?.code).not.toContain('@filename');
    expect(result?.code).not.toContain('---cut');
    expect(result?.code.endsWith('}')).toBe(true);
  });

  it('skips blocks without cut markers', () => {
    expect(extractFullSnippet("import { tgpu } from 'typegpu';\nconst x = 1;")).toBeNull();
  });

  it('skips blocks whose preamble relies on declare stubs', () => {
    const raw = [
      "import type { TgpuRoot } from 'typegpu';",
      'declare const root: TgpuRoot;',
      '// ---cut---',
      'const x = root;',
    ].join('\n');

    expect(extractFullSnippet(raw)).toBeNull();
  });

  it('skips @errors and @noErrors diagnostic demonstrations', () => {
    const raw = [
      '// @errors: 2345',
      "import { tgpu } from 'typegpu';",
      'const root = await tgpu.init();',
      '// ---cut---',
      'const x = root;',
    ].join('\n');

    expect(extractFullSnippet(raw)).toBeNull();
  });
});

describe('fullSnippetPlugin', () => {
  it('injects a hidden Shiki-highlighted full pre and toggle bar into Expressive Code output', async () => {
    const engine = new ExpressiveCode({
      themes: [new ExpressiveCodeTheme(instrument)],
      plugins: [fullSnippetPlugin({ theme: instrument })],
    });

    const raw = [
      "import { tgpu } from 'typegpu';",
      'const root = await tgpu.init();',
      '// ---cut---',
      'const label = root.device.label;',
    ].join('\n');

    const rendered = await engine.render({
      code: raw,
      language: 'ts',
      meta: 'twoslash',
    });

    const json = JSON.stringify(rendered.renderedGroupAst);
    expect(json).toContain('ec-short');
    expect(json).toContain('ec-full');
    expect(json).toContain('ec-full-btn');
    expect(json).toContain('+ Full snippet (3 lines)');
    expect(json).toContain('dataFullCode');
  });
});
