// The editor's words: the code with its line numbers, the files beside it, the tab and the status
// line, each a panel of characters

import { d, type TgpuRoot } from 'typegpu';
import { glyphOf } from './glyphs.ts';
import { GUTTER, type Layout, type Rect } from './layout.ts';
import { KINDS, tokensOf } from './lexer.ts';
import { INK } from './palette.ts';

/** Columns and rows of each panel's characters. The code's come first. */
const PANELS = {
  code: { columns: 72, rows: 96 },
  side: { columns: 20, rows: 16 },
  tab: { columns: 24, rows: 1 },
  foot: { columns: 96, rows: 1 },
};
export const PANEL_COUNT = 4;
type PanelName = keyof typeof PANELS;
const NAMES = Object.keys(PANELS) as PanelName[];

/** Panels on the page, in pixels. */
export const Panel = d.struct({
  /** Left, top, right and bottom of what shows. */
  clip: d.vec4f,
  origin: d.vec2f,
  /** A character's width and a line's height. */
  cell: d.vec2f,
  grid: d.vec2u,
  first: d.u32,
});

const FILES = [
  'audio.ts',
  'beasts.ts',
  'bug.ts',
  'city.ts',
  'flight.ts',
  'glyphs.ts',
  'layout.ts',
  'lexer.ts',
  'matcher.ts',
  'page.ts',
  'scene.ts',
  'towers.ts',
  'world.ts',
];

export function createWords(root: TgpuRoot, source: readonly string[]) {
  const firsts = {} as Record<PanelName, number>;
  let size = 0;
  for (const name of NAMES) {
    firsts[name] = size;
    size += PANELS[name].columns * PANELS[name].rows;
  }
  const data = new Uint32Array(size);
  const characters = root.createReadonly(d.arrayOf(d.u32, size));
  const panels = root.createUniform(d.arrayOf(Panel, PANEL_COUNT));

  const put = (name: PanelName, row: number, column: number, text: string, ink: number) => {
    const { columns } = PANELS[name];
    const from = firsts[name] + row * columns + column;
    const glyphs = Array.from(text.slice(0, Math.max(0, columns - column)), glyphOf);
    data.set(
      glyphs.map((glyph) => glyph | (ink << 8)),
      from,
    );
  };
  const upload = (name: PanelName, row = 0, rows = PANELS[name].rows) => {
    const from = firsts[name] + row * PANELS[name].columns;
    characters.write(data.subarray(from, from + rows * PANELS[name].columns), {
      startOffset: from * 4,
    });
  };

  const setLine = (row: number, line: string) => {
    const from = firsts.code + row * PANELS.code.columns;
    data.fill(0, from + GUTTER, from + PANELS.code.columns);
    for (const { text, kind, column } of tokensOf(line)) {
      put('code', row, GUTTER + column, text, KINDS.indexOf(kind));
    }
  };
  for (const [row, line] of source.entries()) {
    put('code', row, 0, String(row + 1).padStart(GUTTER - 2), INK.dim);
    setLine(row, line);
  }
  put('side', 0, 0, 'PARAPET', INK.dim);
  put('side', 2, 0, 'v code-city', INK.plain);
  for (const [i, name] of FILES.entries()) {
    put('side', 3 + i, 2, name, name === 'city.ts' ? INK.plain : INK.dim);
  }
  put('tab', 0, 0, 'city.ts', INK.plain);
  characters.write(data);

  let status = '';
  return {
    characters,
    panels,

    /** Rewrites a line of the code. */
    setLine(row: number, line: string) {
      setLine(row, line);
      upload('code', row, 1);
    },

    /** Says in the status line how many problems there are, where the caret is, and the score. */
    say(problems: number, row: number, column: number, squashed: number) {
      const found = `${problems} problem${problems === 1 ? '' : 's'}`;
      const said = `${found}   Ln ${row + 1}, Col ${column + 1}   ${source.length} streets   ${squashed} squashed`;
      if (said === status) return;
      status = said;
      put('foot', 0, 0, said.padEnd(PANELS.foot.columns), INK.dim);
      put('foot', 0, 0, found, problems > 0 ? INK.alarm : INK.right);
      upload('foot');
    },

    /**
     * Writes where the panels are, with the code scrolled down by `scroll` lines, and returns where its first
     * column is and where its first line would be unscrolled.
     */
    write(layout: Layout, scroll: number) {
      const { unit, advance, line } = layout;
      const small = advance * 0.87;
      const panel = (name: PanelName, clip: Rect, x: number, y: number, width: number) => ({
        clip: d.vec4f(...clip),
        origin: d.vec2f(x, y),
        cell: d.vec2f(width, line),
        grid: d.vec2u(PANELS[name].columns, PANELS[name].rows),
        first: firsts[name],
      });
      const { side, code, bar, foot } = layout;
      const barY = (bar[1] + bar[3] - line) / 2;
      panels.write([
        panel('code', code, code[0] + 4 * unit, code[1] + 10 * unit - scroll * line, advance),
        panel('side', side, side[0] + 14 * unit, side[1] + 10 * unit, small),
        panel('tab', bar, code[0] + 14 * unit, barY, small),
        panel('foot', foot, foot[0] + 14 * unit, (foot[1] + foot[3] - line) / 2, small * 0.95),
      ]);
      return { x: code[0] + 4 * unit + GUTTER * advance, y: code[1] + 10 * unit };
    },
  };
}

export type Words = ReturnType<typeof createWords>;
