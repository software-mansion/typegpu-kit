// The dialog's words, printed on it, and the word on the Done button

import { cameras, text, type Font } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { DONE } from './models.ts';
import { DIALOG, onWall } from './stage.ts';

type Vec4 = readonly [number, number, number, number];
const INK: Vec4 = [0.02, 0.028, 0.07, 1];
const FAINT: Vec4 = [0.24, 0.2, 0.15, 1];
const LINES = ['bar', 'title', 'wait', 'percent'] as const;
export type Line = (typeof LINES)[number];

interface Style {
  readonly at: readonly [number, number, number];
  readonly em: number;
  readonly align: 'left' | 'right';
  readonly color: Vec4;
  readonly tracking: number;
}

export interface Layout {
  /** The left and right edge for words, and the height of the dialog's top. */
  readonly left: number;
  readonly right: number;
  readonly top: number;
  /** Stacks the number under the words on a tall screen. */
  readonly tall: boolean;
}

const printed = (position: d.v3f, offset: d.v2f) => {
  'use gpu';
  return cameras.toClip(onWall(position.x + offset.x, position.y + offset.y, position.z));
};

export function createSigns(root: TgpuRoot, sans: Font) {
  const words = text.create(root, sans, { capacity: LINES.length, length: 44, place: printed });

  const tilt = root.createUniform(d.vec2f, d.vec2f(1, 0));
  const pressed = (position: d.v3f, offset: d.v2f) => {
    'use gpu';
    const up = d.vec3f(0, tilt.$.x, tilt.$.y);
    const out = d.vec3f(0, -tilt.$.y, tilt.$.x);
    const hinge = d.vec3f(DONE.x, DONE.y, DONE.z);
    // Printed on both faces: once it lies flat, the back is the one to read
    const face = std.select(d.f32(1), d.f32(-1), tilt.$.x < 0.33);
    return cameras.toClip(
      hinge +
        position +
        up * (DONE.tall + 0.055 - face * 0.02 + offset.y * face) +
        out * (DONE.tall * 0.5 + 0.006) * face +
        d.vec3f(offset.x, 0, 0),
    );
  };
  const done = text.create(root, sans, { capacity: 1, length: 8, place: pressed });
  done.write(0, 'Done', { em: 0.25, baseline: 'middle' });

  const shown: Partial<Record<Line, string>> = {};
  let layout: Layout = { left: -5.4, right: 5.4, top: 4, tall: false };

  const styles = (line: Line): Style => {
    const { left, right, top, tall } = layout;
    const z = 0.004;
    switch (line) {
      case 'bar':
        return {
          at: [left, top - DIALOG.bar / 2, z],
          em: 0.2,
          align: 'left',
          color: FAINT,
          tracking: 0,
        };
      case 'title':
        return {
          at: [left, top - 1.04, z],
          em: tall ? 0.385 : 0.58,
          align: 'left',
          color: INK,
          tracking: -0.02,
        };
      case 'wait':
        return {
          at: [left, top - (tall ? 1.5 : 1.6), z],
          em: tall ? 0.29 : 0.33,
          align: 'left',
          color: FAINT,
          tracking: -0.01,
        };
      case 'percent':
        // Over the beaver, so a close-up keeps both
        return {
          at: [right - (tall ? 0.15 : 0), top - (tall ? 2.75 : 1.42), z],
          em: 1.75,
          align: 'right',
          color: INK,
          tracking: -0.05,
        };
    }
  };

  const print = (line: Line) => {
    const { em, align, tracking } = styles(line);
    words.write(LINES.indexOf(line), shown[line] ?? '', {
      em,
      align,
      tracking,
      baseline: 'middle',
    });
  };

  return {
    drawings: [words.drawing, done.drawing] as const,
    /** Whether the dialog is too narrow for a close-up, which would cut the words off. */
    get narrow() {
      return layout.left > 0.5;
    },

    say(line: Line, value: string) {
      if (shown[line] === value) return;
      shown[line] = value;
      print(line);
    },
    lay(next: Layout) {
      layout = next;
      LINES.forEach((line, k) => {
        const { at, color } = styles(line);
        words.labels.patch({ [k]: { position: at, color } });
        print(line);
      });
    },
    /** Follows the button: its angle, and how lit it is. */
    press(angle: number, lit: number) {
      tilt.write(d.vec2f(Math.cos(angle), Math.sin(angle)));
      const c = 0.2 + lit * 0.8;
      done.labels.patch({ 0: { position: [0, 0, 0], color: [c, c, c, 1] } });
    },
  };
}

export type Signs = ReturnType<typeof createSigns>;
