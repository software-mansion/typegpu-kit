// Places the solids of a picture the way a canvas draws: move and turn the pen, then draw

import type { Form, FormName } from './forms.ts';

/** Floats per part: three axes, each with a value beside it, then the place and the sheet. */
const FLOATS = 16;
/** Where a frame keeps its scale, after its axes and its place. */
const SCALE = 12;

/**
 * How a part is inked: shaded, in one flat tone, as the stage it all stands on, or `light`, shaded
 * but too light to throw a shadow, which `red` is too, in the pen's ink.
 */
export const LOOKS = { shaded: 0, flat: 1, stage: 2, light: 3, red: 4 } as const;

export interface Ink {
  /** How light it is, from 0 for ink to 1 for paper, or a little over to stay clear of dots. */
  readonly tone?: number;
  readonly look?: keyof typeof LOOKS;
}

/** A run of parts of one form in the instance buffer. */
export interface Run {
  readonly form: Form;
  first: number;
  count: number;
}

export type Pen = ReturnType<typeof createPen>['pen'];

/** Collects parts, up to `capacity`, and sorts them into one run per form. */
export function createPen(forms: Record<FormName, Form>, capacity: number) {
  const names = Object.keys(forms) as FormName[];
  const kept = new Float64Array(SCALE + 1);
  const parts = new Float32Array(capacity * FLOATS);
  const formOf = new Uint8Array(capacity);
  const sorted = new Float32Array(capacity * FLOATS);
  let count = 0;
  let sheet = 0;
  /** Columns x, y, z and place of the pen's frame. */
  let frame = new Float64Array(SCALE + 1);
  const stack: Float64Array[] = [];
  let depth = 0;

  const turn = (a: number, b: number, angle: number) => {
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    for (let k = 0; k < 3; k++) {
      const p = frame[a * 3 + k]!;
      const q = frame[b * 3 + k]!;
      frame[a * 3 + k] = p * c + q * s;
      frame[b * 3 + k] = q * c - p * s;
    }
  };

  const pen = {
    /** Starts over on a sheet. */
    begin(on: number) {
      sheet = on;
      depth = 0;
      frame.fill(0);
      frame[0] = frame[4] = frame[8] = frame[SCALE] = 1;
    },

    /** Runs `draw` and puts the pen back where it was. */
    apart(draw: () => void) {
      stack[depth] ??= new Float64Array(SCALE + 1);
      stack[depth]!.set(frame);
      depth++;
      draw();
      depth--;
      frame.set(stack[depth]!);
    },

    move(x: number, y: number, z: number) {
      for (let k = 0; k < 3; k++) {
        frame[9 + k]! += frame[k]! * x + frame[3 + k]! * y + frame[6 + k]! * z;
      }
      return pen;
    },

    /** Turns about x, y or z, in radians. */
    pitch(angle: number) {
      turn(1, 2, angle);
      return pen;
    },
    yaw(angle: number) {
      turn(2, 0, angle);
      return pen;
    },
    roll(angle: number) {
      turn(0, 1, angle);
      return pen;
    },

    /** Scales what is drawn next, whose dots grow with it instead of sliding. */
    scale(by: number) {
      for (let k = 0; k < 9; k++) frame[k]! *= by;
      frame[SCALE]! *= by;
      return pen;
    },

    /** Draws a form here at a size along each axis. */
    draw(form: FormName, x: number, y: number, z: number, ink: Ink = {}) {
      if (count === capacity) return pen;
      const { tone = 0.9, look = 'shaded' } = ink;
      const o = count * FLOATS;
      for (let k = 0; k < 3; k++) {
        parts[o + k] = frame[k]! * x;
        parts[o + 4 + k] = frame[3 + k]! * y;
        parts[o + 8 + k] = frame[6 + k]! * z;
        parts[o + 12 + k] = frame[9 + k]!;
      }
      parts[o + 3] = tone;
      parts[o + 7] = LOOKS[look];
      parts[o + 11] = 1 / Math.max(frame[SCALE]!, 1e-3);
      parts[o + 15] = sheet;
      formOf[count] = names.indexOf(form);
      count++;
      return pen;
    },

    ball: (r: number, ink?: Ink) => pen.draw('ball', r, r, r, ink),

    /** Draws a bar from the pen to a point, and leaves the pen there. Balls round its ends. */
    limb(x: number, y: number, z: number, from: number, to: number, ink?: Ink) {
      const length = Math.hypot(x, y, z);
      pen.ball(from, ink);
      if (length > 1e-5) {
        kept.set(frame);
        // The new y axis runs along the limb; x stays level
        const dy = [x / length, y / length, z / length];
        const side = Math.hypot(dy[2]!, dy[1]!) || 1;
        const dx = Math.abs(dy[0]!) > 0.999 ? [0, 1, 0] : [0, dy[2]! / side, -dy[1]! / side];
        // z = x × y
        const dz = [
          dx[1]! * dy[2]! - dx[2]! * dy[1]!,
          dx[2]! * dy[0]! - dx[0]! * dy[2]!,
          dx[0]! * dy[1]! - dx[1]! * dy[0]!,
        ];
        const world = (v: number[], k: number) =>
          kept[k]! * v[0]! + kept[3 + k]! * v[1]! + kept[6 + k]! * v[2]!;
        for (let k = 0; k < 3; k++) {
          frame[k] = world(dx, k);
          frame[3 + k] = world(dy, k);
          frame[6 + k] = world(dz, k);
        }
        const r = (from + to) / 2;
        pen.draw('rod', r, length, r, ink);
        frame.set(kept);
        pen.move(x, y, z);
      }
      return pen.ball(to, ink);
    },
  };

  const runs = names.map((name): Run => ({ form: forms[name], first: 0, count: 0 }));

  return {
    pen,

    /** Forgets every part. */
    clear() {
      count = 0;
    },

    /** How many parts there are. */
    get count() {
      return count;
    },

    /**
     * Sorts the parts from `start` on by form into `sorted`, and sets the run of each form.
     */
    sort(start: number, into: Run[]) {
      let at = start;
      names.forEach((_, form) => {
        into[form]!.first = at;
        for (let k = start; k < count; k++) {
          if (formOf[k] !== form) continue;
          sorted.set(parts.subarray(k * FLOATS, (k + 1) * FLOATS), at * FLOATS);
          at++;
        }
        into[form]!.count = at - into[form]!.first;
      });
    },

    runs: () => runs.map((run) => ({ ...run })),
    sorted,
  };
}
