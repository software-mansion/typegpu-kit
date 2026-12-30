import { d, type TgpuRoot } from 'typegpu';
import { BODIES, Body, PLAIN } from './bodies.ts';

// The bodies on the page
export const [TITLE, ANSWER, FIRST, SECOND, BOX, GO, CHIPS, CURSOR] = [0, 1, 2, 3, 4, 5, 6, 10];

/** The part of a body's shrinking in which it only loses height, as the lines in it leave. */
export const LINES = 0.8;

const CLEAR = d.vec4f();
/** How a bumped body springs back. */
const STIFF = 95;
const DAMP = 7;

export interface Thing {
  /** Where it rests and where it is resting now, in pixels, and how far a bump has it off. */
  goal: [number, number];
  rest: [number, number];
  off: [number, number];
  pace: [number, number];
  angle: number;
  spin: number;
  half: [number, number];
  radius: number;
  alpha: number;
  shown: number;
  fill: d.v4f;
  edge: d.v4f;
  lift: number;
  mark: number;
  /** From 0 to 1, how far it has shrunk to the note it holds, and to what. */
  tucked: number;
  tuck: number;
  /** Half the size it shrinks to, in pixels. */
  small: [number, number];
  /** The share of a push it takes. */
  give: number;
  /** How fast it moves to a new place, per second. */
  haste: number;
}

const thing = (): Thing => ({
  goal: [0, 0],
  rest: [0, 0],
  off: [0, 0],
  pace: [0, 0],
  angle: 0,
  spin: 0,
  half: [1, 1],
  radius: 0,
  alpha: 0,
  shown: 0,
  fill: CLEAR,
  edge: CLEAR,
  lift: 0,
  mark: PLAIN,
  tucked: 0,
  tuck: 0,
  small: [0, 0],
  give: 1,
  haste: 9,
});

/** The bodies of the page as things with a weight, which a bump sends off their places. */
export function createThings(root: TgpuRoot) {
  const bodies = root.createUniform(d.arrayOf(Body, BODIES));
  const things = Array.from({ length: BODIES }, thing);
  const staging = Array.from({ length: BODIES }, () => ({
    at: d.vec2f(),
    going: d.vec2f(),
    turn: d.vec2f(1, 0),
    angle: 0,
    shift: d.vec2f(),
    half: d.vec2f(1),
    radius: 0,
    alpha: 0,
    fill: d.vec4f(),
    edge: d.vec4f(),
    lift: 0,
    mark: 0,
  }));

  return {
    bodies,
    things,

    /** Whether a point of the page, in pixels, is on body `index` as it is drawn. */
    covers(index: number, [x, y]: readonly [number, number]) {
      const { at, turn, shift, half, alpha } = staging[index]!;
      const [dx, dy] = [x - at.x, y - at.y];
      const right = turn.x * dx + turn.y * dy - shift.x;
      const down = turn.x * dy - turn.y * dx - shift.y;
      return alpha > 0.5 && Math.abs(right) < half.x && Math.abs(down) < half.y;
    },

    /** Moves the bodies and uploads them, those of the reader's own in the colour `glow`. */
    step(dt: number, glow: d.v4f) {
      const steps = Math.max(1, Math.ceil(dt / 0.009));
      const h = dt / steps;
      const box = things[BOX]!;
      things.forEach((body, i) => {
        const before = [body.rest[0] + body.off[0], body.rest[1] + body.off[1]];
        const ease = 1 - Math.exp(-dt * body.haste);
        for (const n of [0, 1] as const) {
          body.rest[n] += (body.goal[n] - body.rest[n]) * ease;
          for (let k = 0; k < steps; k++) {
            body.pace[n] -= (body.off[n] * STIFF + body.pace[n] * DAMP) * h;
            body.off[n] += body.pace[n] * h;
          }
        }
        for (let k = 0; k < steps; k++) {
          body.spin -= (body.angle * STIFF * 0.8 + body.spin * DAMP * 0.75) * h;
          body.angle += body.spin * h;
        }
        // The button and the caret are parts of the box
        if (i === GO || i === CURSOR) {
          const aside = body.rest[0] - box.rest[0];
          body.off = [box.off[0], box.off[1] + aside * Math.sin(box.angle)];
          body.angle = box.angle;
        }
        body.shown += (body.alpha - body.shown) * (1 - Math.exp(-dt * 9));
        const row = staging[i]!;
        const x = body.rest[0] + body.off[0];
        const y = body.rest[1] + body.off[1];
        row.at.x = x;
        row.at.y = y;
        row.going.x = dt > 0 ? (x - before[0]!) / dt : 0;
        row.going.y = dt > 0 ? (y - before[1]!) / dt : 0;
        row.turn.x = Math.cos(body.angle);
        row.turn.y = Math.sin(body.angle);
        row.angle = body.angle;
        body.tucked += (body.tuck - body.tucked) * (1 - Math.exp(-dt * 8));
        const less = [
          (body.half[0] - body.small[0]) * Math.max(0, (body.tucked - LINES) / (1 - LINES)),
          (body.half[1] - body.small[1]) * Math.min(1, body.tucked / LINES),
        ] as const;
        row.half.x = body.half[0] - less[0];
        row.half.y = body.half[1] - less[1];
        row.shift.x = -less[0];
        row.shift.y = -less[1];
        row.radius = Math.min(body.radius, row.half.y);
        row.alpha = body.shown;
        const own = i === FIRST || i === SECOND || i === GO || i === CURSOR;
        row.fill = own ? glow : body.fill;
        row.edge = body.edge;
        row.lift = body.lift;
        row.mark = body.mark;
      });
      bodies.write(staging);
    },
  };
}
