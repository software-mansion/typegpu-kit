// The stones: their shapes on the GPU, and how they drift along their rays, fly to a new time and
// follow the hand

import { cameras, clock, passes } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { quatn } from 'wgpu-matrix';
import { PIECES, STONES, type Piece } from './digits.ts';
import { shareOf, type Form, type Reach } from './forms.ts';
import type { Look } from './light.ts';
import { carve, CORNERS, middleOf, randomFrom, TRIANGLES, type Vec3 } from './stones.ts';

/** A stone's place this frame, written from the CPU. */
const Motion = d.struct({
  /** Its middle in the world. */
  center: d.vec3f,
  /** Its size against the one it was cut at. */
  scale: d.f32,
  turn: d.vec4f,
  /** From 0 for the shape it leaves to 1 for the one it takes. */
  shape: d.f32,
  /** 1 while a hand holds it. */
  held: d.f32,
  /** The share of light it reflects. */
  tone: d.f32,
});
const FLOATS = d.sizeOf(Motion) / 4;

/** Seconds a stone flies, and until the last one has started. */
const FLIGHT = 0.7;
const SPREAD = 0.5;
/** Every flight is over this many seconds after it began. */
export const SETTLE = FLIGHT + SPREAD;
/** How high a flying stone swings off its straight way, in world units. */
const ARC = 0.8;
/** How far a drifting stone goes along its ray, as a share of its distance from the sun. */
const DRIFT = 0.23;
/** Width of the line round a stone, in pixels of a picture 800 high. */
const LINE = 1.5;

interface Stone {
  readonly from: number[];
  readonly to: number[];
  readonly center: number[];
  /** Middle of its piece across the wall, from -1 at the left of the time to 1. */
  across: number;
  delay: number;
  readonly axis: readonly [number, number, number];
  readonly turns: number;
  landed: boolean;
  /** Longest way from its middle to a corner. */
  radius: number;
  readonly pull: clock.VectorSpring<number[]>;
  readonly tone: number;
  size: number;
}

type Print = (world: d.v3f, normal: d.v3f, uv: d.v2f, tone: number, inHand: number) => d.v4f;

const Vertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  uv: d.vec2f,
  tone: d.f32,
  held: d.f32,
});

const turned = (q: d.v4f, v: d.v3f) => {
  'use gpu';
  const t = 2 * std.cross(q.xyz, v);
  return v + q.w * t + std.cross(q.xyz, t);
};

const smooth = (t: number) => t * t * (3 - 2 * t);
/** Eases to 1, going a little past it before it rests. */
const settle = (t: number) => 1 + 2.2 * (t - 1) ** 3 + 1.2 * (t - 1) ** 2;

export function createSculpture(
  root: TgpuRoot,
  look: { readonly $: d.Infer<typeof Look> },
  print: Print,
  onLand: (stone: number) => void,
) {
  const corners = root.createReadonly(d.arrayOf(d.vec4f, STONES * CORNERS * 2));
  const motions = root.createReadonly(d.arrayOf(Motion, STONES));
  const triangles = tgpu.const(d.arrayOf(d.u32, TRIANGLES.length), [...TRIANGLES]);

  const shapes = new Float32Array(STONES * CORNERS * 8);
  const rows = new Float32Array(STONES * FLOATS);
  const random = randomFrom(3);
  const stones = Array.from({ length: STONES }, (): Stone => {
    const axis = [random() - 0.5, random() - 0.5, random() - 0.5];
    const length = Math.hypot(...axis);
    return {
      from: [0, 0, 0],
      to: [0, 0, 0],
      center: [0, 0, 0],
      across: 0,
      delay: 0,
      axis: [axis[0]! / length, axis[1]! / length, axis[2]! / length],
      turns: random() < 0.5 ? -1 : 1,
      landed: true,
      radius: 0,
      pull: clock.spring({ value: [0, 0, 0], stiffness: 260, damping: 17 }),
      tone: 0.42 + 0.26 * random(),
      size: 1,
    };
  });

  /** Seconds since the stones took off. */
  let flown = SETTLE;
  let sun: Vec3 = [0, 0, 1];
  let form: Form = 'ribbon';
  let held: number | undefined;
  const pulled = [0, 0, 0];
  const rest = [0, 0, 0];
  const turn = quatn.identity();

  const blendOf = (stone: Stone) => Math.min(Math.max((flown - stone.delay) / FLIGHT, 0), 1);

  const corner = (stone: number, triangle: number) => {
    'use gpu';
    const at = stone * CORNERS * 2 + triangles.$[triangle];
    return std.mix(corners.$[at].xyz, corners.$[at + CORNERS].xyz, motions.$[stone].shape);
  };

  const drawing = passes.drawing({
    label: 'stones',
    Vertex,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const motion = motions.$[instanceIndex];
      const first = vertexIndex - (vertexIndex % 3);
      const a = corner(instanceIndex, first);
      const b = corner(instanceIndex, first + 1);
      const c = corner(instanceIndex, first + 2);
      const point = corner(instanceIndex, vertexIndex);
      const normal = std.normalize(std.cross(b - a, c - a) + d.vec3f(0, 0, 1e-9));
      // The dots lie in the facet's own plane, on the stone as it was cut
      const aside = std.normalize(
        std.cross(normal, std.select(d.vec3f(0, 1, 0), d.vec3f(1, 0, 0), std.abs(normal.y) > 0.9)),
      );
      const world = motion.center + turned(motion.turn, point) * motion.scale;
      return Vertex({
        position: cameras.toClip(world),
        world,
        normal: turned(motion.turn, normal),
        uv: d.vec2f(std.dot(point, aside), std.dot(point, std.cross(normal, aside))),
        tone: motion.tone,
        held: motion.held,
      });
    },
    pixelOf: (at) => {
      'use gpu';
      return print(at.world, at.normal, at.uv, at.tone, at.held);
    },
    interpolate: { normal: 'flat', tone: 'flat', held: 'flat' },
    draw: (pass) => pass.draw(TRIANGLES.length, STONES),
  });

  /** An ink line round each stone: the same stone, swollen, seen from inside. */
  const Line = d.struct({ position: d.vec4f, held: d.f32 });
  const outline = passes.drawing({
    label: 'stone outlines',
    Vertex: Line,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const motion = motions.$[instanceIndex];
      const point = corner(instanceIndex, vertexIndex);
      const away = turned(motion.turn, point);
      const world = motion.center + away * motion.scale;
      const clip = cameras.toClip(world);
      const out = cameras.toClip(world + std.normalize(away + d.vec3f(0, 1e-6, 0)) * 0.01);
      const size = passes.viewport.$.size;
      const step = (out.xy / out.w - clip.xy / clip.w) * size;
      const push = ((step / std.max(std.length(step), 1e-6)) * ((LINE * size.y) / 400)) / size;
      return Line({
        position: d.vec4f(clip.xy + push * clip.w, clip.z, clip.w),
        held: motion.held,
      });
    },
    pixelOf: (at) => {
      'use gpu';
      return d.vec4f(std.mix(look.$.ink, look.$.accent, at.held), 1);
    },
    interpolate: { held: 'flat' },
    primitive: { cullMode: 'front' },
    draw: (pass) => pass.draw(TRIANGLES.length, STONES),
  });

  /** The stones as the sun sees them, marking the one in hand. */
  const Cast = d.struct({ position: d.vec4f, held: d.f32 });
  const casting = passes.drawing({
    label: 'casting stones',
    Vertex: Cast,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const motion = motions.$[instanceIndex];
      const point = corner(instanceIndex, vertexIndex);
      return Cast({
        position: cameras.toClip(motion.center + turned(motion.turn, point) * motion.scale),
        held: motion.held,
      });
    },
    pixelOf: (at) => {
      'use gpu';
      return d.vec4f(at.held, 0, 0, 1);
    },
    draw: (pass) => pass.draw(TRIANGLES.length, STONES),
  });

  return {
    drawing,
    outline,
    casting,

    get flying() {
      return flown < SETTLE;
    },

    /**
     * Cuts the stones of `pieces` for a sun at `home` and sends every stone to its new place.
     * `at` is the middle, half-width and half-height of the time on the wall.
     */
    build(
      pieces: readonly Piece[],
      options: {
        readonly home: Vec3;
        readonly at: readonly [x: number, y: number, wide: number, high: number];
        readonly reach: Reach;
        readonly form: Form;
        readonly seed: number;
        /** Stands the stones in place at once. */
        readonly now?: boolean;
      },
    ) {
      const next = randomFrom(options.seed);
      sun = options.home;
      form = options.form;
      const [mx, my, wide, high] = options.at;
      stones.forEach((stone, i) => {
        // What shows now is what the stone leaves
        const shape = smooth(blendOf(stone));
        const at = i * CORNERS * 8;
        const between = CORNERS * 4;
        for (let k = 0; k < between; k++) {
          const from = shapes[at + k]!;
          shapes[at + k] = from + (shapes[at + between + k]! - from) * shape;
        }
        stone.center.forEach((value, k) => (stone.from[k] = value));
      });

      // Within a digit, stones trade pieces
      const order = Array.from({ length: STONES }, (_, i) => i);
      for (let i = STONES - 3; i > 0; i--) {
        const first = i - (i % PIECES);
        const j = first + Math.floor(next() * (i - first + 1));
        [order[i], order[j]] = [order[j]!, order[i]!];
      }

      stones.forEach((stone, i) => {
        const slot = order[i]!;
        const piece = pieces[slot]!;
        const [x, y] = middleOf(piece);
        // Neighbouring pieces keep three steps or more apart along the light
        const step =
          slot < 4 * PIECES ? ((slot % PIECES) * 3 + Math.floor(slot / PIECES) * 4) % PIECES : 5;
        const share = shareOf(
          options.form,
          options.reach,
          (x - mx) / wide,
          (y - my) / high,
          (step * 2) / (PIECES - 1) - 1,
        );
        const at = i * CORNERS * 8 + CORNERS * 4;
        const center = carve(piece, sun, share, next, shapes, at, slot >= 4 * PIECES);
        center.forEach((value, k) => (stone.to[k] = value));
        stone.across = (x - mx) / wide;
        stone.delay = SPREAD * (0.75 * (stone.across * 0.5 + 0.5) + 0.25 * next());
        stone.landed = false;
        stone.radius = 0;
        for (let k = 0; k < CORNERS; k++) {
          const o = at + k * 4;
          stone.radius = Math.max(
            stone.radius,
            Math.hypot(shapes[o]!, shapes[o + 1]!, shapes[o + 2]!),
          );
        }
      });
      corners.write(shapes);
      flown = options.now ? SETTLE : 0;
      if (options.now) for (const stone of stones) stone.landed = true;
    },

    /** The stone a ray meets first, if any. */
    pick(ray: cameras.CpuRay<ArrayLike<number>>): number | undefined {
      let best: number | undefined;
      let nearest = Infinity;
      stones.forEach((stone, i) => {
        const o = [0, 1, 2].map((k) => stone.center[k]! - ray.origin[k]!);
        const along = o.reduce((sum, value, k) => sum + value * ray.direction[k]!, 0);
        const off = Math.sqrt(Math.max(o.reduce((sum, v) => sum + v * v, 0) - along * along, 0));
        if (off < stone.radius * stone.size * 0.85 && along < nearest) {
          best = i;
          nearest = along;
        }
      });
      return best;
    },

    /** Takes a stone in hand, or lets go of it. */
    hold(stone: number | undefined) {
      held = stone;
      pulled.fill(0);
    },

    /** Where the stone in hand is without the pull, for the hand to measure from. */
    centerOf: (stone: number): Vec3 => {
      const { center } = stones[stone]!;
      return [center[0]!, center[1]!, center[2]!];
    },

    /** Pulls the stone in hand this far from its place. */
    pull(x: number, y: number, z: number) {
      pulled[0] = x;
      pulled[1] = y;
      pulled[2] = z;
    },

    /** Moves the stones on by `dt`. `drift` scales how far they slide along their rays. */
    update(dt: number, time: number, drift: number) {
      flown = Math.min(flown + dt, SETTLE + 1);
      stones.forEach((stone, i) => {
        const t = blendOf(stone);
        const way = settle(t);
        const lift = Math.sin(Math.PI * smooth(t)) * ARC;
        if (t >= 0.86 && !stone.landed) {
          stone.landed = true;
          onLand(i);
        }
        // Sliding along its ray, a stone grows as it leaves the sun, and its shadow stays
        const wave =
          Math.sin(time * 1.15 - stone.across * 2.4) + 0.5 * Math.sin(time * 1.9 + i * 2.4);
        const slide = 1 + DRIFT * drift * (wave / 1.5) * (form === 'knot' ? 0.6 : 1);
        stone.size = slide;
        stone.pull.step(held === i ? pulled : rest, dt);
        for (let k = 0; k < 3; k++) {
          const straight = stone.from[k]! + (stone.to[k]! - stone.from[k]!) * way;
          const placed = straight + stone.axis[k]! * lift;
          stone.center[k] = placed;
          rows[i * FLOATS + k] = sun[k]! + (placed - sun[k]!) * slide + stone.pull.value[k]!;
        }
        // The colon's round stones click on by an eighth of a turn each second
        const colon = i >= 4 * PIECES;
        const second = Math.floor(time) + settle(Math.min((time % 1) / 0.22, 1));
        const spin = (1 - way) * stone.turns * Math.PI * 2;
        if (colon && t >= 1) {
          quatn.fromAxisAngle([0, 0, 1], (second * Math.PI) / 4, turn);
        } else {
          quatn.fromAxisAngle([...stone.axis], spin, turn);
        }
        const o = i * FLOATS;
        rows[o + 3] = slide;
        rows.set(turn, o + 4);
        rows[o + 8] = smooth(t);
        rows[o + 9] = held === i ? 1 : 0;
        rows[o + 10] = stone.tone;
      });
      motions.buffer.write(rows.buffer);
    },
  };
}
