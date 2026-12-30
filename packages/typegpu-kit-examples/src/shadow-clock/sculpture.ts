// The stones: their shapes on the GPU, and how they drift along their rays, fly to a new time and
// follow the hand

import { cameras, clock, passes } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { quatn, vec3n } from 'wgpu-matrix';
import { PIECES, STONES, type Piece } from './digits.ts';
import { DRIFT } from './layout.ts';
import type { Look, Print } from './light.ts';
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

/** Seconds a stone is on its way, and until the last one has started. */
const MOVES = {
  /** Tumbles through the air to a new piece of the time. */
  fly: { takes: 0.7, spread: 0.5 },
  /** Slides along its ray, so the shadow never stirs. */
  slide: { takes: 0.85, spread: 0.25 },
} as const;
type Move = keyof typeof MOVES;
/** How high a flying stone swings off its straight way, in world units. */
const ARC = 0.8;
/** How far all stones hop along their rays on each second, and as the sun drops home. */
const HOP = 0.035;
const JOLT = 0.09;
/** How much farther than its size a stone can be taken, for fingers, in world units. */
const SLACK = 0.07;
/** Farthest from its place that a stone let go still counts as in hand, in world units. */
const BACK = 0.04;
/** Width of the line round a stone, in pixels of a picture 800 high. */
const LINE = 1.5;

interface Stone {
  readonly from: number[];
  readonly to: number[];
  /** Where it is, before it drifts. */
  readonly center: number[];
  /** Where it is drawn. */
  readonly drawn: [x: number, y: number, z: number];
  /** Its piece of the time. */
  slot: number;
  /** Length of its piece on the wall, in world units. */
  long: number;
  /** Middle of its piece across the wall, from -1 at the left of the time to 1. */
  across: number;
  delay: number;
  readonly axis: [number, number, number];
  readonly turns: number;
  landed: boolean;
  /** Whether it is in hand, or on its way back. */
  taken: boolean;
  /** Longest way from its middle to a corner. */
  radius: number;
  readonly pull: clock.VectorSpring<number[]>;
  readonly tone: number;
  size: number;
}

const Vertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  uv: d.vec2f,
  tone: d.f32,
  held: d.f32,
});

const Line = d.struct({ position: d.vec4f });
const Cast = d.struct({ position: d.vec4f, held: d.f32 });

const turned = (q: d.v4f, v: d.v3f) => {
  'use gpu';
  const t = 2 * std.cross(q.xyz, v);
  return v + q.w * t + std.cross(q.xyz, t);
};

/** A knock that rings out in half a second, from its start at 0. */
const knock = (t: number) => Math.exp(-t * 9) * Math.sin(t * 24);
const UPRIGHT = [0, 0, 1];

/** The colon's stones turn about the light, and never trade pieces. */
const isRound = (stone: Stone) => stone.slot >= 4 * PIECES;

/** Rates a stone of the first digit by its length and how far left it casts. */
const outsideOf = ({ slot, long, across }: Stone) => (slot < PIECES ? long - across : -Infinity);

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
  const stones = Array.from({ length: STONES }, (_, slot): Stone => {
    const axis = [random() - 0.5, random() - 0.5, random() - 0.5];
    const length = Math.hypot(...axis);
    return {
      from: [0, 0, 0],
      to: [0, 0, 0],
      center: [0, 0, 0],
      drawn: [0, 0, 0],
      slot,
      long: 0,
      across: 0,
      delay: 0,
      axis: [axis[0]! / length, axis[1]! / length, axis[2]! / length],
      turns: random() < 0.5 ? -1 : 1,
      landed: true,
      taken: false,
      radius: 0,
      pull: clock.spring({ value: [0, 0, 0], stiffness: 260, damping: 17 }),
      tone: 0.38 + 0.27 * random(),
      size: 1,
    };
  });

  /** Seconds since the stones took off. */
  let flown = Infinity;
  let move: Move = 'fly';
  let sun: Vec3 = [0, 0, 1];
  /** Seconds since the sun dropped home. */
  let jolted = 1;
  let held: number | undefined;
  /** Where the hand wants the middle of its stone. */
  const wanted = [0, 0, 0];
  const pulled = [0, 0, 0];
  const rest = [0, 0, 0];
  const turn = quatn.identity();
  const bend = quatn.identity();
  /** Directions from the sun to a stone in its place, and where the hand has it. */
  const straight = [0, 0, 0];
  const bent = [0, 0, 0];

  const blendOf = (stone: Stone) =>
    Math.min(Math.max((flown - stone.delay) / MOVES[move].takes, 0), 1);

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
      const slant = -1 / std.max(1 + normal.z, 1e-3);
      const aside = d.vec3f(
        1 + normal.x * normal.x * slant,
        normal.x * normal.y * slant,
        -normal.x,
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
      return Line({ position: d.vec4f(clip.xy + push * clip.w, clip.z, clip.w) });
    },
    pixelOf: () => {
      'use gpu';
      return d.vec4f(look.$.ink, 1);
    },
    primitive: { cullMode: 'front' },
    draw: (pass) => pass.draw(TRIANGLES.length, STONES),
  });

  /** The stones as the sun sees them, marking the one in hand. */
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

    /**
     * Cuts the stones of `pieces` for a sun at `home`, each at its share of the way to the wall, and
     * moves every stone to its new place.
     */
    build(
      pieces: readonly Piece[],
      shares: readonly number[],
      options: {
        readonly home: Vec3;
        /** Middle of the time across the wall, and half its width. */
        readonly across: readonly [middle: number, half: number];
        readonly seed: number;
        /** How they get there. A slide keeps each stone's piece, so `pieces` must be the last ones. */
        readonly move: Move | 'now';
      },
    ) {
      const next = randomFrom(options.seed);
      sun = options.home;
      const [middle, half] = options.across;
      // What shows now, turned as it is, is what a stone leaves
      const point = [0, 0, 0];
      stones.forEach((stone, i) => {
        const shape = smooth(blendOf(stone));
        const pose = rows.subarray(i * FLOATS + 4, i * FLOATS + 8);
        for (let c = 0; c < CORNERS; c++) {
          const at = i * CORNERS * 8 + c * 4;
          for (let k = 0; k < 3; k++) {
            const from = shapes[at + k]!;
            point[k] = from + (shapes[at + CORNERS * 4 + k]! - from) * shape;
          }
          // A round stone keeps its turn apart from its shape, so its shadow is still as it slides
          if (!isRound(stone)) vec3n.transformQuat(point, pose, point);
          shapes.set(point, at);
        }
        stone.center.forEach((value, k) => (stone.from[k] = value));
      });

      // Within a digit, flying stones trade pieces
      if (options.move === 'fly') {
        for (let i = STONES - 3; i > 0; i--) {
          const first = i - (i % PIECES);
          const [one, other] = [stones[i]!, stones[first + Math.floor(next() * (i - first + 1))]!];
          [one.slot, other.slot] = [other.slot, one.slot];
        }
      }
      if (options.move !== 'now') move = options.move;

      stones.forEach((stone, i) => {
        const { slot } = stone;
        const piece = pieces[slot]!;
        const [x, y] = middleOf(piece);
        const across = (x - middle) / half;
        const at = i * CORNERS * 8 + CORNERS * 4;
        const center = carve(piece, sun, shares[slot]!, next, shapes, at, slot >= 4 * PIECES);
        center.forEach((value, k) => (stone.to[k] = value));
        stone.long = Math.max(...piece.map(([px, py]) => Math.hypot(px - x, py - y)));
        stone.across = across;
        stone.delay = MOVES[move].spread * (0.75 * (across * 0.5 + 0.5) + 0.25 * next());
        stone.landed = options.move !== 'fly';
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
      flown = options.move === 'now' ? Infinity : 0;
    },

    /** The stone a ray meets first, if any. */
    pick(ray: cameras.CpuRay<ArrayLike<number>>): number | undefined {
      let best: number | undefined;
      let nearest = Infinity;
      stones.forEach((stone, i) => {
        const o = [0, 1, 2].map((k) => stone.drawn[k]! - ray.origin[k]!);
        const along = o.reduce((sum, value, k) => sum + value * ray.direction[k]!, 0);
        const off = Math.sqrt(Math.max(o.reduce((sum, v) => sum + v * v, 0) - along * along, 0));
        if (off < stone.radius * stone.size * 0.8 + SLACK && along > 0 && along < nearest) {
          best = i;
          nearest = along;
        }
      });
      return best;
    },

    /** The middle of the stone in hand, or on its way back from it. */
    inHand: () => (held === undefined ? stones.find(({ taken }) => taken) : stones[held])?.drawn,

    /** Takes a stone in hand, or lets go of it. */
    hold(stone: number | undefined) {
      held = stone;
      if (stone !== undefined) stones[stone]!.drawn.forEach((value, k) => (wanted[k] = value));
    },

    /** The middle of a stone. */
    placeOf: (stone: number) => stones[stone]!.drawn,

    /** The stone of the longest piece on the outside of the first digit. */
    first() {
      let best = 0;
      stones.forEach((stone, i) => {
        if (outsideOf(stone) > outsideOf(stones[best]!)) best = i;
      });
      return best;
    },

    /** Knocks every stone along its ray, as the sun drops home. */
    jolt() {
      jolted = 0;
    },

    /** Pulls the middle of the stone in hand to a point. */
    pull(x: number, y: number, z: number) {
      wanted[0] = x;
      wanted[1] = y;
      wanted[2] = z;
    },

    /** Moves the stones on by `dt`. `drift` scales how far they slide along their rays. */
    update(dt: number, time: number, drift: number) {
      flown += dt;
      jolted = Math.min(jolted + dt, 1);
      const flies = move === 'fly';
      const hop = HOP * knock(time % 1) + JOLT * knock(jolted);
      // The colon's round stones click on by an eighth of a turn each second
      const click = Math.floor(time % 8) + settle(Math.min((time % 1) / 0.22, 1));
      stones.forEach((stone, i) => {
        const t = blendOf(stone);
        const shape = smooth(t);
        // On its ray, a stone's middle must keep pace with its corners
        const way = flies ? settle(t) : shape;
        const lift = flies ? Math.sin(Math.PI * shape) * ARC : 0;
        if (t >= 0.86 && !stone.landed) {
          stone.landed = true;
          onLand(i);
        }
        // Sliding along its ray, a stone grows as it leaves the sun, and its shadow stays
        const wave =
          Math.sin(time * 1.15 - stone.across * 2.4) + 0.5 * Math.sin(time * 1.9 + i * 2.4);
        const slide = 1 + drift * (DRIFT * (wave / 1.5) + hop);
        if (held !== i) stone.size += (slide - stone.size) * clock.ease(dt, 30);
        const row = i * FLOATS;
        for (let k = 0; k < 3; k++) {
          const path = stone.from[k]! + (stone.to[k]! - stone.from[k]!) * way;
          stone.center[k] = path + stone.axis[k]! * lift;
          stone.drawn[k] = sun[k]! + (stone.center[k]! - sun[k]!) * stone.size;
          pulled[k] = wanted[k]! - stone.drawn[k]!;
        }
        stone.pull.step(held === i ? pulled : rest, dt);
        stone.taken =
          held === i ||
          (stone.taken &&
            Math.hypot(...stone.pull.value) + Math.hypot(...stone.pull.velocity) * 0.06 > BACK);
        for (let k = 0; k < 3; k++) straight[k] = stone.drawn[k]! - sun[k]!;
        vec3n.normalize(straight, straight);
        for (let k = 0; k < 3; k++) {
          stone.drawn[k]! += stone.pull.value[k]!;
          rows[row + k] = stone.drawn[k]!;
          bent[k] = stone.drawn[k]! - sun[k]!;
        }
        rows[row + 3] = stone.size;
        if (isRound(stone)) {
          quatn.fromAxisAngle(UPRIGHT, (click * Math.PI) / 4, turn);
        } else {
          const spin = flies ? (1 - way) * stone.turns * Math.PI * 2 : 0;
          quatn.fromAxisAngle(stone.axis, spin, turn);
        }
        // A stone in hand faces the sun as it did in its place, so its shadow keeps its shape
        if (stone.taken) {
          vec3n.normalize(bent, bent);
          quatn.multiply(quatn.rotationTo(straight, bent, bend), turn, turn);
        }
        rows.set(turn, row + 4);
        rows[row + 8] = shape;
        rows[row + 9] = stone.taken ? 1 : 0;
        rows[row + 10] = stone.taken ? 1 : stone.tone;
      });
      motions.buffer.write(rows.buffer);
    },
  };
}
