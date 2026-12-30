import { passes, pipelines, text, type Font } from '@typegpu/kit';
import { opSmoothUnion, sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Ground } from './ground.ts';
import type { Play } from './play.ts';
import { cover, hex, LAYER, type StageView } from './stage.ts';

/** Half the size of the fish's picture, in its own units. */
const HALF = d.vec2f(1.75, 1.2);
/** Its size on the screen: points a unit, for an interface at its design size. */
const SIZE = 118;
const STEPS = 34;
const GOLD = hex('#ff9a2e');
const FIN = hex('#ff5a1f');
const PALE = hex('#ffe2a8');
const INK_RED = hex('#f0142f');
/** Seconds after the crash that it lands, that it flops, and that the stamp comes down. */
export const LANDS = 1.75;
const FLOPS = 2.55;
export const STAMPED = 3.25;

const Pose = d.struct({
  /** Middle of the fish on screen, in points, its turn and how plainly it shows. */
  at: d.vec2f,
  turn: d.f32,
  shown: d.f32,
  /** Points a unit, across and up: it squashes as it lands. */
  size: d.vec2f,
  /** Bend of its tail, and how far its mouth is open. */
  bend: d.f32,
  mouth: d.f32,
  /** The stamp's size, from 0 while it hangs in the air, and its opacity. */
  stamp: d.vec2f,
  /** The pointer: place in points, how far pressed, and how plainly it shows. */
  pointer: d.vec4f,
});
const Card = d.struct({ position: d.vec4f, local: d.vec2f });

const corner = (vertex: number) => {
  'use gpu';
  const right = vertex === 1 || vertex === 3 || vertex === 4;
  const high = vertex === 2 || vertex === 4 || vertex === 5;
  return d.vec2f(std.select(d.f32(-1), d.f32(1), right), std.select(d.f32(-1), d.f32(1), high));
};

const ellipsoid = (p: d.v3f, r: d.v3f) => {
  'use gpu';
  const a = std.length(p / r);
  const b = std.length(p / (r * r));
  return (a * (a - 1)) / std.max(b, 1e-4);
};

/** What the crash leaves behind: a very wet fish and its stamp. Also the pointer of the show. */
export function createFish(root: TgpuRoot, stage: StageView, ground: Ground, font: Font) {
  const { uniform } = stage;
  const pose = root.createUniform(Pose);

  const toScreen = (points: d.v2f) => {
    'use gpu';
    const at = points / uniform.$.size;
    return d.vec4f(at.x * 2 - 1, 1 - at.y * 2, 0, 1);
  };

  /** Distance to the fish, head to the left, and what it is made of: 0 body, 1 fins. */
  const fishAt = (point: d.v3f) => {
    'use gpu';
    const s = std.max(point.x, 0);
    const p = d.vec3f(point.x, point.y - pose.$.bend * s * s * 0.42, point.z);
    const fat = 1 - 0.72 * std.smoothstep(-0.2, 1.05, p.x);
    const body = ellipsoid(p, d.vec3f(1.12, 0.66 * fat + 0.03, 0.46 * fat + 0.03));
    const lips = ellipsoid(
      p - d.vec3f(-1.08, -0.06 + pose.$.mouth * 0.06, 0),
      d.vec3f(0.15, 0.1 + pose.$.mouth * 0.09, 0.17),
    );
    const fork = std.abs(p.y) - (p.x - 0.86) * 0.95;
    const notch = (p.x - 1.28 - std.abs(p.y) * 0.42) * 0.9;
    const tail = std.max(std.max(fork * 0.72, notch), std.max(std.abs(p.z) - 0.045, 0.82 - p.x));
    const crest = std.max(
      std.length(p.xy - d.vec2f(0.05, 0.32)) - 0.52,
      std.max(std.abs(p.z) - 0.04, 0.2 - p.y),
    );
    const side = p - d.vec3f(0.02, -0.18, 0.42);
    const paddle = std.max(
      std.length(d.vec2f(side.x * 0.8 - 0.12, side.y * 1.4 + side.x * 0.35)) - 0.24,
      std.abs(side.z - side.x * 0.22) - 0.035,
    );
    const solid = opSmoothUnion(body, lips, 0.09);
    const fins = std.min(std.min(tail, crest), paddle) - 0.02;
    return d.vec2f(opSmoothUnion(solid, fins, 0.05), std.select(d.f32(0), d.f32(1), fins < solid));
  };

  const fish = passes.drawing({
    label: 'fish',
    Vertex: Card,
    blend: pipelines.blend.over,
    depthStencil: LAYER,
    draw: (pass) => pass.draw(6),
    at: (vertex) => {
      'use gpu';
      const local = corner(vertex) * HALF;
      const c = std.cos(pose.$.turn);
      const s = std.sin(pose.$.turn);
      const turned = d.vec2f(local.x * c - local.y * s, local.x * s + local.y * c) * pose.$.size;
      const position = toScreen(pose.$.at + d.vec2f(turned.x, -turned.y));
      if (pose.$.shown <= 0) {
        return Card({ position: d.vec4f(2, 2, 0, 1), local });
      }
      return Card({ position, local });
    },
    pixelOf: ({ local }) => {
      'use gpu';
      let z = d.f32(1);
      let near = d.f32(9);
      let hit = d.f32(0);
      for (let i = 0; i < STEPS; i++) {
        const far = fishAt(d.vec3f(local, z)).x;
        near = std.min(near, far);
        if (far < 0.003) {
          hit = 1;
          break;
        }
        z -= far * 0.8;
        if (z < -0.7) {
          break;
        }
      }
      const thin = 1.3 / pose.$.size.x;
      const edge = std.saturate(1 - near / thin);
      if (edge <= 0) {
        return d.vec4f();
      }
      const p = d.vec3f(local, z);
      const e = 0.012;
      const made = fishAt(p);
      const slope = d.vec3f(
        fishAt(p + d.vec3f(e, 0, 0)).x - fishAt(p - d.vec3f(e, 0, 0)).x,
        fishAt(p + d.vec3f(0, e, 0)).x - fishAt(p - d.vec3f(0, e, 0)).x,
        0.0001 + fishAt(p + d.vec3f(0, 0, e)).x - fishAt(p - d.vec3f(0, 0, e)).x,
      );
      let n = std.normalize(slope);
      const grain = ground.grainLevel(local * 0.7 + d.vec2f(0, uniform.$.time * 0.12), 1);
      n = std.normalize(n + d.vec3f(grain.yz * 0.03, 0));

      let base = std.mix(GOLD, PALE, std.smoothstep(0.05, -0.45, p.y));
      const row = std.floor(p.y * 9);
      const scale = d.vec2f(std.fract(p.x * 7 + row * 0.5) - 0.5, std.fract(p.y * 9) - 0.5);
      const arc = std.abs(std.length(scale * d.vec2f(1, 0.8) - d.vec2f(0.25, 0)) - 0.42);
      const scaly = std.smoothstep(-0.5, -0.3, p.x) * std.smoothstep(0.9, 0.5, p.x) * (1 - made.y);
      base *= 1 - std.smoothstep(0.1, 0.0, arc) * 0.28 * scaly;
      const rays = 0.75 + 0.25 * std.sin((p.y * 1.3 - p.x * 0.4) * 42);
      base = std.mix(base, FIN * rays, made.y);
      const gill = std.abs(std.length(d.vec2f(p.x + 0.78, p.y * 0.8)) - 0.36);
      base *=
        1 -
        0.5 *
          std.smoothstep(0.035, 0.01, gill) *
          std.step(-0.62, p.x) *
          std.step(std.abs(p.y), 0.36);

      const key = std.normalize(d.vec3f(-0.4, 0.75, 0.55));
      const facing = std.saturate(std.dot(n, key) * 0.7 + 0.3);
      const half = std.normalize(key + d.vec3f(0, 0, 1));
      const gleam = std.saturate(std.dot(n, half));
      let colour = base * (d.vec3f(1.15, 1.08, 1) * facing + d.vec3f(0.08, 0.16, 0.22));
      colour += d.vec3f(0.3, 0.8, 0.95) * (1 - std.saturate(n.z)) ** 2.5 * 0.5;
      colour += d.vec3f(1, 1, 1) * (gleam ** 120 * 2.2 + gleam ** 22 * 0.22);

      // One big eye that cannot believe it
      const eye = local - d.vec2f(-0.66, 0.16);
      const round = std.length(eye);
      const white = std.smoothstep(0.215, 0.2, round);
      colour = std.mix(colour, d.vec3f(0.04, 0.02, 0.02), std.smoothstep(0.24, 0.225, round) * 0.7);
      colour = std.mix(colour, d.vec3f(0.95, 0.97, 1) * (0.8 + eye.y), white);
      const look = d.vec2f(std.sin(uniform.$.time * 9) * 0.018, 0.03);
      colour = std.mix(colour, d.vec3f(0.006), std.smoothstep(0.1, 0.085, std.length(eye - look)));
      colour = std.mix(
        colour,
        d.vec3f(1.1),
        std.smoothstep(0.036, 0.026, std.length(eye - look - d.vec2f(-0.035, 0.04))),
      );
      const alpha = edge * std.max(hit, edge) * pose.$.shown;
      return d.vec4f(colour * alpha, alpha);
    },
  });

  /** A corner of the stamp, tilted over the fish. */
  const stamped = (local: d.v2f) => {
    'use gpu';
    const c = std.cos(0.16);
    const s = std.sin(0.16);
    const at = local * pose.$.stamp.x;
    const turned = d.vec2f(at.x * c - at.y * s, at.x * s + at.y * c);
    // Low on its side, clear of the eye
    const spot = pose.$.at + d.vec2f(0.34, 0.5) * pose.$.size.x;
    return toScreen(spot + d.vec2f(turned.x, -turned.y));
  };
  /** Ink that did not take everywhere. */
  const worn = (local: d.v2f) => {
    'use gpu';
    const grain = ground.grainAt(local * 0.0045);
    return std.smoothstep(-0.36, -0.2, grain.x) * pose.$.stamp.y;
  };
  const frame = d.vec2f(176, 41);
  const plate = passes.drawing({
    label: 'stamp',
    Vertex: Card,
    blend: pipelines.blend.over,
    depthStencil: LAYER,
    draw: (pass) => pass.draw(6),
    at: (vertex) => {
      'use gpu';
      const local = corner(vertex) * (frame + 8);
      const position = stamped(local);
      if (pose.$.stamp.y <= 0) {
        return Card({ position: d.vec4f(2, 2, 0, 1), local });
      }
      return Card({ position, local });
    },
    pixelOf: ({ local }) => {
      'use gpu';
      const box = sdRoundedBox2d(local, frame, 9);
      const thin = 1 / (pose.$.stamp.x * uniform.$.pixelRatio);
      const ink = worn(local);
      const line = cover(std.abs(box + 4) - 3.2, thin);
      const back = cover(box, thin) * 0.86;
      const alpha = std.max(line * ink, back * pose.$.stamp.y);
      const colour = std.mix(d.vec3f(0.96, 0.95, 0.92), INK_RED, line * ink);
      return d.vec4f(colour * alpha, alpha);
    },
  });
  const words = text.create(root, font, {
    capacity: 1,
    length: 12,
    label: 'stamp words',
    place: (_position, offset) => {
      'use gpu';
      if (pose.$.stamp.y <= 0) {
        return d.vec4f(2, 2, 0, 1);
      }
      return stamped(offset);
    },
    shade: (fragment) => {
      'use gpu';
      const heavy = std.saturate(fragment.distance + 1.1);
      const alpha = heavy * worn(fragment.local * 50);
      return d.vec4f(INK_RED * alpha, alpha);
    },
  });
  words.write(0, 'LIQUIDATED', { em: 55, baseline: 'middle', tracking: 0.02 });

  /** The arrow of the show's own hand. */
  const pointer = passes.drawing({
    label: 'pointer',
    Vertex: Card,
    blend: pipelines.blend.over,
    depthStencil: LAYER,
    draw: (pass) => pass.draw(6),
    at: (vertex) => {
      'use gpu';
      const local = corner(vertex) * 26;
      const big = 1.25 * uniform.$.unit * (1 - 0.12 * pose.$.pointer.z);
      return Card({ position: toScreen(pose.$.pointer.xy + local * big), local });
    },
    pixelOf: ({ local }) => {
      'use gpu';
      const p = local;
      // The head's two sides, and the stem
      const head = std.max(
        -p.x,
        std.max((p.x - p.y) * Math.SQRT1_2, (p.y + p.x * 0.42 - 17.2) * 0.92),
      );
      const q = d.vec2f(p.x * 0.92 - p.y * 0.39, p.x * 0.39 + p.y * 0.92);
      const stem = std.max(std.abs(q.x + 0.4) - 2, std.max(q.y - 21, 8 - q.y));
      const arrow = std.min(head, stem);
      const thin = 1 / uniform.$.pixelRatio;
      const inner = cover(arrow, thin);
      const outer = cover(arrow - 1.6, thin);
      const shade = std.saturate(1 - (arrow - 1) / 6) * 0.3;
      const alpha = std.max(outer, shade) * pose.$.pointer.w;
      return d.vec4f(d.vec3f(inner) * alpha, alpha);
    },
  });

  return {
    drawings: [fish, plate, words.drawing, pointer],
    /** Poses it by the seconds since the crash. */
    update({ sinceCrash: t, cursor }: Play) {
      const { sell, unit, width, height } = stage.layout;
      const { lift } = stage.state;
      const size = SIZE * unit * (stage.layout.tall ? 0.82 : 1.25);
      const floor = sell[1] - size * 0.42;
      const start = stage.layout.origin[1] - 2.2 / stage.layout.scale;
      const middle = stage.layout.tall ? width * 0.5 : sell[0] + sell[2] * 0.36;
      let y = start;
      let x = middle;
      let turn = 0;
      let squash = 0;
      let bend = Math.sin(t * 22) * 0.12;
      if (t < LANDS) {
        const u = Math.max((t - 0.95) / (LANDS - 0.95), 0);
        y = start + (floor - start) * u * u;
        turn = 0.9 * (1 - u);
        x = middle - (1 - u) * size * 0.9;
        bend = Math.sin(t * 34) * 0.5;
      } else {
        const hop = Math.max(0, Math.min(1, (t - FLOPS) / 0.5));
        const first = Math.max(0, Math.min(1, (t - LANDS) / 0.34));
        y = floor - Math.sin(first * Math.PI) * size * 0.3 - Math.sin(hop * Math.PI) * size * 0.62;
        turn = Math.sin(first * Math.PI) * -0.22 + Math.sin(hop * Math.PI * 2) * 0.42;
        const still = Math.exp(-(t - LANDS) * 0.5);
        bend = Math.sin(t * 26) * 0.3 * still + Math.sin(hop * Math.PI) * 0.9;
        const land = Math.min(
          Math.abs(t - LANDS),
          Math.abs(t - FLOPS - 0.5),
          Math.abs(t - LANDS - 0.34),
        );
        squash = Math.max(0, 1 - land / 0.1) * 0.16;
      }
      const press = Math.min(Math.max((t - STAMPED) / 0.13, 0), 1);
      const jolt = Math.max(0, 1 - Math.abs(t - STAMPED - 0.13) / 0.12);
      const away = Math.min(Math.max((lift - 0.12) * 5, 0), 1);
      pose.write({
        at: [x, y + jolt * 5 * unit],
        turn,
        shown: t > 0.95 ? away : 0,
        size: [size * (1 + squash), size * (1 - squash - jolt * 0.12)],
        bend,
        mouth: 0.5 + 0.5 * Math.sin(t * 7),
        stamp: [
          unit * (stage.layout.tall ? 0.8 : 1.12) * (1 + (1 - press) * 2.4),
          t > STAMPED ? press * away : 0,
        ],
        pointer: [cursor.x * width, cursor.y * height, cursor.down, cursor.shown],
      });
    },
  };
}

export type Fish = ReturnType<typeof createFish>;
