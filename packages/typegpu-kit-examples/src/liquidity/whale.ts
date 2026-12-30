import { cameras, passes, pipelines, type Font } from '@typegpu/kit';
import { opSmoothUnion } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { BACK } from './bulk.ts';
import { createCaption } from './caption.ts';
import { corner, ellipsoid } from './card.ts';
import type { Ground } from './ground.ts';
import { MOONLIGHT, SKYLIGHT } from './look.ts';
import { MOON, type Skin } from './skin.ts';
import { AWAY, FLARE, gridAt, hex, type StageView } from './stage.ts';

/** Half its length, from its nose to its flukes, and how thick it is, in world units. */
const LONG = 2.75;
const THICK = 1.04;
const STEPS = 44;
/** The card it is drawn on stands this far before its middle. */
const BEFORE = 1.5;
/** How far it turns its face to the viewer, in radians. */
const TURN = 0.2;
const COS = Math.cos(TURN);
const SIN = Math.sin(TURN);

const BLUE = hex('#2d6590');
const BELLY = hex('#c9d6da');

const Hit = d.struct({ color: d.vec4f, depth: d.f32 });

const Pane = d.struct({ position: d.vec4f, world: d.vec3f });

/** Into its own space: its nose along -x, its left side towards the viewer. */
const own = (way: d.v3f) => {
  'use gpu';
  return d.vec3f(way.x * COS - way.z * SIN, way.y, way.x * SIN + way.z * COS);
};

/** A whale far too big for the lake, all the way round. */
export function createWhale(
  root: TgpuRoot,
  stage: StageView,
  ground: Ground,
  skin: Skin,
  font: Font,
) {
  const { uniform } = stage;

  const middle = () => {
    'use gpu';
    const whale = uniform.$.whale;
    const bob = std.sin(uniform.$.time * 1.3) * 0.035 * (1 - whale.z);
    return d.vec3f(whale.x * (1 + BACK * FLARE), whale.y + bob, -BACK);
  };
  /** How high its tail swings, from the middle of its back on. */
  const swing = (s: number) => {
    'use gpu';
    const up = std.smoothstep(0.1, 1, s);
    const beat = std.sin(uniform.$.time * 1.9 - s * 1.2) * std.mix(0.16, 0.05, uniform.$.whale.z);
    return up * up * (0.42 + uniform.$.whale.z * 0.55 + beat);
  };

  /** How high its flukes are, and how far its flippers. */
  const limbs = () => {
    'use gpu';
    // They paddle, and slap the ground once there is no water
    const slap = std.sin(uniform.$.time * std.mix(2.2, 7, uniform.$.whale.z)) * 0.16;
    return d.vec2f(swing(d.f32(1)), slap);
  };

  const near = (p: d.v3f, limb: d.v2f) => {
    'use gpu';
    const s = std.clamp(p.x / LONG, -0.62, 1);
    const lift = swing(s);
    const up = p.y - lift;
    const radius = THICK * (1 - 0.87 * std.smoothstep(-0.2, 0.98, s));
    // Flat under its throat, round along its back
    const squat = up * std.select(d.f32(1), 1.18, up < 0);
    const body = std.length(d.vec3f(p.x - s * LONG, squat, p.z * 1.06)) - radius;
    // A fin on its back, that leans towards the tail
    const fin = ellipsoid(
      p - d.vec3f(1.02 + (p.y - 0.62) * 0.55, 0.62, 0),
      d.vec3f(0.27, 0.36, 0.07),
    );
    const side = std.abs(p.z);
    const fluke = ellipsoid(
      d.vec3f(p.x - 2.72 - side * side * 0.42, p.y - limb.x - side * 0.16, side - 0.5),
      d.vec3f(0.3, 0.07, 0.66),
    );
    const flipper = ellipsoid(
      d.vec3f(
        p.x + 0.85 - (side - 0.9) * 0.55,
        p.y + 0.5 + (side - 0.8) * (0.5 - limb.y),
        side - 1.2,
      ),
      d.vec3f(0.34, 0.09, 0.56),
    );
    const whole = opSmoothUnion(opSmoothUnion(body, fluke, 0.16), flipper, 0.14);
    return opSmoothUnion(whole, fin, 0.1);
  };

  const paint = (p: d.v3f, world: d.v3f, n: d.v3f, toEye: d.v3f) => {
    'use gpu';
    const s = p.x / LONG;
    const up = p.y - swing(s);
    const grain = ground.grainLevel(d.vec2f(p.x, p.y + p.z) * 0.4, 1);
    const belly = std.smoothstep(0.12, 0.0, up + s * 0.3 - 0.1) * std.smoothstep(0.75, 0.4, s);
    const groove = std.smoothstep(0.28, 0.45, std.abs(std.fract(up * 7) - 0.5));
    const throat = std.smoothstep(0.25, -0.1, s) * std.step(up, 0);
    const blue = BLUE * (0.85 + grain.x * 0.45);
    let base = std.mix(blue, BELLY * (1 - groove * throat * 0.5), belly);
    let shine = d.f32(0.5);
    if (p.z > 0) {
      // A smile, whatever happens
      const line = std.abs(up - 0.02 - (s + 0.8) ** 2 * 1.7);
      const lip = std.smoothstep(0.035, 0.016, line) * std.step(s, -0.5) * std.step(-0.93, s);
      base = std.mix(base, BLUE * 0.1, lip);
      // An eye, under a lid that is stern until it strands, then worries, and blinks
      const eye = d.vec2f(p.x + 1.55, up - 0.45);
      const round = std.length(eye);
      const white = std.smoothstep(0.21, 0.195, round);
      const pupil = std.length(eye - d.vec2f(0.035, -0.03));
      let ball = std.mix(d.vec3f(1.5), d.vec3f(0.004), std.smoothstep(0.125, 0.11, pupil));
      const spark = std.length(eye - d.vec2f(-0.01, 0.025));
      ball = std.mix(ball, d.vec3f(2.4), std.smoothstep(0.042, 0.03, spark));
      const lid = 0.13 + eye.x * std.mix(0.38, -0.45, uniform.$.whale.z) - uniform.$.whale.w * 0.4;
      const shut = std.smoothstep(lid - 0.012, lid + 0.012, eye.y);
      const edge = std.smoothstep(0.03, 0.012, std.abs(eye.y - lid));
      ball = std.mix(ball, blue * (1.15 - edge * 0.9), std.max(shut, edge));
      base = std.mix(
        base,
        BLUE * 0.25,
        std.smoothstep(0.245, 0.22, round) * (1 - uniform.$.whale.w),
      );
      base = std.mix(base, ball, white);
      shine = std.mix(shine, 0.1, white);
    }

    const uv = gridAt(world.x, std.min(world.z, -0.01));
    const lights = skin.lightAt(uv);
    const field = skin.fieldAt(uv);
    const level = field.x + field.y;
    const above = world.y - level;
    const open = std.saturate(0.35 + above * 0.9 + n.y * 0.35);
    const facing = std.saturate(std.dot(n, MOON));
    const half = std.normalize(MOON + toEye);
    const gleam = std.saturate(std.dot(n, half)) ** 60;
    const rim = (1 - std.saturate(std.dot(n, toEye))) ** 3;
    let colour = base * (MOONLIGHT * facing * lights.x + SKYLIGHT * (0.55 + 0.45 * n.y) * open);
    // The screen itself lights what looks out of it
    colour += base * d.vec3f(0.5, 0.62, 0.7) * std.saturate(std.dot(n, toEye) + 0.25) * open;
    colour += MOONLIGHT * gleam * shine * lights.x + SKYLIGHT * rim * 0.35 * open;
    // Light off the lake, and a bright line where the water laps at it
    const wet = std.step(0.02, field.y);
    colour += d.vec3f(0.02, 0.32, 0.36) * std.saturate(0.3 - n.y) * std.exp(-above * 2) * wet;
    const lap = std.smoothstep(0.075, 0.02, std.abs(above) + grain.x * 0.05) * wet;
    return std.min(std.mix(colour, d.vec3f(0.55, 0.9, 0.95), lap * 0.6), d.vec3f(3));
  };

  const caption = createCaption(root, stage, font, 'whale', () => {
    'use gpu';
    return d.vec4f(middle() + d.vec3f(-0.6, 1.75, 0), uniform.$.whale.z);
  });
  const body = passes.drawing({
    label: 'whale',
    Vertex: Pane,
    blend: pipelines.blend.over,
    depthStencil: { depthWriteEnabled: true, depthCompare: 'less' },
    draw: (pass) => pass.draw(6),
    at: (vertex) => {
      'use gpu';
      const local = corner(vertex);
      const world = middle() + d.vec3f(local.x * 3.5 + 0.1, local.y * 2.6 + 1.2, BEFORE);
      if (uniform.$.whale.y <= AWAY) {
        return Pane({ position: d.vec4f(2, 2, 0, 1), world });
      }
      return Pane({ position: cameras.toClip(world), world });
    },
    pixelOf: ({ world }) => {
      'use gpu';
      const way = std.normalize(world - uniform.$.eye);
      const start = own(world - middle());
      const ray = own(way);
      const limb = limbs();
      let far = d.f32(0);
      let least = d.f32(9);
      let best = d.f32(0);
      for (let i = 0; i < STEPS; i++) {
        const gap = near(start + ray * far, limb);
        if (gap < least) {
          least = gap;
          best = far;
        }
        if (gap < 0.004 || far > 5.5) {
          break;
        }
        far += gap * 0.85;
      }
      const thin = uniform.$.scale / uniform.$.pixelRatio;
      const alpha = std.saturate(1 - (least - 0.004) / (thin * 1.4));
      if (alpha <= 0) {
        // Behind everything there is
        return Hit({ color: d.vec4f(), depth: 1 });
      }
      const p = start + ray * best;
      let n = d.vec3f();
      for (const side of tgpu.unroll([
        d.vec3f(1, -1, -1),
        d.vec3f(-1, -1, 1),
        d.vec3f(-1, 1, -1),
        d.vec3f(1, 1, 1),
      ])) {
        n += side * near(p + side * 0.012, limb);
      }
      // Back out of its own space
      const out = std.normalize(d.vec3f(n.x * COS + n.z * SIN, n.y, n.z * COS - n.x * SIN));
      const place = world + way * best;
      const clip = cameras.toClip(place);
      const colour = paint(p, place, out, way * -1);
      return Hit({ color: d.vec4f(colour * alpha, alpha), depth: clip.z / clip.w });
    },
    depthOf: ({ depth }) => {
      'use gpu';
      return depth;
    },
  });
  return { body, caption };
}
