// The turtle and the crab: a few rounded shapes each, marched into their tiles as the fish are

import { d, std, tgpu, type TgpuRenderCommands, type TgpuRoot } from 'typegpu';
import type { CardGpu as Card, Cards } from './cards.ts';
import { inward, lightOn, outward } from './fish.ts';
import { SAMPLES } from './glyphs.ts';
import { linear } from './species.ts';
import type { Stage } from './stage.ts';

const STEPS = 34;

const SHELL = linear('#e79a3c');
const SEAM = linear('#5a2c14');
const RIM = linear('#ffd98a');
const SKIN = linear('#4fc79a');
const SPOT = linear('#1d6b63');
const CRAB = linear('#f0462e');
const PALE = linear('#ffd3b0');

const ellipsoid = (p: d.v3f, radii: d.v3f) => {
  'use gpu';
  const a = std.length(p / radii);
  const b = std.length(p / (radii * radii));
  return (a * (a - 1)) / std.max(b, 1e-4);
};

const capsule = (p: d.v3f, a: d.v3f, b: d.v3f, radius: number) => {
  'use gpu';
  const along = b - a;
  const t = std.saturate(std.dot(p - a, along) / std.dot(along, along));
  return std.length(p - a - along * t) - radius;
};

const melt = (a: number, b: number, soft: number) => {
  'use gpu';
  const h = std.saturate(0.5 + (0.5 * (b - a)) / soft);
  return std.mix(b, a, h) - soft * h * (1 - h);
};

/** Distance from the lines between hexagons of about unit size, 0 on a line. */
const seams = (p: d.v2f) => {
  'use gpu';
  const s = d.vec2f(1, 1.7320508);
  const a = p - s * std.floor(p / s + 0.5);
  const q = p - s * 0.5;
  const b = q - s * std.floor(q / s + 0.5);
  let c = d.vec2f(b);
  if (std.dot(a, a) < std.dot(b, b)) c = d.vec2f(a);
  c = std.abs(c);
  return 0.5 - std.max(c.x, std.dot(c, d.vec2f(0.5, 0.8660254)));
};

export function createCritters(
  root: TgpuRoot,
  { cards, stage, format }: { cards: Cards; stage: Stage; format: GPUTextureFormat },
) {
  /** Distances to a turtle's shell and to its skin. */
  const turtle = (p: d.v3f, card: Card) => {
    'use gpu';
    const dome = p - d.vec3f(-0.06, 0.02, 0);
    const tall = std.select(d.f32(0.17), d.f32(0.36), dome.y > 0);
    const shell = ellipsoid(dome, d.vec3f(0.6, tall, 0.5));
    let skin = ellipsoid(p - d.vec3f(0.8, 0.1, 0), d.vec3f(0.19, 0.15, 0.13));
    skin = melt(skin, capsule(p, d.vec3f(0.4, 0, 0), d.vec3f(0.72, 0.07, 0), 0.085), 0.08);
    const beat = std.sin(card.phase);
    const late = std.sin(card.phase - 0.9);
    // Front flippers row, back ones steer
    const front = d.vec3f(p.x - 0.36, p.y + 0.08, std.abs(p.z) - 0.36);
    const tip = d.vec3f(-0.34, beat * 0.42 - 0.08, 0.42);
    const reach = std.saturate(std.dot(front, tip) / std.dot(tip, tip));
    const bow = d.vec3f(0.14 * std.sin(reach * 3.1), late * 0.05 * reach, 0);
    const off = front - tip * reach - bow;
    const paddle = std.length(off * d.vec3f(0.62, 1.5, 1)) - 0.085 * (1.15 - reach * 0.75);
    skin = std.min(skin, paddle * 0.62);
    const rear = d.vec3f(p.x + 0.55, p.y + 0.08, std.abs(p.z) - 0.24);
    const kick = d.vec3f(-0.3, -beat * 0.12 - 0.04, 0.12);
    const down = std.saturate(std.dot(rear, kick) / std.dot(kick, kick));
    skin = std.min(skin, (std.length((rear - kick * down) * d.vec3f(0.8, 1.4, 1)) - 0.06) * 0.7);
    return d.vec2f(shell, skin);
  };

  const turtlePaint = (p: d.v3f, onShell: boolean) => {
    'use gpu';
    if (onShell) {
      const line = seams(d.vec2f(p.x + 0.08, p.y * 0.95 + p.z * 0.75) * 4.2);
      const plate = std.mix(SEAM, SHELL, std.smoothstep(0.045, 0.1, line));
      const lip = std.smoothstep(0.06, 0.02, std.abs(p.y + 0.02));
      return std.mix(plate * std.mix(0.75, 1.25, std.saturate(line * 2)), RIM, lip * 0.8);
    }
    const spots = seams(d.vec2f(p.x + p.y * 0.3, p.y - p.z) * 9);
    let color = std.mix(SKIN * 1.1, SPOT, std.smoothstep(0.2, 0.3, spots));
    const eye = std.length(p.xy - d.vec2f(0.84, 0.15));
    color = std.mix(color, d.vec3f(0.95), std.smoothstep(0.012, 0, eye - 0.062));
    return color * (1 - std.smoothstep(0.012, 0, eye - 0.036));
  };

  /** Distances to a crab's red parts and its eyes. */
  const crab = (p: d.v3f, card: Card) => {
    'use gpu';
    const side = std.sign(p.x + 1e-5);
    const q = d.vec3f(std.abs(p.x), p.y, p.z);
    const bob = std.sin(card.phase * 2) * 0.02;
    let red = ellipsoid(q - d.vec3f(0, bob - 0.05, 0), d.vec3f(0.42, 0.25, 0.28));
    red = std.min(red, capsule(q, d.vec3f(0.13, 0.1, -0.1), d.vec3f(0.15, 0.33 + bob, -0.12), 0.03));
    // Arms, raised by how wide the claws are open
    const lift = card.gape * 0.5 + std.sin(card.phase + side * 1.3) * 0.05;
    const elbow = d.vec3f(0.6, 0.02 + lift * 0.3, -0.06);
    const claw = d.vec3f(0.68, 0.26 + lift * 0.62, -0.1);
    red = std.min(red, capsule(q, d.vec3f(0.36, 0, 0), elbow, 0.06));
    red = std.min(red, capsule(q, elbow, claw, 0.055));
    const pinch = ellipsoid(q - claw - d.vec3f(-0.02, 0.1, 0), d.vec3f(0.15, 0.19, 0.1));
    const open = 0.1 + std.abs(std.sin(card.phase * 0.5)) * 0.12;
    const gap = q - claw - d.vec3f(-0.05, 0.2, 0);
    const wedge = std.abs(gap.x + gap.y * 0.2) - open * std.saturate(0.35 + gap.y * 3.2);
    red = std.min(red, std.max(pinch, -wedge * 0.8));
    // Three legs a side
    for (let i = d.u32(0); i < 3; i++) {
      const at = d.f32(i);
      const step = std.sin(card.phase * 2 + at * 2.1 + side * 1.6) * 0.07;
      const hip = d.vec3f(0.3 - at * 0.03, -0.12, 0.08 - at * 0.06);
      const knee = d.vec3f(0.62 - at * 0.13, -0.06 + std.max(step, 0), 0.06 - at * 0.08);
      const foot = d.vec3f(0.76 - at * 0.17 + step, -0.4 + std.max(step, 0), 0.02 - at * 0.08);
      red = std.min(red, capsule(q, hip, knee, 0.036));
      red = std.min(red, capsule(q, knee, foot, 0.028));
    }
    const eyes = std.length(q - d.vec3f(0.155, 0.39 + bob, -0.12)) - 0.085;
    return d.vec2f(red, eyes);
  };

  const crabPaint = (p: d.v3f, card: Card, red: boolean) => {
    'use gpu';
    if (!red) {
      const look = d.vec2f(std.abs(p.x) - 0.155 - card.swing * std.sign(p.x) * 0.03, p.y - 0.39);
      return d.vec3f(1.1) * std.smoothstep(0.035, 0.05, std.length(look));
    }
    const under = std.smoothstep(-0.05, -0.22, p.y) * std.step(std.abs(p.x), 0.36);
    return std.mix(CRAB, PALE, under * 0.7);
  };

  /** Marches one animal of `parts`, painted by `paint` where the first or second part is nearer. */
  const fragmentOf = (
    parts: (p: d.v3f, card: Card) => d.v2f,
    paint: (p: d.v3f, card: Card, first: boolean) => d.v3f,
  ) =>
    tgpu.fragmentFn({
      in: { at: d.vec2f, card: d.interpolate('flat', d.u32) },
      out: d.vec4f,
    })((input) => {
      'use gpu';
      const card = cards.all.$[input.card];
      const cell = d.vec2f(std.length(card.right), std.length(card.up));
      const flat = (input.at * cell) / card.size;
      const texel = cell.x / SAMPLES.across / card.size;
      let t = d.f32(-1.1);
      let miss = d.f32(1e3);
      let nearestAt = t;
      for (let i = d.u32(0); i < STEPS; i++) {
        const both = parts(inward(d.vec3f(flat, t), card.yaw), card);
        const distance = std.min(both.x, both.y);
        if (distance < miss) {
          miss = distance;
          nearestAt = t;
        }
        if (distance < 0.005) break;
        t += distance;
        if (t > 1.1) break;
      }
      const covered = std.saturate(1.2 - miss / texel);
      if (covered <= 0) return d.vec4f();
      t = nearestAt;
      const p = inward(d.vec3f(flat, t), card.yaw);
      const e = d.vec2f(1, -1) * 0.01;
      const a = parts(p + e.xyy, card);
      const b = parts(p + e.yyx, card);
      const c = parts(p + e.yxy, card);
      const f = parts(p + e.xxx, card);
      const slope =
        e.xyy * std.min(a.x, a.y) +
        e.yyx * std.min(b.x, b.y) +
        e.yxy * std.min(c.x, c.y) +
        e.xxx * std.min(f.x, f.y);
      const normal = outward(std.normalize(slope + d.vec3f(0, 1e-6, 0)), card.yaw);
      const both = parts(p, card);
      const world = card.origin + d.vec3f(flat * card.size, 0);
      const light = lightOn(normal, stage.caustics(world.xz * 2.2 + world.y));
      return d.vec4f(paint(p, card, both.x < both.y) * light, 1) * covered;
    });

  const draws = [
    {
      span: cards.span('turtle'),
      fragment: fragmentOf(turtle, (p, _, first) => {
        'use gpu';
        return turtlePaint(p, first);
      }),
    },
    { span: cards.span('crab'), fragment: fragmentOf(crab, crabPaint) },
  ].map(({ span, fragment }) => ({
    span,
    pipeline: root.createRenderPipeline({
      vertex: cards.tileVertex,
      fragment,
      primitive: { topology: 'triangle-strip' },
      targets: { format },
    }),
  }));

  return {
    draw(pass: TgpuRenderCommands) {
      for (const { span, pipeline } of draws) {
        pass.setPipeline(pipeline);
        pass.draw(4, span[1], 0, span[0]);
      }
    },
  };
}
