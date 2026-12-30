// Water in the air: rain under the cloud, drops thrown up by a splash, and the fall off the bar

import { cameras, passes, shading } from '@typegpu/kit';
import type { Inject } from '@typegpu/kit/inject';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { roomIn } from './land.ts';
import { DAM, DEPTH } from './relief.ts';

const SPLASHES = 16;
const DROPS = 200;
const STREAKS = 170;
const GRAVITY = 5.2;
/** The fall's columns and rows. */
const FALL = { across: 22, down: 44 } as const;
/** What blends hides nothing, so it is drawn after what doesn't. */
const SEEN_THROUGH = { depthWriteEnabled: false, depthCompare: 'less' } as const;

const Splash = d.struct({
  /** Where it started and how long ago, in seconds. */
  start: d.vec4f,
  /** The way it flies, and how far it scatters. */
  push: d.vec4f,
  /** Drop size, 0 for water to 1 for bark and mud, and how long drops last, over the usual. */
  look: d.vec3f,
});
const Air = d.struct({
  /** The cloud's middle, and how hard it rains. */
  cloud: d.vec4f,
  /** The ground below it, the river's share over the lip, and how far the button lies down. */
  ground: d.f32,
  fall: d.f32,
  button: d.f32,
});

const DropCorner = d.struct({ position: d.vec4f, at: d.vec2f, tint: d.vec4f });
const FallCorner = d.struct({ position: d.vec4f, world: d.vec3f, uv: d.vec2f });

const cornerOf = (vertexIndex: number) => {
  'use gpu';
  const x = [-1, 1, -1, -1, 1, 1][vertexIndex] as number;
  const y = [-1, -1, 1, 1, -1, 1][vertexIndex] as number;
  return d.vec2f(d.f32(x), d.f32(y));
};

export function createSpray(
  root: TgpuRoot,
  { time, noise }: { time: TgpuUniform<d.F32>; noise: Inject },
) {
  /** Seconds until the last drop is gone, and whether anything runs over the lip. */
  let flying = 0;
  let falling = false;
  const splashes = root.createUniform(d.arrayOf(Splash, SPLASHES));
  const air = root.createUniform(Air);

  const drops = passes.drawing({
    label: 'drops',
    Vertex: DropCorner,
    at: (vertexIndex: number, instanceIndex: number) => {
      'use gpu';
      const splash = splashes.$[std.intdiv(instanceIndex, DROPS)];
      randf.seed2(d.vec2f(d.f32(instanceIndex) + 0.5, splash.start.x * 3.7));
      // They leave one after another, not in one puff
      const age = splash.start.w - randf.sample() * 0.17;
      const way = randf.onUnitSphere();
      const pace = 0.3 + randf.sample() * 0.9;
      const speed = splash.push.xyz * (0.45 + randf.sample() * 0.75) + way * (splash.push.w * pace);
      const life = (0.45 + randf.sample() * 0.75) * splash.look.z;
      const size =
        splash.look.x *
        (0.14 + std.pow(randf.sample(), 3) * 1.05) *
        std.saturate((1 - age / life) * 3) *
        std.step(0, age);
      const middle = splash.start.xyz + speed * age - d.vec3f(0, GRAVITY * age * age * 0.5, 0);
      const corner = cornerOf(vertexIndex);
      const view = cameras.current.$;
      // Fast water draws out into threads, and chips do not
      const flight = speed - d.vec3f(0, GRAVITY * age, 0);
      const heading = d.vec2f(std.dot(flight, view.right), std.dot(flight, view.up));
      const fast = std.length(heading);
      const long = std.normalize(heading + d.vec2f(1e-4, 0));
      const drawn = size * (1 + fast * 0.8 * (1 - splash.look.y));
      const offset =
        long * (corner.x * drawn) +
        d.vec2f(-long.y, long.x) * (corner.y * size * std.mix(0.55, 1, splash.look.y));
      const world = middle + view.right * offset.x + view.up * offset.y;
      return DropCorner({
        position: cameras.toClip(world),
        at: corner,
        tint: d.vec4f(splash.look.y, randf.sample(), 0, 0),
      });
    },
    cutout: (corner) => {
      'use gpu';
      return std.length(corner.at) > 1;
    },
    pixelOf: (corner) => {
      'use gpu';
      const view = cameras.current.$;
      const z = std.sqrt(std.max(1 - std.dot(corner.at, corner.at), 0));
      const normal = view.right * corner.at.x + view.up * corner.at.y - cameras.forwardOf(view) * z;
      const light = 0.35 + std.saturate(std.dot(normal, shading.towardsSun())) * 0.95;
      const water = std.mix(
        d.vec3f(0.2, 0.55, 1),
        d.vec3f(0.92, 0.97, 1),
        corner.tint.y * 0.8 + 0.2,
      );
      const chip = std.mix(d.vec3f(0.2, 0.1, 0.045), d.vec3f(0.62, 0.38, 0.16), corner.tint.y);
      const glint = std.smoothstep(
        0.93,
        0.99,
        std.dot(normal, std.normalize(d.vec3f(-0.4, 0.75, 0.55))),
      );
      const alpha = std.mix(std.smoothstep(0, 0.5, z) * 0.85, 1, corner.tint.x);
      const color = std.mix(water, chip, corner.tint.x) * (light * alpha);
      const shine = glint * (1 - corner.tint.x) * std.step(0.6, corner.tint.y);
      return d.vec4f(color + shine, std.saturate(alpha + shine));
    },
    blend: {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
    },
    depthStencil: SEEN_THROUGH,
    draw(pass) {
      if (flying > 0) pass.draw(6, SPLASHES * DROPS);
    },
  });

  const rain = passes.drawing({
    label: 'rain',
    only: 'color',
    Vertex: DropCorner,
    at: (vertexIndex: number, instanceIndex: number) => {
      'use gpu';
      randf.seed(d.f32(instanceIndex) + 0.5);
      const place = randf.inUnitCircle() * d.vec2f(0.72, 0.26);
      const shown = std.step(randf.sample(), air.$.cloud.w);
      const down = std.fract(time.$ * (1.5 + randf.sample() * 0.7) + randf.sample());
      const corner = cornerOf(vertexIndex);
      const y = std.mix(air.$.cloud.y - 0.12, air.$.ground, down);
      const length = 0.075 * std.smoothstep(0, 0.12, down);
      const world =
        d.vec3f(air.$.cloud.x + place.x, y + corner.y * length, air.$.cloud.z + place.y) +
        cameras.current.$.right * (corner.x * 0.0055 * shown);
      return DropCorner({ position: cameras.toClip(world), at: corner, tint: d.vec4f() });
    },
    pixelOf: (corner) => {
      'use gpu';
      const alpha = (1 - std.abs(corner.at.x)) * (1 - corner.at.y * corner.at.y) * 0.85;
      return d.vec4f(d.vec3f(0.1, 0.42, 0.95) * alpha, alpha);
    },
    blend: {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
    },
    depthStencil: SEEN_THROUGH,
    draw(pass) {
      pass.draw(6, STREAKS);
    },
  });

  const fall = passes
    .drawing({
      label: 'fall',
      Vertex: FallCorner,
      at: (vertexIndex: number, instanceIndex: number) => {
        'use gpu';
        const corner = cornerOf(vertexIndex) * 0.5 + 0.5;
        const column = d.f32(instanceIndex % FALL.across);
        const row = d.f32(std.intdiv(instanceIndex, FALL.across));
        const uv = (d.vec2f(column, row) + corner) / d.vec2f(FALL.across, FALL.down);
        // Level over the lip or the button's back, then down as thrown
        const lip = DEPTH / 2 + 0.25 + std.sin(std.min(air.$.button, 1.6)) * 0.2;
        const run = std.saturate(uv.y / 0.2);
        const t = std.max(uv.y - 0.2, 0) * 1.35;
        const x =
          (uv.x * 2 - 1) *
          (0.27 + t * 0.12) *
          (0.6 + 0.4 * std.saturate(air.$.fall * 2) + 0.65 * std.saturate(air.$.fall - 0.6));
        const bulge = (1 - (uv.x * 2 - 1) ** 2) * 0.05 * std.saturate(air.$.fall);
        const lump = perlin2d.sample(d.vec2f(uv.x * 5, uv.y * 7 - time.$ * 5)) * 0.035 * run;
        const world = d.vec3f(
          DAM.x + x,
          std.mix(0.13, 0.19, run) - GRAVITY * t * t * 0.5 + bulge + lump,
          std.mix(DEPTH / 2 - 0.09, lip, run) + t * (0.35 + air.$.fall * 0.5) + bulge * 1.4 + lump,
        );
        return FallCorner({ position: cameras.toClip(world), world, uv });
      },
      pixelOf: (corner) => {
        'use gpu';
        const uv = corner.uv;
        const normal = std.normalize(
          std.cross(std.dpdx(corner.world), std.dpdy(corner.world)) * -1,
        );
        const streak =
          perlin2d.sample(d.vec2f(uv.x * 15, uv.y * 4.5 - time.$ * 4.4)) * 0.6 +
          perlin2d.sample(d.vec2f(uv.x * 34, uv.y * 12 - time.$ * 8)) * 0.4;
        const across = std.abs(uv.x * 2 - 1);
        const frayed = across - streak * 0.5 + std.smoothstep(0.3, 0.08, air.$.fall) * 2;
        // It keeps its width and comes apart into strands
        const strands = streak + 0.6 - std.smoothstep(0.35, 1, uv.y) * 1.25;
        const alpha = std.smoothstep(1, 0.93, frayed) * std.smoothstep(0, 0.18, strands);
        const foam = std.smoothstep(
          0.02,
          0.3,
          streak +
            std.smoothstep(0.25, 0.95, uv.y) * 0.45 +
            // It breaks white over the lip
            std.smoothstep(0.14, 0.05, std.abs(uv.y - 0.2)) * 0.32 -
            0.08,
        );
        const view = cameras.towards(cameras.current.$, corner.world);
        const light = 0.55 + 0.6 * std.saturate(std.dot(normal, shading.towardsSun()));
        const body = std.mix(d.vec3f(0.01, 0.33, 0.95), d.vec3f(0.93, 0.97, 1), foam) * light;
        const fresnel = 0.05 + 0.5 * std.pow(1 - std.saturate(std.dot(normal, view)), 4);
        const color = body + roomIn(std.reflect(view * -1, normal)) * (fresnel * 0.6);
        return d.vec4f(color * alpha, alpha);
      },
      blend: {
        color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
        alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
      },
      depthStencil: SEEN_THROUGH,
      draw(pass) {
        if (falling) pass.draw(6, FALL.across * FALL.down);
      },
    })
    .pipe(noise);

  const kept = Array.from({ length: SPLASHES }, () => ({
    start: d.vec4f(0, -50, 0, 99),
    push: d.vec4f(),
    look: d.vec3f(),
  }));
  splashes.write(kept);
  let next = 0;

  return {
    drops,
    rain,
    fall,

    /** Sets the cloud, and what runs over the lip. */
    set(values: d.InferInput<typeof Air>) {
      falling = values.fall > 0.08;
      air.write(values);
    },

    /** Throws up drops at a place, towards `push`, scattered by `scatter`. */
    splash(
      at: readonly [number, number, number],
      push: readonly [number, number, number],
      scatter: number,
      size: number,
      solid = 0,
      lasting = 1,
    ) {
      flying = 1.5;
      const splash = kept[next]!;
      next = (next + 1) % SPLASHES;
      splash.start = d.vec4f(...at, 0);
      splash.push = d.vec4f(...push, scatter);
      splash.look = d.vec3f(size, solid, lasting);
    },
    update(dt: number) {
      if (flying <= 0) return;
      flying -= dt;
      for (const splash of kept) splash.start.w = Math.min(splash.start.w + dt, 99);
      splashes.write(kept);
    },
  };
}

export type Spray = ReturnType<typeof createSpray>;
