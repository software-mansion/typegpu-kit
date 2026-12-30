// Drops thrown up where the flood runs fast and shallow, and where it falls through the dam

import { cameras, passes } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { DayLight } from './day.ts';
import { cornerOf, CORE, insideOval, PERIOD, SIZE } from './grid.ts';
import type { LandSurface } from './surface.ts';
import { DAM } from './water.ts';

const DROPS = 16384;
/** The share of drops that look for a place at the dam, and tries each drop has a frame. */
const AT_DAM = 0.45;
const TRIES = 3;
/** The share of drops that are puffs of mist. */
const MIST = 0.1;
const GRAVITY = 5;
/** Seconds of a drop's path that its streak shows. */
const SHUTTER = 0.014;

const Drop = d.struct({ at: d.vec3f, left: d.f32, going: d.vec3f, size: d.f32 });
const Card = d.struct({ position: d.vec4f, uv: d.vec2f, light: d.f32, thick: d.f32 });

export function createSpray(
  root: TgpuRoot,
  { surface, day }: { surface: LandSurface; day: DayLight },
) {
  const buffer = root.createBuffer(d.arrayOf(Drop, DROPS)).$usage('storage');
  const drops = buffer.as('mutable');
  const seen = buffer.as('readonly');
  const pace = root.createUniform(d.f32);
  /** The share of drops that may rise. */
  const rise = root.createUniform(d.f32);

  const fly = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [64],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      const drop = Drop(drops.$[gid.x]);
      if (drop.left > 0) {
        drop.going.y -= GRAVITY * pace.$;
        drop.at += drop.going * pace.$;
        drop.left -= pace.$;
        if (drop.at.y < surface.heightAt(drop.at.xz) - 0.01) {
          drop.left = 0;
        }
        drops.$[gid.x] = Drop(drop);
        return;
      }
      randf.seed2(d.vec2f(d.f32(gid.x), day.uniform.$.time));
      // As many rise in a second at any frame rate
      if (randf.sample() > rise.$ * std.min(1, pace.$ * 60)) {
        return;
      }
      for (let i = 0; i < TRIES; i++) {
        let p = (d.vec2f(randf.sample(), randf.sample()) - 0.5) * SIZE;
        if (randf.sample() < AT_DAM) {
          const turn = DAM.angle + (randf.sample() - 0.5) * 1.1;
          p =
            CORE +
            d.vec2f(std.cos(turn), std.sin(turn)) * (PERIOD * (0.35 + randf.sample() * 0.95));
        }
        const shape = surface.shapeAt(p);
        const depth = shape.y - shape.x;
        const speed = std.length(shape.zw);
        if (
          depth > 0.012 &&
          depth < 0.32 &&
          speed > 1.25 + randf.sample() * 1.2 &&
          insideOval(p) > 0.1
        ) {
          const mist = randf.sample() < MIST;
          const up = 0.25 + randf.sample() * 0.32 * std.min(speed, 3.2);
          const aside = d.vec2f(randf.sample(), randf.sample()) - 0.5;
          drops.$[gid.x] = Drop({
            at: d.vec3f(p.x, shape.y, p.y),
            going: d.vec3f(shape.z * 0.7 + aside.x * 0.5, up, shape.w * 0.7 + aside.y * 0.5),
            left: 0.25 + randf.sample() * 0.4,
            size: std.select(
              0.0016 + randf.sample() ** 5 * 0.01,
              0.03 + randf.sample() * 0.03,
              mist,
            ),
          });
          return;
        }
      }
    }),
  });

  let shown = true;
  const drawing = passes.drawing({
    label: 'spray',
    Vertex: Card,
    at: (vertex, instance) => {
      'use gpu';
      const drop = Drop(seen.$[instance]);
      const uv = cornerOf(vertex);
      const p = drop.at.xz;
      // Drawn from where the drop was to where it is, as a shutter would see it
      const now = d.vec3f(p.x, drop.at.y * day.tall(p), p.y);
      const head = cameras.toClip(now);
      const tail = cameras.toClip(now - drop.going * SHUTTER);
      const view = passes.viewport.$;
      const shape = d.vec2f(view.size.x / view.size.y, 1);
      const along = (head.xy / head.w - tail.xy / tail.w) * shape;
      const axis = std.normalize(along + d.vec2f(1e-5, 0));
      const side = d.vec2f(-axis.y, axis.x);
      const size =
        drop.size * std.saturate(drop.left * 6) * std.step(1e-4, drop.left) * day.risen(p) * 1.6;
      const end = std.mix(tail, head, uv.x * 0.5 + 0.5);
      const spread = ((axis * uv.x + side * uv.y) * size) / shape;
      const light = surface.lightAt(p).x;
      const thick = std.select(0.65, 0.09, drop.size > 0.02);
      return Card({ position: d.vec4f(end.xy + spread, end.zw), uv, light, thick });
    },
    pixelOf: ({ uv, light, thick }) => {
      'use gpu';
      const its = day.uniform.$;
      const alpha = std.smoothstep(1, 0.2, std.length(uv)) * thick;
      const color =
        its.sunColor * (light * 0.75 * std.max(its.sun.y, 0.15)) +
        its.zenith * 0.6 +
        its.horizon * 0.35;
      return d.vec4f(color * alpha, alpha);
    },
    blend: {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
      alpha: { srcFactor: 'zero', dstFactor: 'one' },
    },
    depthStencil: { depthWriteEnabled: false, depthCompare: 'less-equal' },
    draw: (pass) => {
      if (shown) pass.draw(6, DROPS);
    },
  });

  return {
    drawing,
    /** Whether there is water for it to rise from. */
    show(value: boolean) {
      shown = value;
    },
    /** Moves the drops `dt` seconds on, and lets a `share` of them rise. */
    prepare(pass: TgpuComputePass, dt: number, share: number) {
      pace.write(dt);
      rise.write(share);
      fly.with(pass).dispatchWorkgroups(DROPS / 64);
    },
  };
}
