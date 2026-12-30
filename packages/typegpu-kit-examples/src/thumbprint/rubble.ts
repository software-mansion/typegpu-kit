// The dam's blocks, thrown into the last ring by the flood that breaks it

import { cameras, passes } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { DayLight } from './day.ts';
import { CORE, PERIOD } from './grid.ts';
import { STONE } from './masonry.ts';
import type { LandSurface } from './surface.ts';
import { LAMP } from './terrain.ts';
import { DAM } from './water.ts';

const COUNT = 128;
const GRAVITY = 5;
/** Half a block's length, height and depth in world units, and seconds until the last one falls. */
const BLOCK = d.vec3f(0.032, 0.02, 0.024);
const LAST = 0.45;
/** The stones that fall first, and how long before the rest. */
const LOOSE = { count: 5, early: 0.42 };

const Block = d.struct({
  at: d.vec3f,
  /** Its size, 0 while it still stands in the wall. */
  size: d.f32,
  going: d.vec3f,
  /** How far it has tumbled, in radians. */
  turn: d.f32,
});
const Solid = d.struct({ position: d.vec4f, normal: d.vec3f, foot: d.vec2f, tone: d.f32 });

/** A point turned by `angle` about an axis. */
const turned = (p: d.v3f, axis: d.v3f, angle: number) => {
  'use gpu';
  const c = std.cos(angle);
  return p * c + std.cross(axis, p) * std.sin(angle) + axis * (std.dot(axis, p) * (1 - c));
};

export function createRubble(
  root: TgpuRoot,
  { surface, day }: { surface: LandSurface; day: DayLight },
) {
  const buffer = root.createBuffer(d.arrayOf(Block, COUNT)).$usage('storage');
  const blocks = buffer.as('mutable');
  const seen = buffer.as('readonly');
  /** The seconds that pass, and those since the dam broke. */
  const pace = root.createUniform(d.vec2f);
  let shown = false;

  const tumble = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [COUNT],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      const dt = pace.$.x;
      const block = Block(blocks.$[gid.x]);
      randf.seed2(d.vec2f(d.f32(gid.x), 5.3));
      const across = randf.sample() * 2 - 1;
      const waits = std.abs(across) * LAST + randf.sample() * 0.12;
      const early = -LOOSE.early * (1 - d.f32(gid.x) / LOOSE.count);
      const falls = std.select(waits, early, gid.x < LOOSE.count);
      if (pace.$.y < falls) {
        block.size = 0;
      } else if (block.size === 0) {
        const out = d.vec2f(Math.cos(DAM.angle), Math.sin(DAM.angle));
        const side = d.vec2f(-out.y, out.x);
        const p = CORE + out * (PERIOD * (0.95 + randf.sample() * 0.5)) + side * (across * 0.22);
        const rush = 0.7 + randf.sample() * 1.3;
        const aside = across * 0.35 + randf.sample() * 0.3 - 0.15;
        block.at = d.vec3f(p.x, -0.32 + randf.sample() * 0.34, p.y);
        block.going = d.vec3f(
          side.x * aside - out.x * rush,
          0.1 + randf.sample() * 0.65,
          side.y * aside - out.y * rush,
        );
        block.turn = randf.sample() * 6;
        block.size = 0.5 + randf.sample() * 0.55;
      } else {
        const here = surface.shapeAt(block.at.xz);
        block.going.y -= GRAVITY * dt;
        if (here.y > block.at.y) {
          // The flood drags a block along while it sinks
          const drag = 1 - std.exp(-dt * 4);
          block.going += (d.vec3f(here.z * 0.6, -0.35, here.w * 0.6) - block.going) * drag;
        }
        const next = block.at + block.going * dt;
        const ground = surface.groundAt(next.xz);
        if (ground > block.at.y + 0.06) {
          // Off the rock and the walls it bounces
          block.going = block.going * d.vec3f(-0.3, 1, -0.3);
        } else {
          block.at = d.vec3f(next);
        }
        const rest = surface.groundAt(block.at.xz) + BLOCK.y * 0.6;
        if (block.at.y < rest) {
          // It slides off what is steep, and stops where the ground is level
          const p = block.at.xz;
          const e = 0.03;
          const fall = d
            .vec2f(
              surface.groundAt(p - d.vec2f(e, 0)) - surface.groundAt(p + d.vec2f(e, 0)),
              surface.groundAt(p - d.vec2f(0, e)) - surface.groundAt(p + d.vec2f(0, e)),
            )
            .div(2 * e);
          const steep = std.min(std.length(fall), 2);
          const slows = std.exp(-dt * std.mix(7, 1, std.saturate(steep)));
          const slid = block.going.xz * slows + fall * (dt * 2.5 * std.step(0.3, steep));
          block.at.y = rest;
          block.going = d.vec3f(slid.x, std.abs(block.going.y) * 0.25, slid.y);
        }
        block.turn += std.length(block.going.xz) * dt * 9;
      }
      blocks.$[gid.x] = Block(block);
    }),
  });

  const drawing = passes.drawing({
    label: 'rubble',
    Vertex: Solid,
    at: (vertex, instance) => {
      'use gpu';
      const block = Block(seen.$[instance]);
      randf.seed2(d.vec2f(d.f32(instance), 1.9));
      const axis = std.normalize(
        d.vec3f(randf.sample(), randf.sample(), randf.sample()) - 0.5 + d.vec3f(0, 1e-3, 0),
      );
      // Six faces of two triangles, each face turned out of the one before
      const face = d.u32(vertex / 6);
      const k = vertex % 6;
      const u = d.f32((d.u32(0x32) >>> k) & 1) * 2 - 1;
      const v = d.f32((d.u32(0x2c) >>> k) & 1) * 2 - 1;
      const way = std.select(d.f32(-1), 1, face < 3);
      let corner = d.vec3f(u * way, v, way);
      let normal = d.vec3f(0, 0, way);
      if (face % 3 === 1) {
        corner = corner.zxy;
        normal = normal.zxy;
      } else if (face % 3 === 2) {
        corner = corner.yzx;
        normal = normal.yzx;
      }
      const p = block.at.xz;
      const middle = d.vec3f(p.x, block.at.y * day.tall(p), p.y);
      const size = BLOCK * (block.size * day.risen(p));
      return Solid({
        position: cameras.toClip(middle + turned(corner * size, axis, block.turn)),
        normal: turned(normal, axis, block.turn),
        foot: p,
        tone: 0.8 + randf.sample() * 0.5,
      });
    },
    pixelOf: ({ normal, foot, tone }) => {
      'use gpu';
      const its = day.uniform.$;
      const facing = std.saturate(std.dot(std.normalize(normal), its.sun) * 0.9 + 0.1);
      const sky = std.mix(its.horizon, its.zenith, 0.5 + 0.5 * normal.y) * 0.5;
      const lit =
        its.sunColor * (facing * std.max(surface.lightAt(foot).x, 0.35)) +
        sky +
        LAMP * (its.night * day.lit(foot) * 0.3);
      return d.vec4f(STONE * (tone * 0.88) * lit, 1);
    },
    draw: (pass) => {
      if (shown) pass.draw(36, COUNT);
    },
  });

  return {
    drawing,
    /** Moves the blocks `dt` seconds on, `since` the dam broke, below 0 before it does. */
    prepare(pass: TgpuComputePass, dt: number, since: number) {
      shown = since > -LOOSE.early;
      pace.write(d.vec2f(dt, since));
      tumble.with(pass).dispatchWorkgroups(1);
    },
    /** Whether they lie on the land, which they do not while the glyph lies flat. */
    show(value: boolean) {
      shown &&= value;
    },
  };
}
