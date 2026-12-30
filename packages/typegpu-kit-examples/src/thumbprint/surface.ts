// What the water leaves for the eye each frame: its level, foam and silt carried along the flow,
// the wet ground it touched, and the sun and sky that reach each cell

import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { DayLight } from './day.ts';
import { CELLS, GRID, indexOf, insideOval, perCell, pointOf, sweep, uvOf } from './grid.ts';
import type { Print } from './print.ts';
import type { Water } from './water.ts';

/** The least depth that shows as water rather than wet ground, and its share of a cliff's drop. */
const SHOWN = 0.0035;
const CLIFF = 0.3;
/** The most foam on a front and where the water tears, thin enough to break into lace. */
const FRONT = 0.5;
const TORN = 0.72;
/** Steps towards the sun, and the first one's length in world units. */
const SHADOW = { steps: 22, first: 0.018, growth: 1.13, soft: 0.05 };
const AROUND = 8;
const REACH = [0.05, 0.13, 0.28];

export function createSurface(root: TgpuRoot, water: Water, print: Print, day: DayLight) {
  const texture = () =>
    root
      .createTexture({ size: [GRID.x, GRID.z], format: 'rgba16float' })
      .$usage('sampled', 'storage');
  const [shape, traces, carried, light] = [texture(), texture(), texture(), texture()];
  const sampled = d.texture2d(d.f32);
  const stored = d.textureStorage2d('rgba16float', 'write-only');
  const shapeRead = shape.createView(sampled);
  const shapeWrite = shape.createView(stored);
  const tracesRead = traces.createView(sampled);
  const tracesWrite = traces.createView(stored);
  const carriedRead = carried.createView(sampled);
  const carriedWrite = carried.createView(stored);
  const lightRead = light.createView(sampled);
  const lightWrite = light.createView(stored);
  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const pace = root.createUniform(d.f32);
  /** 0 while new ground is laid, which has no traces of the last flood. */
  const kept = root.createUniform(d.f32);

  const gather = root.createComputePipeline({
    compute: perCell(({ gid }) => {
      'use gpu';
      const index = indexOf(gid.x, gid.y);
      const cell = d.vec2f(water.cells.$[index]);
      const p = pointOf(gid.xy);
      // The ground is shown smoothed over its cells. Water beside dry ground carries its level on
      // under it, for a crisp shore
      let ground = d.f32(0);
      let lowest = d.f32(cell.x);
      let highest = d.f32(cell.x);
      let weight = d.f32(0);
      let sum = d.f32(0);
      let found = d.f32(0);
      for (let y = -1; y <= 1; y++) {
        for (let x = -1; x <= 1; x++) {
          const near = d.vec2i(gid.xy) + d.vec2i(x, y);
          if (near.x >= 0 && near.y >= 0 && near.x < GRID.x && near.y < GRID.z) {
            const other = d.vec2f(water.cells.$[indexOf(d.u32(near.x), d.u32(near.y))]);
            const share = d.f32((2 - std.abs(x)) * (2 - std.abs(y)));
            ground += other.x * share;
            weight += share;
            lowest = std.min(lowest, other.x);
            highest = std.max(highest, other.x);
            if (other.y > 0.02) {
              sum += other.x + other.y;
              found += 1;
            }
          }
        }
      }
      ground /= weight;
      const wet = cell.y > SHOWN + (highest - lowest) * CLIFF;
      let level = cell.x + cell.y;
      if (!wet) {
        level = ground - 0.03;
        if (found > 0) {
          // Against a cliff the shore lies inside the cell
          const steep = std.smoothstep(0.02, 0.05, highest - lowest);
          level = std.min(sum / found, ground - 0.002 + steep * 0.2);
        }
      }
      let left = d.f32(0);
      let up = d.f32(0);
      if (gid.x > 0) {
        left = water.discharge.$[index - 1].x;
      }
      if (gid.y > 0) {
        up = water.discharge.$[index - GRID.x].y;
      }
      const out = d.vec2f(water.discharge.$[index]);
      let velocity = ((d.vec2f(left, up) + out) * 0.5) / std.max(cell.y, 0.01);
      const speed = std.length(velocity);
      velocity *= std.min(1, 4 / std.max(speed, 1e-3));

      const before = std.textureSampleLevel(tracesRead.$, linear.$, uvOf(p - velocity * pace.$), 0);
      const damp = std.textureLoad(tracesRead.$, gid.xy, 0).y;
      const slow = std.exp(-pace.$ * 0.09);
      let foam = before.z * std.exp(-pace.$ * 1.5);
      let silt = before.w * std.exp(-pace.$ * 0.5);
      if (wet) {
        // Foam rides the front, where water is shallow, fast and new to the ground
        const fresh = std.saturate(1 - damp) * std.smoothstep(0.15, 0.8, speed);
        const torn = std.smoothstep(1.2, 2.4, speed) * std.smoothstep(0.32, 0.06, cell.y);
        const front = std.max(foam, std.min(FRONT, foam + fresh * pace.$ * 11));
        foam = std.max(front, std.min(TORN, front + torn * pace.$ * 6));
        silt = std.saturate(silt + fresh * pace.$ * 40 + torn * pace.$ * 1.5);
      } else {
        foam *= std.exp(-pace.$ * 5);
      }
      const moist = std.select(damp * slow, std.min(1, damp + pace.$ * 7), cell.y > 0.0012);
      std.textureStore(shapeWrite.$, gid.xy, d.vec4f(ground, level, velocity));
      const ridge = std.textureLoad(print.ridges.$, gid.xy, 0).x;
      std.textureStore(carriedWrite.$, gid.xy, d.vec4f(ridge, d.vec3f(moist, foam, silt) * kept.$));
    }),
  });

  const heightAt = (p: d.v2f) => {
    'use gpu';
    const there = std.textureSampleLevel(shapeRead.$, linear.$, uvOf(p), 0);
    return std.max(there.x, there.y);
  };

  const lighten = root.createComputePipeline({
    compute: perCell(({ gid }) => {
      'use gpu';
      std.textureStore(tracesWrite.$, gid.xy, std.textureLoad(carriedRead.$, gid.xy, 0));
      const p = pointOf(gid.xy);
      if (insideOval(p) < -0.05) {
        std.textureStore(lightWrite.$, gid.xy, d.vec4f(1, 1, 0, 0));
        return;
      }
      const here = std.textureLoad(shapeRead.$, gid.xy, 0);
      const base = std.max(here.x, here.y) + 0.012;
      const sun = d.vec3f(day.uniform.$.sun);
      const flat = std.length(sun.xz);
      const heading = sun.xz / flat;
      const climb = sun.y / flat / day.uniform.$.hills;
      let sunny = d.f32(1);
      let far = d.f32(SHADOW.first);
      let stride = d.f32(SHADOW.first);
      for (let i = 0; i < SHADOW.steps; i++) {
        const above = base + far * climb - heightAt(p + heading * far);
        sunny = std.min(sunny, 0.5 + (above / (SHADOW.soft * (0.12 + far))) * 0.5);
        stride *= SHADOW.growth;
        far += stride;
      }
      let closed = d.f32(0);
      for (const side of tgpu.unroll(std.range(AROUND))) {
        const angle = (side / AROUND) * Math.PI * 2;
        const to = d.vec2f(Math.cos(angle), Math.sin(angle));
        let steep = d.f32(0);
        for (const reach of tgpu.unroll(REACH)) {
          steep = std.max(steep, (heightAt(p + to * reach) - base) / reach);
        }
        closed += steep / std.sqrt(1 + steep * steep);
      }
      const open = 1 - closed / AROUND;
      std.textureStore(
        lightWrite.$,
        gid.xy,
        d.vec4f(std.smoothstep(0, 1, std.saturate(sunny)), open * open, 0, 0),
      );
    }),
  });

  /** A texture smoothed by a quadratic B-spline, so cells never show as facets. */
  const smooth = (view: d.texture2d<d.F32>, p: d.v2f) => {
    'use gpu';
    const at = (p / d.vec2f(GRID.x / CELLS, GRID.z / CELLS) + 0.5) * d.vec2f(GRID.x, GRID.z);
    const low = at - 0.25;
    const high = at + 0.25;
    const size = d.vec2f(GRID.x, GRID.z);
    return (
      (std.textureSampleLevel(view, linear.$, low / size, 0) +
        std.textureSampleLevel(view, linear.$, d.vec2f(high.x, low.y) / size, 0) +
        std.textureSampleLevel(view, linear.$, d.vec2f(low.x, high.y) / size, 0) +
        std.textureSampleLevel(view, linear.$, high / size, 0)) *
      0.25
    );
  };

  return {
    /** Ground height, water level and velocity at a point. */
    shapeAt: (p: d.v2f) => {
      'use gpu';
      return smooth(shapeRead.$, p);
    },
    /** The same at a cell, for vertices. */
    shapeOf: (cell: d.v2u) => {
      'use gpu';
      return std.textureLoad(shapeRead.$, cell, 0);
    },
    /** Ridge, wetness, foam and silt at a point. */
    tracesAt: (p: d.v2f) => {
      'use gpu';
      return smooth(tracesRead.$, p);
    },
    /** The sun and the sky let through at a point. */
    lightAt: (p: d.v2f) => {
      'use gpu';
      return smooth(lightRead.$, p);
    },
    heightAt,
    /** The ground's height at a point, from one tap. */
    groundAt: (p: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(shapeRead.$, linear.$, uvOf(p), 0).x;
    },
    /** Follows the water over `dt` seconds of its flow, from nothing where ground is `laid`. */
    prepare(pass: TgpuComputePass, dt: number, laid: boolean) {
      pace.write(dt);
      kept.write(laid ? 0 : 1);
      sweep(pass, gather);
      sweep(pass, lighten);
    },
  };
}
export type LandSurface = ReturnType<typeof createSurface>;
