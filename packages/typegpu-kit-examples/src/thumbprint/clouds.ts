// Small fair-weather clouds between the glass and the land, to fall past on the way down

import { cameras, passes } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std } from 'typegpu';
import type { DayLight } from './day.ts';
import type { Grain } from './grain.ts';
import { cornerOf, CORE, insideOval, SIZE } from './grid.ts';

const CLOUDS = 15;
const PUFFS = 9;
/** World units above the glass, lowest and highest, higher than the flight over the flood. */
const HEIGHT = d.vec2f(2.7, 5.5);

const Puff = d.struct({ position: d.vec4f, uv: d.vec2f, at: d.vec2f, alpha: d.f32 });

export function createClouds({ day, grain }: { day: DayLight; grain: Grain }) {
  let shown = true;
  const drawing = passes.drawing({
    label: 'clouds',
    Vertex: Puff,
    at: (vertex, instance) => {
      'use gpu';
      const its = day.uniform.$;
      const cloud = d.f32(d.u32(instance / PUFFS));
      randf.seed2(d.vec2f(cloud, 3.7));
      const wide = SIZE * 1.25;
      const drift = d.vec2f(0.12, 0.04) * its.time;
      const start = d.vec2f(randf.sample(), randf.sample()) + drift / wide;
      const middle = (std.fract(start) - 0.5) * wide;
      const height = std.mix(HEIGHT.x, HEIGHT.y, randf.sample());
      const large = 0.3 + randf.sample() * 0.4;
      randf.seed2(d.vec2f(d.f32(instance), 9.1));
      const off = (d.vec2f(randf.sample(), randf.sample()) - 0.5) * d.vec2f(2.6, 1.3) * large;
      const size = large * (0.45 + randf.sample() * 0.5);
      const p = middle + off;
      const at = d.vec3f(p.x, height + randf.sample() * 0.1, p.y);
      const uv = cornerOf(vertex);
      // The cards lie flat like the land, so they pass as the eye tips
      const world = at + d.vec3f(uv.x * size, 0, uv.y * size);
      const eye = cameras.current.$.position;
      const near = std.distance(eye, at);
      // What it stands before, as the eye sees it: neither the lighthouse nor the bare glass
      const over = std.mix(eye, at, eye.y / std.max(eye.y - at.y, 0.1)).xz;
      const alpha =
        day.risen(p) *
        (1 - its.night) *
        std.smoothstep(0.1, 0.8, insideOval(over)) *
        std.smoothstep(1.3, 2.4, std.distance(over, CORE)) *
        std.smoothstep(2.2, 5.5, near) *
        std.smoothstep(HEIGHT.x + 0.1, HEIGHT.y, eye.y);
      return Puff({ position: cameras.toClip(world), uv, at: p + uv * size, alpha });
    },
    pixelOf: ({ uv, at, alpha }) => {
      'use gpu';
      const its = day.uniform.$;
      const p = at * 0.8;
      const lumps = grain.at(p, 2.2, std.dpdx(p), std.dpdy(p));
      const body = std.smoothstep(1, 0.1, std.length(uv) + lumps.x * 0.4 + lumps.y * 0.03);
      const cover = body * alpha * 0.7;
      const color = its.sunColor * 0.34 + its.zenith * 0.6 + its.horizon * 0.35;
      return d.vec4f(color * (0.9 + lumps.x * 0.25) * cover, cover);
    },
    blend: {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
      alpha: { srcFactor: 'zero', dstFactor: 'one' },
    },
    depthStencil: { depthWriteEnabled: false, depthCompare: 'less-equal' },
    draw: (pass) => {
      if (shown) pass.draw(6, CLOUDS * PUFFS);
    },
  });
  return {
    drawing,
    /** Whether there is a country for them to float over. */
    show(value: boolean) {
      shown = value;
    },
  };
}
