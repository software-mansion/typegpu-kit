// The sky over the roofs: blue above, warm around a low sun, with a few clouds

import { passes, cameras } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std } from 'typegpu';
import { hexToLinearRgb } from './colours.ts';

/** Towards the sun, low over the roofs behind the washing. */
export const SUN = d.vec3f(0.075, 0.215, -0.97);
const length = Math.hypot(SUN.x, SUN.y, SUN.z);
const SUNWARD = d.vec3f(SUN.x / length, SUN.y / length, SUN.z / length);

const ZENITH = hexToLinearRgb('#1f6fd6');
const MIDDLE = hexToLinearRgb('#5fb0ee');
const HORIZON = hexToLinearRgb('#ffdcae');
const GLOW = hexToLinearRgb('#ffc474');
const SHALLOW = hexToLinearRgb('#7cc3d6');
const DEEP = hexToLinearRgb('#1d7fae');
const CLOUD = hexToLinearRgb('#fff1dd');

/** The air's light from a direction, without clouds or the sun's disc. */
export const airOf = (direction: d.v3f) => {
  'use gpu';
  const up = std.saturate(direction.y * 1.5 + 0.06);
  const blue = std.mix(MIDDLE, ZENITH, std.smoothstep(0.15, 0.95, up));
  const clear = std.mix(HORIZON, blue, std.smoothstep(0, 0.3, up));
  const near = std.saturate(std.dot(direction, SUNWARD));
  return clear + GLOW * (near ** 9 * 0.35 + near ** 90 * 0.9);
};

const cloudOf = (direction: d.v3f) => {
  'use gpu';
  const p = direction.xz * (1.6 / (std.max(direction.y, 0.02) + 0.3)) + d.vec2f(1.3, 0.4);
  const big = perlin2d.sample(p * 1.5) + perlin2d.sample(p * 3.1 + 5) * 0.55;
  const small = perlin2d.sample(p * 7 + 2) * 0.28 + perlin2d.sample(p * 15) * 0.14;
  const shape = std.smoothstep(0.16, 0.75, big + small);
  return shape * std.smoothstep(0.03, 0.2, direction.y);
};

export const skyOf = (direction: d.v3f) => {
  'use gpu';
  const near = std.saturate(std.dot(direction, SUNWARD));
  const air = airOf(direction);
  const cloud = cloudOf(direction);
  // Thin edges turned to the sun shine
  const lit = CLOUD * (0.95 + near ** 12 * 1.6 * (1 - cloud * 0.6));
  const disc = std.smoothstep(0.99925, 0.9996, near) * (1 - cloud * 0.8);
  return std.mix(air, lit, cloud * 0.72) + d.vec3f(1, 0.82, 0.55) * (disc * 26);
};

/** The sea at the end of the street, `eye` metres below, with the sun's road on its waves. */
const seaOf = (direction: d.v3f, time: number) => {
  'use gpu';
  const down = std.max(-direction.y, 0.004);
  const p = direction.xz * (14 / down);
  const far = std.saturate(down * 9);
  // Waves too small to see far out are left to the glitter's width
  const waves =
    perlin2d.sample(p * d.vec2f(0.11, 0.3) + d.vec2f(time * 0.12, time * 0.2)) +
    perlin2d.sample(p * d.vec2f(0.31, 0.83) - d.vec2f(time * 0.21, 0)) * 0.7;
  const water = std.mix(SHALLOW, DEEP, std.saturate(far + waves * 0.22));
  const off = std.atan2(direction.x, -direction.z) - std.atan2(SUNWARD.x, -SUNWARD.z);
  const road = std.exp(-off * off * 38);
  const spark = std.smoothstep(0.28, 0.75, waves) * std.saturate(far * 2);
  return water + GLOW * (road * (0.55 + spark * 5));
};

const Far = d.struct({ position: d.vec4f, ndc: d.vec2f });

/** Fills what nothing else covers. `seconds` moves the waves. */
export const createSky = (seconds: { readonly $: number }) =>
  passes.drawing({
    Vertex: Far,
    at: (vertexIndex: number) => {
      'use gpu';
      const corner = passes.fullScreen.at(vertexIndex, 0);
      return Far({ position: d.vec4f(corner.position.xy, 1, 1), ndc: corner.position.xy });
    },
    pixelOf: (far) => {
      'use gpu';
      const direction = cameras.rayOf(cameras.current.$, far.ndc).direction;
      const shore = std.smoothstep(-0.0012, 0.0012, direction.y);
      return d.vec4f(std.mix(seaOf(direction, seconds.$), skyOf(direction), shore), 1);
    },
    draw: (pass) => pass.draw(3),
    depthStencil: { depthCompare: 'less-equal', depthWriteEnabled: false },
    only: 'color',
    label: 'sky',
  });
