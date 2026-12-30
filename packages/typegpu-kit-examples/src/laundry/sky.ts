// The sky over the roofs: blue above, warm around a low sun, with a few clouds

import { passes, cameras } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std } from 'typegpu';
import { hexToLinearRgb } from './colours.ts';

/** Towards the sun, low over the roofs behind the washing. */
export const SUN = d.vec3f(0.21, 0.36, -0.91);
const length = Math.hypot(SUN.x, SUN.y, SUN.z);
const SUNWARD = d.vec3f(SUN.x / length, SUN.y / length, SUN.z / length);

const ZENITH = hexToLinearRgb('#1f6fd6');
const MIDDLE = hexToLinearRgb('#5fb0ee');
const HORIZON = hexToLinearRgb('#ffdcae');
const GLOW = hexToLinearRgb('#ffc474');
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

const Far = d.struct({ position: d.vec4f, ndc: d.vec2f });

/** Fills what nothing else covers. */
export const sky = passes.drawing({
  Vertex: Far,
  at: (vertexIndex: number) => {
    'use gpu';
    const corner = passes.fullScreen.at(vertexIndex, 0);
    return Far({ position: d.vec4f(corner.position.xy, 1, 1), ndc: corner.position.xy });
  },
  pixelOf: (far) => {
    'use gpu';
    return d.vec4f(skyOf(cameras.rayOf(cameras.current.$, far.ndc).direction), 1);
  },
  draw: (pass) => pass.draw(3),
  depthStencil: { depthCompare: 'less-equal', depthWriteEnabled: false },
  only: 'color',
  label: 'sky',
});
