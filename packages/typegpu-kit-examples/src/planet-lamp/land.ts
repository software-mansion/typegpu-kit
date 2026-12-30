import type { Frame } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import type { Stage } from './stage.ts';

/** Planets by their place in `PLANETS`, for shaders. */
export const [EARTH, MARS, TWIN, TITAN] = [0, 1, 2, 3];
/** Where the lander stands, on its flat patch. */
export const LANDER = d.vec2f(0.3, 0.36);
const SIZE = 384;

const heap = (p: d.v2f) => {
  'use gpu';
  let sum = d.f32(0);
  let size = d.f32(0.5);
  let at = d.vec2f(p);
  for (let i = d.u32(0); i < 5; i++) {
    sum += perlin2d.sample(at) * size;
    at = d.vec2f(at.x * 1.6 + at.y * 1.2, at.y * 1.6 - at.x * 1.2) + 3.7;
    size *= 0.5;
  }
  return sum;
};

const ridges = (p: d.v2f) => {
  'use gpu';
  let sum = d.f32(0);
  let size = d.f32(0.5);
  let at = d.vec2f(p);
  for (let i = d.u32(0); i < 5; i++) {
    const crest = 1 - std.abs(perlin2d.sample(at)) * 1.6;
    sum += crest * crest * size;
    at = d.vec2f(at.x * 1.6 + at.y * 1.2, at.y * 1.6 - at.x * 1.2) + 7.1;
    size *= 0.48;
  }
  return sum;
};

/** Height of the land from 0 to 1, over a square two units wide. The sun sets at -y. */
const shapeOf = (p: d.v2f, planet: number) => {
  'use gpu';
  const across = std.abs(p.x + 0.1);
  // Valleys open towards the sun, so it sets between hills
  const sides = std.smoothstep(0.14, 0.75, across + p.y * 0.12);
  const far = std.smoothstep(0.5, -0.7, p.y);
  if (planet === EARTH) {
    const hills = ridges(p * 1.9 + 4.2) - 0.52;
    return std.max(
      hills * sides * (0.45 + far * 0.7) * 1.25 + heap(p * 5) * 0.03 * sides - 0.02,
      0,
    );
  }
  if (planet === MARS) {
    const mesa = std.smoothstep(0.02, 0.2, heap(p * 1.7 + 11.3));
    const dune = 1 - std.abs(std.sin((p.y + heap(p * 1.4) * 0.45) * 13));
    return mesa * sides * (0.28 + far * 0.42) + dune * 0.045 + heap(p * 9) * 0.03 + 0.04;
  }
  if (planet === TWIN) {
    const puff = 1 - std.abs(heap(p * 1.5 + 2.2)) * 2;
    return puff * puff * 0.17 + sides * 0.24 * (0.6 + heap(p * 2.2)) + 0.02;
  }
  if (planet === TITAN) {
    const shore = heap(p * 1.8 + 31.4) + sides * 0.42 - 0.2;
    return std.max(shore * 0.6 + heap(p * 8) * 0.04, 0);
  }
  const plates = std.smoothstep(0, 0.09, std.abs(perlin2d.sample(p * 5.5 + heap(p * 3) * 0.7)));
  const cone = std.max(0.62 - std.length((p - d.vec2f(-0.52, -0.5)) * d.vec2f(1, 1.2)) * 1.35, 0);
  return cone * 0.95 + plates * 0.05 + heap(p * 6) * 0.05 + 0.03;
};

const heightOf = (p: d.v2f, planet: number) => {
  'use gpu';
  const flat = std.smoothstep(0.13, 0.26, std.length(p - LANDER));
  return std.mix(0.035, std.saturate(shapeOf(p, planet)), flat);
};

/** A planet's landscape: its height, slope and grit, baked when the planet changes. */
export function createLand(root: TgpuRoot, stage: TgpuUniform<typeof Stage>) {
  const land = root
    .createTexture({ size: [SIZE, SIZE], format: 'rgba16float' })
    .$usage('storage', 'sampled');
  const landView = land.createView();
  const landOut = land.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const bake = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= SIZE || gid.y >= SIZE) return;
    const p = ((d.vec2f(gid.xy) + 0.5) / SIZE) * 2 - 1;
    const planet = stage.$.planet;
    const e = 2 / SIZE;
    const height = heightOf(p, planet);
    const slope = d.vec2f(
      heightOf(p + d.vec2f(e, 0), planet) - height,
      heightOf(p + d.vec2f(0, e), planet) - height,
    );
    std.textureStore(landOut.$, gid.xy, d.vec4f(height, slope / e, heap(p * 14)));
  });
  const bakePipeline = root.createComputePipeline({ compute: bake });

  let stale = true;

  return {
    /** Height in x, slope in y and z and grit in w, at a point from -1 to 1. */
    at: (p: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(landView.$, smooth.$, p * 0.5 + 0.5, 0);
    },
    /** The planet's land bakes in the next `record`. */
    renew() {
      stale = true;
    },
    record(frame: Frame) {
      if (!stale) return;
      stale = false;
      const pass = frame.encoder.beginComputePass();
      bakePipeline.with(pass).dispatchWorkgroups(SIZE / 8, SIZE / 8);
      pass.end();
    },
  };
}

export type Land = ReturnType<typeof createLand>;
