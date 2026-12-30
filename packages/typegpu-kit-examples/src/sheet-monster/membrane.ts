import { bindings, targets } from '@typegpu/kit';
import {
  common,
  d,
  std,
  tgpu,
  type TgpuCommandEncoder,
  type TgpuRoot,
  type TgpuUniform,
} from 'typegpu';
import { LEFT, type Page, type PageSize, PITCH, ROW, TOP } from './layout.ts';

/** Texels across and down a slot, about 4 points each. */
const FINE = { x: 2, y: 4 };
/** Texels the blur reaches to each side. */
const REACH = 22;
/** Spread of the sheet over the creature, and of its shadow, in texels. */
const TIGHT = 3.4;
const WIDE = 9;
/** Points the sheet rises on the page at a height of 1, and how much it swells over a slope. */
const RISE = 46;
const SWELL = 230;

/** A sampled target that follows the page's slots. */
export type Picture = targets.Target<{ format: 'rgba16float'; sampled: true }>;

/** The sheet as a stretched skin: the creature's height, blurred, lifts and spreads it. */
export function createMembrane(
  root: TgpuRoot,
  options: {
    page: TgpuUniform<typeof Page>;
    /** The page's size, read each frame. */
    size: () => PageSize;
    /** The creature's picture. */
    picture: Picture;
  },
) {
  const { page, size, picture } = options;
  const source = {
    get width() {
      return size().across * FINE.x;
    },
    get height() {
      return size().down * FINE.y;
    },
  };
  const kept = { format: 'rgba16float', sampled: true } as const;
  const skins = targets.create(root, source, { across: kept, skin: kept });
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const blur = (first: boolean) => {
    const from = first ? picture : skins.across;
    const to = first ? skins.across : skins.skin;
    const read = bindings.share(root, [from]);
    const pipeline = root.pipe(read.inject()).createRenderPipeline({
      vertex: common.fullScreenTriangle,
      fragment: tgpu.fragmentFn({ in: { uv: d.vec2f }, out: d.vec4f })(({ uv }) => {
        'use gpu';
        const grid = d.vec2f(page.$.slots) * d.vec2f(FINE.x, FINE.y);
        const step = (first ? d.vec2f(1, 0) : d.vec2f(0, 1)) / grid;
        let sum = d.vec4f();
        let weights = d.vec4f();
        for (let k = -REACH; k <= REACH; k++) {
          const far = d.f32(k);
          const at = uv + step * far;
          const near = std.exp((-far * far) / (2 * TIGHT * TIGHT));
          const wide = std.exp((-far * far) / (2 * WIDE * WIDE));
          const weight = d.vec4f(near, wide, near, 0);
          weights += weight;
          if (std.all(std.eq(at, std.saturate(at)))) {
            const texel = std.textureSampleLevel(from.$, smooth.$, at, 0);
            // Height, then cover far and near
            sum += weight * (first ? d.vec4f(texel.y, texel.z, texel.z, 0) : texel);
          }
        }
        return sum / std.max(weights, d.vec4f(1e-4));
      }),
      targets: { format: 'rgba16float' },
    });
    return (encoder: TgpuCommandEncoder) => {
      const pass = encoder.beginRenderPass({ colorAttachments: { view: to.view } });
      read.bind(pass);
      pipeline.with(pass).draw(3);
      pass.end();
    };
  };
  const passes = [blur(true), blur(false)];

  /** The skin at a point: height, how near the creature is, and its cover, blurred. */
  const at = (p: d.v2f) => {
    'use gpu';
    const sheet = d.vec2f(page.$.slots) * d.vec2f(PITCH, ROW);
    return std.textureSampleLevel(skins.skin.$, smooth.$, (p - d.vec2f(LEFT, TOP)) / sheet, 0);
  };

  /** How steeply the skin climbs, to the right and down, per point. */
  const slope = (p: d.v2f) => {
    'use gpu';
    const e = d.vec2f(4, 0);
    return d.vec2f(at(p + e.xy).x - at(p - e.xy).x, at(p + e.yx).x - at(p - e.yx).x) / (2 * e.x);
  };

  const bend = (p: d.v2f) => {
    'use gpu';
    const lifted = d.vec2f(0, -RISE * at(p).x) - slope(p) * SWELL;
    // The letters and numbers around the cells are not part of the skin
    const held = std.saturate((p - d.vec2f(LEFT, TOP)) / d.vec2f(PITCH * 3, ROW));
    return p + lifted * page.$.relief * held.x * held.y;
  };

  return {
    at,
    slope,
    /** Where a point of the flat sheet is on the page. */
    bend,
    /** The skin's texture, for the group of a pipeline that reads the members above. */
    skin: skins.skin,
    record(encoder: TgpuCommandEncoder) {
      for (const pass of passes) pass(encoder);
    },
  };
}

export type Membrane = ReturnType<typeof createMembrane>;
