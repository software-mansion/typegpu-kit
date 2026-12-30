// The cast's distance fields, baked once into one 3D texture that every bust is marched through

import type { Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import type { Sculpt } from './clay.ts';

/** Texels across half a head, up it and through it. Halves are mirrored. */
export type Cells = readonly [number, number, number];

/** What part of a model's space its volume covers, from x 0. */
export interface Box {
  readonly low: d.v3f;
  readonly high: d.v3f;
}

/** Occlusion: probes along the normal, how far apart, and how dark their loss of room is. */
const PROBES = 6;
const PROBE = 0.055;
const DARKEN = 1.5;

/** What the second half of an odd last volume holds. */
const nothing = tgpu.fn(
  [d.vec3u],
  d.vec2f,
)(() => {
  'use gpu';
  return d.vec2f();
});

export const WORKGROUP = [4, 4, 4] as const;

/**
 * Bakes `models` into a texture, two to a volume and the volumes stacked along z: the distance to
 * the surface and how open the surface near it is, in xy for the first of two and in zw for the
 * second. `read` reads one back.
 */
export function createAtlas(
  root: TgpuRoot,
  models: readonly { readonly sculpt: Sculpt; readonly box: Box }[],
  cells: Cells,
) {
  const [w, h, depth] = cells;
  const volumes = Math.ceil(models.length / 2);
  const size = d.vec3f(w, h, depth);
  const texture = root
    .createTexture({ size: [w, h, depth * volumes], format: 'rgba16float', dimension: '3d' })
    .$usage('storage', 'sampled');
  const out = texture.createView(d.textureStorage3d('rgba16float', 'write-only'));
  const volume = texture.createView(d.texture3d(d.f32));
  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  /** What a texel holds of a model. */
  const measured = ({ sculpt, box }: (typeof models)[number]) => {
    const span = std.sub(box.high, box.low);
    const whole = tgpu.fn(
      [d.vec3f],
      d.f32,
    )((p) => {
      'use gpu';
      return sculpt(d.vec3f(std.abs(p.x), p.y, p.z));
    });
    return tgpu.fn(
      [d.vec3u],
      d.vec2f,
    )((id) => {
      'use gpu';
      // Texel centres run from face to face of the box, so the mirror plane is a texel
      const p = box.low + (d.vec3f(id) / (size - 1)) * span;
      const distance = whole(p);
      if (std.abs(distance) > 0.12) {
        return d.vec2f(distance, 1);
      }
      const e = d.vec2f(1, -1) * 0.02;
      const normal = std.normalize(
        e.xyy * whole(p + e.xyy) +
          e.yyx * whole(p + e.yyx) +
          e.yxy * whole(p + e.yxy) +
          e.xxx * whole(p + e.xxx),
      );
      const surface = p - normal * distance;
      let lost = d.f32(0);
      let weight = d.f32(1);
      for (let i = d.u32(1); i <= PROBES; i++) {
        const reach = d.f32(i) * PROBE;
        lost += (reach - whole(surface + normal * reach)) * weight;
        weight *= 0.8;
      }
      return d.vec2f(distance, std.saturate(1 - DARKEN * lost));
    });
  };

  const bakers = Array.from({ length: volumes }, (_, layer) => {
    const first = measured(models[layer * 2]!);
    const other = models[layer * 2 + 1];
    const second = other ? measured(other) : nothing;
    const bake = tgpu.computeFn({
      workgroupSize: [...WORKGROUP],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x < w && id.y < h && id.z < depth) {
        const at = id + d.vec3u(0, 0, layer * depth);
        std.textureStore(out.$, at, d.vec4f(first(id), second(id)));
      }
    });
    return root.createComputePipeline({ compute: bake });
  });

  /** Reads model `model` at `at`, 0 to 1 across its box: the distance and the openness there. */
  const read = (model: number, at: d.v3f) => {
    'use gpu';
    const texel = std.saturate(at) * (size - 1) + 0.5;
    const layer = d.f32(model >>> 1) * size.z;
    const uvw = d.vec3f(texel.xy, texel.z + layer) / (size * d.vec3f(1, 1, volumes));
    const both = std.textureSampleLevel(volume.$, linear.$, uvw, 0);
    return std.select(both.xy, both.zw, (model & 1) === 1);
  };

  return {
    read,
    /** Records the bake, once, before the first bust. */
    record(frame: Frame) {
      const pass = frame.encoder.beginComputePass();
      for (const pipeline of bakers) {
        pipeline
          .with(pass)
          .dispatchWorkgroups(
            Math.ceil(w / WORKGROUP[0]),
            Math.ceil(h / WORKGROUP[1]),
            Math.ceil(depth / WORKGROUP[2]),
          );
      }
      pass.end();
    },
  };
}
