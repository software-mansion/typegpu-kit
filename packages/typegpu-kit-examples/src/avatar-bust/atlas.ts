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

export const WORKGROUP = [4, 4, 4] as const;

/**
 * Bakes `models` into a texture, stacked along z: each texel holds the distance to the surface in
 * x and how open the surface near it is in y. `sample` reads a model back.
 */
export function createAtlas(
  root: TgpuRoot,
  models: readonly { readonly sculpt: Sculpt; readonly box: Box }[],
  cells: Cells,
) {
  const [w, h, depth] = cells;
  const size = d.vec3f(w, h, depth);
  const texture = root
    .createTexture({
      size: [w, h, depth * models.length],
      format: 'rgba16float',
      dimension: '3d',
    })
    .$usage('storage', 'sampled');
  const out = texture.createView(d.textureStorage3d('rgba16float', 'write-only'));
  const volume = texture.createView(d.texture3d(d.f32));
  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const bakers = models.map(({ sculpt, box }, model) => {
    const span = std.sub(box.high, box.low);
    const whole = (p: d.v3f) => {
      'use gpu';
      return sculpt(d.vec3f(std.abs(p.x), p.y, p.z));
    };
    const bake = tgpu.computeFn({
      workgroupSize: [...WORKGROUP],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= w || id.y >= h || id.z >= depth) {
        return;
      }
      // Texel centres run from face to face of the box, so the mirror plane is a texel
      const p = box.low + (d.vec3f(id) / (size - 1)) * span;
      const distance = whole(p);
      let open = d.f32(1);
      if (std.abs(distance) < 0.12) {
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
        open = std.saturate(1 - DARKEN * lost);
      }
      std.textureStore(
        out.$,
        id + d.vec3u(0, 0, model * depth),
        d.vec4f(distance, open, 0, 0),
      );
    });
    return root.createComputePipeline({ compute: bake });
  });

  const count = models.length;
  /** Reads model `model` at `at`, 0 to 1 across its box: the distance and the openness there. */
  const read = (model: number, at: d.v3f) => {
    'use gpu';
    const texel = std.saturate(at) * (size - 1) + 0.5;
    const uvw = d.vec3f(texel.xy, texel.z + d.f32(model) * size.z) / (size * d.vec3f(1, 1, count));
    return std.textureSampleLevel(volume.$, linear.$, uvw, 0).xy;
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
