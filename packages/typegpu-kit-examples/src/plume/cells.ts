import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';

type Vec3 = readonly [number, number, number];
export type VolumeFormat = 'rgba16float' | 'rg16float' | 'r16float';

export const WORKGROUP = [8, 4, 2] as const;

/** The six face-adjacent neighbour offsets: -x, +x, -y, +y, -z, +z. */
export const STEPS = [
  d.vec3i(-1, 0, 0),
  d.vec3i(1, 0, 0),
  d.vec3i(0, -1, 0),
  d.vec3i(0, 1, 0),
  d.vec3i(0, 0, -1),
  d.vec3i(0, 0, 1),
];

export const kernel = tgpu.computeFn({
  workgroupSize: [...WORKGROUP],
  in: { id: d.builtin.globalInvocationId },
});

export const groups = (size: Vec3, halved = false) => [
  Math.ceil((halved ? Math.ceil(size[0] / 2) : size[0]) / WORKGROUP[0]),
  Math.ceil(size[1] / WORKGROUP[1]),
  Math.ceil(size[2] / WORKGROUP[2]),
];

export const inside = (cell: d.v3i, size: d.v3i) => {
  'use gpu';
  return std.all(std.ge(cell, d.vec3i())) && std.all(std.lt(cell, size));
};

// Spreading allocates on every dispatch, which Hermes collects in frames
export const dispatch = (pass: TgpuComputePass, counts: number[]) =>
  pass.dispatchWorkgroups(counts[0], counts[1], counts[2]);

export const volume = (root: TgpuRoot, size: Vec3, format: VolumeFormat, name: string) => {
  const texture = root
    .createTexture({ size: [...size], format, dimension: '3d' })
    .$usage('storage', 'sampled')
    .$name(name);
  return {
    texture,
    read: texture.createView(d.texture3d(d.f32)),
    write: texture.createView(d.textureStorage3d(format, 'write-only')),
  };
};
