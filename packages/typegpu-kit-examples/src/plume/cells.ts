import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';

export type Vec3 = readonly [number, number, number];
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

/** Whether a texture coordinate lies outside its volume. */
export const outside = (uvw: d.v3f) => {
  'use gpu';
  return std.any(std.lt(uvw, d.vec3f())) || std.any(std.gt(uvw, d.vec3f(1)));
};

/** The box of air around the scan, centred on it: `cells` along each axis over `length` metres. */
export const createBox = (cells: Vec3, length: number) => {
  const cell = length / cells[0];
  const [x, y, z] = cells;
  const extent = d.vec3f(x * cell, y * cell, z * cell);
  const low = d.vec3f(-extent.x / 2, -extent.y / 2, -extent.z / 2);
  return {
    cells,
    count: d.vec3u(x, y, z),
    cell,
    extent,
    low,
    uvwOf: (world: d.v3f) => {
      'use gpu';
      return (world - low) / extent;
    },
    centerOf: (id: d.v3u) => {
      'use gpu';
      return low + (d.vec3f(id) + 0.5) * cell;
    },
  };
};
export type Box = ReturnType<typeof createBox>;

/** The smallest formats a kernel can store one and two channels in on this device. */
export const formatsOf = (root: TgpuRoot): { one: VolumeFormat; two: VolumeFormat } =>
  root.device.features.has('texture-formats-tier1')
    ? { one: 'r16float', two: 'rg16float' }
    : { one: 'rgba16float', two: 'rgba16float' };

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
