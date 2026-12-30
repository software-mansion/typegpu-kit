import { describe, expect, it } from 'vitest';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { mat4 } from 'wgpu-matrix';
import * as cameras from '../src/cameras.ts';
import * as frames from '../src/frames.ts';
import * as passes from '../src/passes.ts';
import * as pipelines from '../src/pipelines.ts';
import * as splats from '../src/render/splats.ts';
import * as targets from '../src/targets.ts';
import { gpuRoot } from '../src/testing/dawn.ts';
import { Work } from '../src/render/splats/types.ts';

/** Reads a texture back with its rows packed tight. */
async function readTexels<T extends Uint8Array | Float32Array>(
  root: TgpuRoot,
  texture: GPUTexture,
  Values: new (length: number) => T,
  channels: number,
): Promise<T> {
  const { width, height } = texture;
  const texels = new Values(width * height * channels);
  const rowBytes = texels.byteLength / height;
  const bytesPerRow = Math.ceil(rowBytes / 256) * 256;
  const staging = root.device.createBuffer({
    size: bytesPerRow * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = root.device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer: staging, bytesPerRow }, { width, height });
  root.device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const padded = new Uint8Array(staging.getMappedRange());
  const tight = new Uint8Array(texels.buffer);
  for (let y = 0; y < height; y++) {
    tight.set(padded.subarray(y * bytesPerRow, y * bytesPerRow + rowBytes), y * rowBytes);
  }
  staging.unmap();
  staging.destroy();
  return texels;
}

/** The centre texel of a square `rgba8unorm` target, from 0 to 1. */
async function centerOf(root: TgpuRoot, color: passes.ColorTarget) {
  const texture = root.unwrap(color.output);
  const texels = await readTexels(root, texture, Uint8Array, 4);
  const at = ((texture.height / 2) * texture.width + texture.width / 2) * 4;
  return [...texels.subarray(at, at + 4)].map((value) => value / 255);
}

/** Records `sort` in a compute pass, then `record`, as one submitted frame. */
function submit(
  root: TgpuRoot,
  sort: (pass: TgpuComputePass) => void,
  record: (frame: frames.Frame) => void,
): void {
  const manual = frames.manual();
  const encoder = root.createCommandEncoder();
  const frame = manual.begin(encoder, 1 / 60);
  const compute = encoder.beginComputePass();
  sort(compute);
  compute.end();
  record(frame);
  encoder.submit();
  manual.settle(frame, 'submitted');
}

/** Looks down z at the origin from 4 units away. */
function look(root: TgpuRoot, size: number, options: Partial<cameras.OrbitOptions> = {}) {
  const view = cameras.orbit(root, {
    size: { width: size, height: size },
    target: [0, 0, 0],
    distance: 4,
    yaw: 0,
    pitch: 0,
    ...options,
  });
  view.jump();
  return view;
}

/** Round splats at `positions`, coloured by `colors`. */
const cloudOf = (
  positions: number[],
  colors: number[],
  opacity: number | number[] = 0.6,
  scale = 0.6,
) => {
  const count = positions.length / 3;
  return splats.data({
    positions: new Float32Array(positions),
    scales: new Float32Array(count * 3).fill(scale),
    rotations: new Float32Array(count * 4).map((_, at) => (at % 4 === 3 ? 1 : 0)),
    colors: new Float32Array(colors),
    opacities: Float32Array.from({ length: count }, (_, i) =>
      typeof opacity === 'number' ? opacity : opacity[i]!,
    ),
  });
};

const SIZE = 128;
/** Pixels per world unit at the origin, for `look(root, SIZE, { fov: 0.8 })`. */
const FOCAL = SIZE / 2 / Math.tan(0.4) / 4;
/** A round white splat at the origin. */
const single = (opacity: number, scale: number) => cloudOf([0, 0, 0], [1, 1, 1], opacity, scale);

async function renderPair(root: TgpuRoot, reversed: boolean, wall: boolean) {
  const screen = targets.create(
    root,
    { width: 64, height: 64 },
    {
      color: { format: 'rgba8unorm', sampled: true },
      depth: { format: 'depth32float' },
    },
  );
  const camera = look(root, 64, { reversed });
  const { color, depth } = screen;
  const opaque = passes.create(root, { camera, color, depth, clearColor: [0, 0, 0, 1] });
  const blended = wall
    ? passes.create(root, { camera, color, depth, depthReadOnly: true })
    : opaque;
  const Wall = d.struct({ position: d.vec4f });
  opaque.add(
    passes.drawing({
      Vertex: Wall,
      at: (v) => {
        'use gpu';
        const x = d.f32(v & 1) * 4 - 2;
        const y = d.f32(v >>> 1) * 4 - 2;
        return Wall({ position: cameras.toClip(d.vec3f(x, y, 0)) });
      },
      pixelOf: () => {
        'use gpu';
        return d.vec4f(0, 1, 0, 1);
      },
      primitive: { topology: 'triangle-strip' },
      draw: (p) => p.draw(4),
    }),
  );
  const cloud = splats.create(root, cloudOf([0, 0, -1, 0, 0, 1], [0, 0, 1, 1, 0, 0], [0.8, 0.6]), {
    antialias: false,
  });
  blended.add(cloud.drawing);
  await pipelines.compile([cloud, opaque, blended]);
  submit(
    root,
    (pass) => {
      cloud.sort(pass);
    },
    (frame) => {
      if (wall) opaque.record(frame);
      blended.record(frame, { drawings: [cloud.drawing], clear: !wall });
    },
  );
  const rgba = await centerOf(root, screen.color);
  cloud.destroy();
  screen.destroy();
  return rgba;
}

/** A SOG capture whose splat `i` holds `i` in its position: 16 bits on x, the rest on y. */
const indexed = (width: number, height: number, count: number) => {
  const meansL = new Uint8Array(width * height * 4);
  const meansU = new Uint8Array(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    meansL.set([i & 255, (i >>> 16) & 255, 0, 255], i * 4);
    meansU.set([(i >>> 8) & 255, i >>> 24, 0, 255], i * 4);
  }
  const flat = (...rgba: number[]) => ({
    width,
    height,
    pixels: new Uint8Array(width * height * 4).map((_, at) => rgba[at % 4]!),
  });
  const codebook = Array.from({ length: 256 }, () => 0);
  const means = { mins: [0, 0, 0], maxs: [1, 1, 1] };
  return {
    meta: { version: 2, count, means, scales: { codebook }, sh0: { codebook } },
    pictures: {
      meansL: { width, height, pixels: meansL },
      meansU: { width, height, pixels: meansU },
      quats: flat(128, 128, 128, 252),
      scales: flat(0, 0, 0, 255),
      sh0: flat(0, 0, 0, 255),
    },
  };
};

/** The 16 bits behind a decoded position, stored as `log(1 + x)`. */
const stepOf = (value: number) => Math.round(Math.log1p(value) * 65535);

/** Where the normalized plateau Gaussian of opacity 0.9 falls to `solid`, in sigmas. */
const F_FLOOR = Math.exp(-4);
const sigmas = (solid: number) => Math.sqrt(-2 * Math.log(F_FLOOR + (1 - F_FLOOR) * (solid / 0.9)));

const pair = (...rgba: number[]) => ({ width: 2, height: 1, pixels: new Uint8Array(rgba) });

describe('splats on Dawn GPU', () => {
  it('composites back to front under either depth and depth-tests opaque geometry', async () => {
    const root = await gpuRoot();
    for (const reversed of [false, true]) {
      // Premultiplied over: red (a=0.6) over blue (a=0.8) over black
      const [r, g, b] = await renderPair(root, reversed, false);
      expect([r, g, b].map((value) => value!.toFixed(1))).toEqual(['0.6', '0.0', '0.3']);
    }
    // Red over the wall, which hides blue
    const [r, g, b] = await renderPair(root, false, true);
    expect(r).toBeCloseTo(0.6, 1);
    expect(g).toBeCloseTo(0.4, 1);
    expect(b).toBeLessThan(0.05);
  });

  it.each([
    { name: 'every splat, 37 a row', width: 37, height: 9, source: 331, count: 331 },
    { name: 'a third, not evenly', width: 37, height: 9, source: 331, count: 100 },
    { name: 'products past 32 bits', width: 401, height: 250, source: 100_003, count: 60_000 },
  ])('decodes SOG splats from their own texels in create(): $name', async (sample) => {
    const { width, height, source, count } = sample;
    const root = await gpuRoot();
    const { meta, pictures } = indexed(width, height, source);
    const cloud = splats.create(root, splats.readSog(meta, pictures, { maxCount: count }));
    expect(cloud.capacity).toBe(count);

    // Reads the cloud before any `sort`
    const out = root.createBuffer(d.arrayOf(d.vec2f, count)).$usage('storage');
    const outMut = out.as('mutable');
    const { splat } = cloud.gpu;
    const kernel = tgpu.computeFn({
      workgroupSize: [64],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      if (gid.x >= count) return;
      outMut.$[gid.x] = splat(gid.x).position.xy;
    });
    const encoder = root.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(root.createComputePipeline({ compute: kernel }));
    pass.dispatchWorkgroups(Math.ceil(count / 64));
    pass.end();
    encoder.submit();

    const wrong: string[] = [];
    (await out.read()).forEach((position, i) => {
      const got = stepOf(position.x) + stepOf(-position.y) * 65536;
      const expected = Math.floor((i * source) / count);
      if (Math.abs(got - expected) > 1) wrong.push(`${i}: ${got}, not ${expected}`);
    });
    expect(wrong.slice(0, 5)).toEqual([]);
    out.destroy();
    cloud.destroy();
  });

  it.each([false, true])('caps a colour splat at 2.83 sigma, reversed: %s', async (reversed) => {
    const root = await gpuRoot();
    const size = { width: SIZE, height: SIZE };
    const screen = targets.create(root, size, { color: { format: 'rgba8unorm' } });
    const pass = passes.create(root, {
      camera: look(root, SIZE, { fov: 0.8, reversed }),
      color: screen.color,
    });
    const cloud = splats.create(root, single(0.9, 0.4), { antialias: false });
    pass.add(cloud.drawing);
    await pipelines.compile([cloud, pass]);
    submit(
      root,
      (compute) => {
        cloud.sort(compute);
      },
      (frame) => pass.record(frame),
    );

    const texels = await readTexels(root, root.unwrap(screen.color.output), Uint8Array, 4);
    const alpha = texels.filter((_, at) => at % 4 === 3);
    expect(alpha[(SIZE / 2) * SIZE + SIZE / 2]).toBeGreaterThan(0.88 * 255);
    // The row through the centre ends cleanly at the √8σ cap with normalized tail
    const row = alpha.subarray((SIZE / 2) * SIZE, (SIZE / 2 + 1) * SIZE);
    const reach = row.filter((value) => value > 0).length / 2;
    const sigma = Math.sqrt((0.4 * FOCAL) ** 2 + 0.3);
    expect(Math.abs(reach - Math.sqrt(8) * sigma)).toBeLessThan(1.5);
    expect(Math.min(...alpha.filter((value) => value > 0))).toBeGreaterThanOrEqual(1);
    cloud.destroy();
    screen.destroy();
  });

  it.each([false, true])('cuts a shadow splat to its ellipse, reversed: %s', async (reversed) => {
    const root = await gpuRoot();
    const screen = targets.create(
      root,
      { width: SIZE, height: SIZE },
      {
        shadow: { format: 'depth32float' },
      },
    );
    const pass = passes.create(root, {
      camera: look(root, SIZE, { fov: 0.8, reversed }),
      depth: screen.shadow,
    });
    const cloud = splats.create(root, single(0.9, 0.2), { antialias: false });
    pass.add(cloud.drawing);
    await pipelines.compile([cloud, pass]);

    const radiusAt = async (solid: number) => {
      cloud.settings.patch({ solid });
      submit(
        root,
        (compute) => {
          cloud.sort(compute);
        },
        (frame) => pass.record(frame),
      );
      const depth = await readTexels(root, root.unwrap(screen.shadow.output), Float32Array, 1);
      return Math.sqrt(depth.filter((value) => value !== (reversed ? 0 : 1)).length / Math.PI);
    };
    const sigma = 0.2 * FOCAL;
    expect(await radiusAt(0.35)).toBeCloseTo(sigma * sigmas(0.35), 0);
    expect(await radiusAt(0.7)).toBeCloseTo(sigma * sigmas(0.7), 0);
    expect(await radiusAt(0)).toBeCloseTo(sigma * sigmas(1 / 255), 0);
    expect(await radiusAt(0.95)).toBe(0);
    cloud.destroy();
    screen.destroy();
  });

  it('narrows the quads of splats to `cutoff`, each cloud of a group to its own', async () => {
    const root = await gpuRoot();
    const size = { width: SIZE, height: SIZE };
    const screen = targets.create(root, size, { color: { format: 'rgba8unorm', sampled: true } });
    const clouds = [0, 1].map(() => splats.create(root, single(0.9, 0.2), { antialias: false }));
    const both = splats.group(root, clouds);
    const pass = passes.create(root, {
      camera: look(root, SIZE, { fov: 0.8 }),
      color: screen.color,
    });
    pass.add(both.drawing);
    await pipelines.compile([both, pass]);

    const litAt = async (...cutoffs: number[]) => {
      clouds.forEach((cloud, i) => cloud.settings.patch({ cutoff: cutoffs[i]! }));
      submit(root, both.sort, (frame) => pass.record(frame));
      const pixels = await readTexels(root, root.unwrap(screen.color.output), Uint8Array, 4);
      return pixels.filter((value, i) => i % 4 === 0 && value > 0).length;
    };
    const sigma = 0.2 * FOCAL;
    expect(Math.sqrt(await litAt(1, 1)) / 2).toBeCloseTo(sigma, 0);
    expect(Math.sqrt(await litAt(1, 2)) / 2).toBeCloseTo(sigma * 2, 0);
    // Past the profile's end it changes nothing
    expect(Math.sqrt((await litAt(9, 9)) / Math.PI)).toBeCloseTo(sigma * sigmas(1 / 255), 0);
    both.destroy();
    for (const cloud of clouds) cloud.destroy();
    screen.destroy();
  });
});

/** Renders `drawings` once from `yaw` around the origin, after `sort`, and reads every texel. */
async function renderFrom(
  root: TgpuRoot,
  yaw: number,
  drawings: readonly splats.Splats['drawing'][],
  sort: (pass: TgpuComputePass) => void,
): Promise<Uint8Array> {
  const screen = targets.create(
    root,
    { width: 64, height: 64 },
    {
      color: { format: 'rgba8unorm', sampled: true },
    },
  );
  const pass = passes.create(root, {
    camera: look(root, 64, { yaw }),
    color: screen.color,
    clearColor: [0, 0, 0, 1],
  });
  pass.add(...drawings);
  await pipelines.compile([pass]);
  submit(root, sort, (frame) => pass.record(frame));
  const texels = await readTexels(root, root.unwrap(screen.color.output), Uint8Array, 4);
  pass.destroy();
  screen.destroy();
  return texels;
}

const largestDifference = (a: Uint8Array, b: Uint8Array) =>
  a.reduce((most, value, at) => Math.max(most, Math.abs(value - b[at]!)), 0);

const SH_C0 = 0.28209479177387814;
const SH_COEFFS = [0, 3, 8, 15] as const;

/** The 3DGS real SH basis for coefficient `k` (bands 1 to 3) toward `[x, y, z]`. */
const basis = (k: number, [x, y, z]: readonly number[]) => {
  const [xx, yy, zz] = [x! * x!, y! * y!, z! * z!];
  return [
    -0.4886025119029199 * y!,
    0.4886025119029199 * z!,
    -0.4886025119029199 * x!,
    1.0925484305920792 * x! * y!,
    -1.0925484305920792 * y! * z!,
    0.31539156525252005 * (2 * zz - xx - yy),
    -1.0925484305920792 * x! * z!,
    0.5462742152960396 * (xx - yy),
    -0.5900435899266435 * y! * (3 * xx - yy),
    2.890611442640554 * x! * y! * z!,
    -0.4570457994644658 * y! * (4 * zz - xx - yy),
    0.3731763325901154 * z! * (2 * zz - 3 * xx - 3 * yy),
    -0.4570457994644658 * x! * (4 * zz - xx - yy),
    1.445305721320277 * z! * (xx - yy),
    -0.5900435899266435 * x! * (xx - 3 * yy),
  ][k]!;
};

/** Rotates `v` by the inverse of unit quaternion `q`. */
const rotateBack = (q: readonly number[], v: readonly number[]) => {
  const [qx, qy, qz, qw] = [-q[0]!, -q[1]!, -q[2]!, q[3]!];
  const t = [
    2 * (qy * v[2]! - qz * v[1]!),
    2 * (qz * v[0]! - qx * v[2]!),
    2 * (qx * v[1]! - qy * v[0]!),
  ];
  return [
    v[0]! + qw * t[0]! + (qy * t[2]! - qz * t[1]!),
    v[1]! + qw * t[1]! + (qz * t[0]! - qx * t[2]!),
    v[2]! + qw * t[2]! + (qx * t[1]! - qy * t[0]!),
  ];
};

/** Quantized SH values as SPZ stores them. */
const SH_BYTES = [179, 90, 154] as const;
const byteValue = (byte: number) => (byte - 128) / 128;
/** SPZ's colour byte 128 as a base colour. */
const SPZ_BASE = 0.5 + SH_C0 * ((128 / 255 - 0.5) / 0.15);

/**
 * A raw SPZ v3 capture of one splat per coefficient of `degree`, all at the origin, splat `k`
 * holding only coefficient `k` and scaled by `exp((100 + k) / 16 - 10)` so shading finds it.
 */
const isolatedSpz = (degree: 1 | 2 | 3) => {
  const count = SH_COEFFS[degree];
  const raw = new Uint8Array(16 + count * (9 + 1 + 3 + 3 + 4 + count * 3));
  const view = new DataView(raw.buffer);
  view.setUint32(0, 0x5053474e, true);
  view.setUint32(4, 3, true);
  view.setUint32(8, count, true);
  raw.set([degree, 12], 12);
  let at = 16 + count * 9;
  raw.fill(255, at, (at += count));
  raw.fill(128, at, (at += count * 3));
  for (let k = 0; k < count; k++) raw.fill(100 + k, at + k * 3, at + k * 3 + 3);
  at += count * 3;
  for (let k = 0; k < count; k++) view.setUint32(at + k * 4, 3 << 30, true);
  at += count * 4;
  raw.fill(128, at);
  for (let k = 0; k < count; k++) raw.set(SH_BYTES, at + (k * count + k) * 3);
  return raw;
};

/** The same splats as `isolatedSpz` from float columns, stored as half floats. */
const isolatedColumns = (degree: 1 | 2 | 3) => {
  const count = SH_COEFFS[degree];
  const sh = new Float32Array(count * count * 3);
  for (let k = 0; k < count; k++) sh.set(SH_BYTES.map(byteValue), (k * count + k) * 3);
  return splats.data({
    positions: new Float32Array(count * 3),
    scales: new Float32Array(count * 3).map((_, at) =>
      Math.exp((100 + Math.floor(at / 3)) / 16 - 10),
    ),
    rotations: new Float32Array(count * 4).map((_, at) => (at % 4 === 3 ? 1 : 0)),
    colors: new Float32Array(count * 3).fill(SPZ_BASE),
    opacities: new Float32Array(count).fill(1),
    sh,
  });
};

/** Views of the origin from ±X, ±Y and ±Z. */
const AXES = [
  { name: '+x', yaw: Math.PI / 2, pitch: 0 },
  { name: '-x', yaw: -Math.PI / 2, pitch: 0 },
  { name: '+y', yaw: 0, pitch: 1.5707 },
  { name: '-y', yaw: 0, pitch: -1.5707 },
  { name: '+z', yaw: 0, pitch: 0 },
  { name: '-z', yaw: Math.PI, pitch: 0 },
] as const;

/** Renders `data` from each of `AXES` and returns the colour shading saw on each splat. */
async function shColors(root: TgpuRoot, data: splats.Data, rotation: readonly number[]) {
  const count = data.count;
  const seen = root.createBuffer(d.arrayOf(d.vec4f, count)).$usage('storage');
  const seenMut = seen.as('mutable');
  const cloud = splats.create(root, data, {
    untone: null,
    antialias: false,
    settings: { rotation: d.vec4f(rotation[0]!, rotation[1]!, rotation[2]!, rotation[3]!) },
    shade: (s) => {
      'use gpu';
      const k = d.u32(std.round((std.log(s.scale.x) + 10) * 16) - 100);
      seenMut.$[k] = d.vec4f(s.color, 1);
      return d.vec3f(s.color);
    },
  });
  const screen = targets.create(
    root,
    { width: 32, height: 32 },
    { color: { format: 'rgba8unorm' } },
  );
  const view = look(root, 32, { pitchRange: [-1.5708, 1.5708] });
  const pass = passes.create(root, { camera: view, color: screen.color });
  pass.add(cloud.drawing);
  await pipelines.compile([cloud, pass]);

  const results: { name: string; eye: number[]; colors: d.v4f[] }[] = [];
  for (const axis of AXES) {
    view.goal.yaw = axis.yaw;
    view.goal.pitch = axis.pitch;
    view.jump();
    seen.write(Array.from({ length: count }, () => d.vec4f()));
    submit(
      root,
      (compute) => {
        cloud.sort(compute);
      },
      (frame) => pass.record(frame),
    );
    const eye = cameras.eyeOf({ ...axis, distance: 4, target: [0, 0, 0] }, [0, 0, 0]);
    results.push({ name: axis.name, eye: [...eye], colors: await seen.read() });
  }
  seen.destroy();
  cloud.destroy();
  screen.destroy();
  return results;
}

/** Renders `drawing` through `projection` with the reactive mask, from the origin down -z. */
async function renderThrough(
  root: TgpuRoot,
  cloud: splats.Splats,
  projection: Float32Array,
  width: number,
) {
  const camera = cameras.custom(root);
  camera.write(mat4.identity(), projection);
  const screen = targets.create(
    root,
    { width, height: SIZE },
    { color: { format: 'rgba8unorm' }, mask: { format: 'r8unorm' } },
  );
  const mask = { target: screen.mask, ...splats.reactive };
  const pass = passes.create(root, { camera, color: screen.color, outputs: { mask } });
  pass.add(cloud.drawing);
  await pipelines.compile([cloud, pass]);
  submit(
    root,
    (compute) => {
      cloud.sort(compute);
    },
    (frame) => pass.record(frame),
  );
  const color = await readTexels(root, root.unwrap(screen.color.output), Uint8Array, 4);
  const reactive = await readTexels(root, root.unwrap(screen.mask.output), Uint8Array, 1);
  screen.destroy();
  const at = (SIZE / 2) * width + width / 2;
  return { color, center: [...color.subarray(at * 4, at * 4 + 4), reactive[at]!] };
}

const random = (i: number) => Math.abs((Math.sin(i * 12.9898) * 43758.5453) % 1);

/** Changes nothing, but a cloud with a hook projects every chunk, since a hook could move splats. */
const untouched = (splat: splats.Splat) => {
  'use gpu';
  return splats.Splat(splat);
};

describe('splat projection on Dawn GPU', () => {
  it('draws through a lens shifted off centre as the same part of a wider view', async () => {
    const root = await gpuRoot();
    const cloud = splats.create(
      root,
      splats.data({
        positions: new Float32Array([0.9, 0.3, -2, 1.3, -0.5, -2]),
        scales: new Float32Array([0.05, 0.1, 0.5, 0.3, 0.04, 0.1]),
        rotations: new Float32Array([0, 0, 0.3, 0.954, 0.5, 0, 0, 0.866]),
        colors: new Float32Array([1, 0.5, 0, 0, 0.5, 1]),
        opacities: new Float32Array([0.9, 0.7]),
      }),
    );
    const wide = mat4.perspective(1.5, 2, 0.1, 100);
    // The right half: `x' = 2x - 1` after the divide
    const right = mat4.multiply(mat4.translate(mat4.scaling([2, 1, 1]), [-0.5, 0, 0]), wide);
    const whole = await renderThrough(root, cloud, wide, SIZE * 2);
    const half = await renderThrough(root, cloud, right, SIZE);
    const crop = whole.color.filter((_, at) => at % (SIZE * 8) >= SIZE * 4);
    expect(Math.max(...crop)).toBeGreaterThan(150);
    expect(largestDifference(half.color, crop)).toBeLessThanOrEqual(2);
    cloud.destroy();
  });

  it.each([
    [0.005, 0.015],
    [1, 1.001],
    [1200, 2400],
  ])('blends %s in front of %s, with the reactive mask building up', async (near, far) => {
    const root = await gpuRoot();
    const positions = [0, 0, -near, 0, 0, -far];
    const cloud = splats.create(
      root,
      splats.data({
        positions: new Float32Array(positions),
        scales: new Float32Array([near, near, near, far, far, far].map((v) => v * 0.1)),
        rotations: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1]),
        colors: new Float32Array([1, 0, 0, 0, 0, 1]),
        opacities: new Float32Array([0.75, 0.5]),
      }),
    );
    const view = mat4.perspective(Math.PI / 2, 1, 0.001, 5000);
    const { center } = await renderThrough(root, cloud, view, SIZE);
    [191, 0, 32, 223, 223].forEach((value, k) => {
      expect(Math.abs(center[k]! - value), `channel ${k}`).toBeLessThanOrEqual(1);
    });
    cloud.destroy();
  });

  // The larger cloud projects through an indirect dispatch
  it.each([64, 1100])('leaves out only chunks of %s that no view would show', async (clusters) => {
    const root = await gpuRoot();
    // Clusters of one chunk each around the eye, from specks to splats that reach across the view
    const positions: number[] = [];
    const scales: number[] = [];
    for (let c = 0; c < clusters; c++) {
      const [spread, size] = [0.1 + 2 * random(c * 5), 0.01 * 60 ** random(c * 5 + 1)];
      for (let i = 0; i < 256; i++) {
        const at = (c * 256 + i) * 7 + 1000;
        for (let k = 0; k < 3; k++) {
          const middle = 12 * random(c * 5 + 2 + k) - 6;
          positions.push(middle + spread * (random(at + k) - 0.5));
          scales.push(size * random(at + 3 + k));
        }
      }
    }
    const count = positions.length / 3;
    const data = splats.data({
      positions: new Float32Array(positions),
      scales: new Float32Array(scales),
      rotations: Float32Array.from({ length: count * 4 }, (_, i) => random(i + 9) - 0.5),
      colors: Float32Array.from({ length: count * 3 }, (_, i) => random(i + 77)),
      opacities: new Float32Array(count).fill(0.5),
    });
    const settings = { size: 0.8, rotation: d.vec4f(0, 0.6, 0, 0.8), splatScale: 1.2 };
    const size = { width: SIZE, height: SIZE };
    const screen = targets.create(root, size, {
      color: { format: 'rgba8unorm', sampled: true },
      all: { format: 'rgba8unorm', sampled: true },
    });
    const camera = cameras.custom(root);
    const scenes = [
      [screen.color, splats.create(root, data, { settings })] as const,
      [screen.all, splats.create(root, data, { settings, edit: untouched })] as const,
    ].map(([color, cloud]) => {
      const pass = passes.create(root, { camera, color });
      pass.add(cloud.drawing);
      return { color, cloud, pass };
    });
    const lenses = [
      mat4.perspective(0.7, 1, 0.1, 50),
      mat4.perspective(2, 1.6, 0.5, 5),
      mat4.ortho(-2, 2, -1, 1, 0.1, 6),
    ];
    let lit = 0;
    for (let k = 0; k < 24; k++) {
      const eye = [0, 1, 2].map((axis) => 8 * random(k * 6 + axis) - 4);
      const ahead = [0, 1, 2].map((axis) => 4 * random(k * 6 + 3 + axis) - 2);
      camera.write(mat4.lookAt(eye, ahead, [0, 1, 0]), lenses[k % 3]!);
      const [some, every] = await Promise.all(
        scenes.map(async ({ color, cloud, pass }) => {
          submit(root, cloud.sort, (frame) => pass.record(frame));
          return readTexels(root, root.unwrap(color.output), Uint8Array, 4);
        }),
      );
      expect(some, `view ${k}`).toEqual(every);
      lit += every!.some((value, i) => i % 4 < 3 && value > 0) ? 1 : 0;
    }
    expect(lit).toBeGreaterThan(20);
  });

  it('keeps harmonics beyond 1', async () => {
    const root = await gpuRoot();
    const sh = new Float32Array(9);
    sh[3] = -1.8;
    const cloud = splats.create(
      root,
      splats.data({
        positions: new Float32Array([0, 0, -2]),
        scales: new Float32Array([0.3, 0.3, 0.3]),
        rotations: new Float32Array([0, 0, 0, 1]),
        colors: new Float32Array(3),
        opacities: new Float32Array([1]),
        sh,
      }),
    );
    const { center } = await renderThrough(root, cloud, mat4.perspective(1, 1, 0.1, 10), SIZE);
    expect(Math.abs(center[0]! - 1.8 * -basis(1, [0, 0, -1]) * 255)).toBeLessThan(3);
    cloud.destroy();
  });
});

/**
 * Draws two overlapping clouds in one group, the first with `spare` more splats out of view, and
 * tells whether a frame projected them.
 */
async function still(root: TgpuRoot, view: cameras.View, edits: splats.Options = {}, spare = 0) {
  const made: ReturnType<typeof root.createBuffer>[] = [];
  const watched = new Proxy(root, {
    get(target, key) {
      const value = Reflect.get(target, key);
      if (key !== 'createBuffer') return typeof value === 'function' ? value.bind(target) : value;
      return (...args: Parameters<typeof root.createBuffer>) => {
        const buffer = root.createBuffer(...args);
        made.push(buffer);
        return buffer;
      };
    },
  });
  const size = { width: SIZE, height: SIZE };
  const screen = targets.create(root, size, { color: { format: 'rgba8unorm', sampled: true } });
  const pass = passes.create(watched, { camera: view, color: screen.color });
  const clouds = [
    splats.create(
      watched,
      cloudOf(
        [-0.2, 0, 0.3, 0.2, 0, -0.3, ...Array.from({ length: spare * 3 }, () => 90)],
        [1, 0, 0, 0, 1, 0, ...Array.from({ length: spare * 3 }, () => 1)],
      ),
      edits,
    ),
    splats.create(watched, cloudOf([0, 0.2, 0], [0, 0, 1])),
  ];
  const both = splats.group(watched, clouds);
  pass.add(both.drawing);
  const work = made.find(
    ({ dataType }) => d.isWgslArray(dataType) && dataType.elementType === Work,
  )!;
  return {
    size,
    screen,
    clouds,
    async frame(outcome: 'submitted' | 'discarded' = 'submitted') {
      if (outcome === 'submitted') {
        submit(root, both.sort, (frame) => pass.record(frame));
      } else {
        const compute = root.createCommandEncoder().beginComputePass();
        both.sort(compute);
        compute.end();
      }
      const texels = await readTexels(root, root.unwrap(screen.color.output), Uint8Array, 4);
      const sizes = (await work.read()) as d.Infer<typeof Work>[];
      return { texels, projected: sizes.map((each) => each.y > 0) };
    },
  };
}

describe('splats at rest on Dawn GPU', () => {
  it.each([
    ['small', 0],
    ['large', 2 ** 18],
  ])(
    'projects and sorts a %s cloud after every change it reads, and not between',
    async (_, spare) => {
      const root = await gpuRoot();
      const view = look(root, SIZE, { fov: 0.8 });
      const scene = await still(root, view, {}, spare);
      const [a, b] = scene.clouds;
      const other = root.createBuffer(splats.Settings, { ...splats.defaults, size: 0.5 });

      let last = await scene.frame();
      expect(last.projected).toEqual([true, true]);
      const changes: [string, () => void][] = [
        ['the camera', () => ((view.goal.yaw = 0.4), view.jump())],
        ['one cloud of the group', () => b!.settings.patch({ position: d.vec3f(0.4, 0, 0) })],
        ['opacity', () => a!.settings.patch({ opacity: 0.5 })],
        ['settings written on the GPU', () => a!.settings.buffer.copyFrom(other)],
        ['the size of the picture', () => Object.assign(scene.size, { width: SIZE / 2 })],
      ];
      for (const [what, change] of changes) {
        const rest = await scene.frame();
        expect(rest.projected, `before ${what}`).toEqual([false, false]);
        expect(rest.texels, `before ${what}`).toEqual(last.texels);

        change();
        // A frame that never reaches the GPU leaves the work to the next one
        await scene.frame('discarded');
        last = await scene.frame();
        expect(last.projected, what).toEqual([true, true]);
        expect(last.texels, what).not.toEqual(rest.texels);
      }
    },
  );

  it('projects every frame under hooks and projections that can read anything', async () => {
    const root = await gpuRoot();
    const lift = root.createUniform(d.f32, 0);
    const orbit = look(root, SIZE, { fov: 0.8 });
    const bent = cameras.define({
      current: () => {
        'use gpu';
        return orbit.uniform.$;
      },
      project: (world) => {
        'use gpu';
        return orbit.uniform.$.viewProjection * d.vec4f(world.x, world.y + lift.$, world.z, 1);
      },
    });
    const edit = (splat: splats.Splat) => {
      'use gpu';
      const moved = splats.Splat(splat);
      moved.position.y += lift.$;
      return moved;
    };
    for (const scene of [await still(root, bent), await still(root, orbit, { edit })]) {
      lift.write(0);
      const before = await scene.frame();
      lift.write(0.5);
      const after = await scene.frame();
      expect(after.projected).toEqual([true, true]);
      expect(after.texels).not.toEqual(before.texels);
    }
  });
});

describe('splat groups and shading on Dawn GPU', () => {
  it.each([0, Math.PI])(
    'blends a group of interleaved clouds as one merged cloud, yaw %s',
    async (yaw) => {
      const root = await gpuRoot();
      // Red behind and green in front of blue, from +z; blue placed by its own settings
      const near = splats.create(root, cloudOf([-0.3, 0, -1, 0.3, 0, 1], [1, 0, 0, 0, 1, 0]), {
        antialias: false,
      });
      const middle = splats.create(root, cloudOf([0, 0.2, 10], [0, 0, 1]), {
        antialias: false,
        settings: { position: d.vec3f(0, 0, -10) },
      });
      const merged = splats.create(
        root,
        cloudOf([-0.3, 0, -1, 0.3, 0, 1, 0, 0.2, 0], [1, 0, 0, 0, 1, 0, 0, 0, 1]),
        { antialias: false },
      );
      const both = splats.group(root, [near, middle]);

      const expected = await renderFrom(root, yaw, [merged.drawing], (pass) => {
        merged.sort(pass);
      });
      const grouped = await renderFrom(root, yaw, [both.drawing], (pass) => {
        both.sort(pass);
      });
      const apart = await renderFrom(root, yaw, [near.drawing, middle.drawing], (pass) => {
        near.sort(pass);
        middle.sort(pass);
      });
      expect(largestDifference(grouped, expected)).toBeLessThanOrEqual(1);
      // Drawn one cloud after the other, blue lands over the splat in front of it
      expect(largestDifference(apart, expected)).toBeGreaterThan(40);
      for (const each of [both, near, middle, merged]) each.destroy();
    },
  );

  it.each([1, 2, 3] as const)(
    'matches quantized SPZ SH to its float reference and the SH basis, degree %s',
    async (degree) => {
      const root = await gpuRoot();
      const fromBytes = await splats.read(isolatedSpz(degree));
      const fromFloats = isolatedColumns(degree);
      const half = Math.SQRT1_2;
      for (const rotation of [
        [0, 0, 0, 1],
        [0.5, 0.5, 0.5, 0.5],
        [half, 0, 0, half],
      ]) {
        const bytes = await shColors(root, fromBytes, rotation);
        const floats = await shColors(root, fromFloats, rotation);
        bytes.forEach(({ name, eye, colors }, view) => {
          const length = Math.hypot(...eye);
          const local = rotateBack(
            rotation,
            eye.map((v) => -v / length),
          );
          colors.forEach((color, k) => {
            const at = `${name} rotated ${rotation.join(',')}, coefficient ${k}`;
            const lobe = basis(k, local);
            const expected = SH_BYTES.map((byte) => Math.max(SPZ_BASE + lobe * byteValue(byte), 0));
            const other = floats[view]!.colors[k]!;
            expect(color.w, at).toBe(1);
            for (const [i, axis] of (['x', 'y', 'z'] as const).entries()) {
              // A stored coefficient is within 0.01 at these sizes
              expect(Math.abs(color[axis] - expected[i]!), at).toBeLessThan(
                Math.abs(lobe) * 0.01 + 0.001,
              );
              expect(other[axis], at).toBeCloseTo(color[axis], 4);
            }
          });
        });
      }
    },
  );
});

function makeSogStreamUnit(count: number) {
  return {
    meta: {
      version: 3 as const,
      count,
      means: { mins: [0, 0, 0], maxs: [0, 0, 0] },
      scales: { codebook: Array.from({ length: 256 }, () => Math.log(0.7)) },
      sh0: { codebook: Array.from({ length: 256 }, () => 0) },
    } satisfies splats.SogMeta,
    pics: {
      meansL: { width: count, height: 1, pixels: new Uint8Array(count * 4).fill(128) },
      meansU: { width: count, height: 1, pixels: new Uint8Array(count * 4).fill(128) },
      quats: { width: count, height: 1, pixels: new Uint8Array(count * 4).fill(128) },
      scales: { width: count, height: 1, pixels: new Uint8Array(count * 4).fill(0) },
      sh0: { width: count, height: 1, pixels: new Uint8Array(count * 4).fill(204) },
    },
  };
}

describe('SOG v3 on Dawn GPU', () => {
  it('decodes SOG v3 exp-map rotations, over-unity opacity and 24-bit SH labels', async () => {
    const root = await gpuRoot();
    // Splat 0: identity, opacity byte 204 (A=1.0); splat 1: 90° about X, byte 255 (A=1.5625)
    const exp90X = Math.round(128 + 127 * 0.5);
    const colorBook = Array.from({ length: 256 }, (_, i) => (i - 128) / 64);
    // Label 65_537 lands on row 1024, column 1: its blue byte is 1
    const label = 65_537;
    const cW = 64 * 3;
    const cH = Math.ceil((label + 1) / 64);
    const centroids = new Uint8Array(cW * cH * 4).fill(128);
    centroids.set([192, 128, 64, 255], ((label >>> 6) * cW + (label & 63) * 3 + 2) * 4);
    const sog = splats.readSog(
      {
        version: 3,
        count: 2,
        means: { mins: [0, 0, 0], maxs: [0, 0, 0] },
        scales: { codebook: Array.from({ length: 256 }, () => Math.log(0.25)) },
        sh0: { codebook: colorBook },
        shN: { count: label + 1, bands: 1, codebook: colorBook },
      },
      {
        meansL: pair(0, 0, 0, 255, 0, 0, 0, 255),
        meansU: pair(0, 0, 0, 255, 0, 0, 0, 255),
        quats: pair(128, 128, 128, 255, exp90X, 128, 128, 255),
        scales: pair(0, 0, 0, 255, 0, 0, 0, 255),
        sh0: pair(128, 128, 128, 204, 128, 128, 128, 255),
        shN: {
          labels: pair(label & 255, (label >>> 8) & 255, label >>> 16, 255, 0, 0, 0, 255),
          centroids: { width: cW, height: cH, pixels: centroids },
        },
      },
    );

    const cloud = splats.create(root, sog, { untone: null, antialias: false });
    const out = root.createBuffer(d.arrayOf(d.vec4f, 4)).$usage('storage');
    const outMut = out.as('mutable');
    const { splat } = cloud.gpu;
    const kernel = tgpu.computeFn({
      workgroupSize: [2],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      const s = splat(gid.x);
      outMut.$[gid.x * 2] = d.vec4f(s.rotation);
      outMut.$[gid.x * 2 + 1] = d.vec4f(s.color, s.opacity);
    });
    const encoder = root.createCommandEncoder();
    const compute = encoder.beginComputePass();
    compute.setPipeline(root.createComputePipeline({ compute: kernel }));
    compute.dispatchWorkgroups(1);
    compute.end();
    encoder.submit();

    const values = await out.read();
    // Identity turned by the 180° X flip; 90° about X turned to 270°, opacity (255/204)²
    expect(Math.abs(values[0]!.x)).toBeCloseTo(1, 3);
    expect(values[1]!.w).toBeCloseTo(1.0, 2);
    expect(Math.abs(values[2]!.x)).toBeCloseTo(Math.SQRT1_2, 2);
    expect(Math.abs(values[2]!.w)).toBeCloseTo(Math.SQRT1_2, 2);
    expect(values[3]!.w).toBeCloseTo(1.5625, 2);

    out.destroy();
    cloud.destroy();
  });

  it('streams multi-LOD chunks on Dawn, tints via chunk.level and sorts in splats.group', async () => {
    const root = await gpuRoot();
    const surface = { width: 64, height: 64 };
    const screen = targets.create(root, surface, {
      color: { format: 'rgba8unorm', sampled: true },
      depth: { format: 'depth32float' },
    });
    const view = cameras.orbit(root, {
      size: surface,
      target: [0, 0, 0],
      distance: 4,
      yaw: 0,
      pitch: 0,
    });
    view.jump();
    const pass = passes.create(root, {
      camera: view,
      color: screen.color,
      depth: screen.depth,
      clearColor: [0, 0, 0, 1],
    });
    const units: Record<string, ReturnType<typeof makeSogStreamUnit>> = {
      '0_0/': makeSogStreamUnit(16),
      '1_0/': makeSogStreamUnit(4),
    };
    const lod = splats.readLod(
      {
        version: 1,
        lodLevels: 2,
        counts: [16, 4],
        filenames: ['0_0/meta.json', '1_0/meta.json'],
        tree: {
          bound: { min: [-1, -1, -1], max: [1, 1, 1] },
          lods: { '0': { file: 0, offset: 0, count: 16 }, '1': { file: 1, offset: 0, count: 4 } },
        },
      },
      async (path) =>
        new TextEncoder().encode(
          path.endsWith('meta.json')
            ? JSON.stringify(units[path.slice(0, path.lastIndexOf('/') + 1)]!.meta)
            : path,
        ),
      {
        degree: 0,
        decode: async ({ bytes }) => {
          const path = new TextDecoder().decode(bytes);
          const p = units[path.slice(0, path.lastIndexOf('/') + 1)]!.pics;
          const f = path.slice(path.lastIndexOf('/') + 1);
          const plane =
            f === 'means_l.webp'
              ? p.meansL
              : f === 'means_u.webp'
                ? p.meansU
                : f === 'quats.webp'
                  ? p.quats
                  : f === 'scales.webp'
                    ? p.scales
                    : p.sh0;
          return plane as { width: number; height: number; pixels: Uint8Array<ArrayBuffer> };
        },
      },
    );
    const streamed = splats.stream(root, lod, {
      camera: view,
      capacity: 256,
      untone: null,
      antialias: false,
      edit: (s, chunk) => {
        'use gpu';
        const out = splats.Splat(s);
        out.color = std.select(d.vec3f(0, 1, 0), d.vec3f(0, 0, 1), chunk.level > 0);
        return out;
      },
    });
    const front = splats.create(
      root,
      splats.data({
        positions: new Float32Array([0, 0, 1]),
        scales: new Float32Array([0.6, 0.6, 0.6]),
        rotations: new Float32Array([0, 0, 0, 1]),
        colors: new Float32Array([1, 0, 0]),
        opacities: new Float32Array([0.5]),
      }),
      { antialias: false },
    );
    const grouped = splats.group(root, [streamed, front]);
    pass.add(grouped.drawing);
    await pipelines.compile([streamed, grouped, pass]);

    const manual = frames.manual();
    const tick = (t: number) => {
      const enc = root.createCommandEncoder();
      const frame = manual.begin(enc, t);
      streamed.update(frame);
      const cp = frame.encoder.beginComputePass();
      grouped.sort(cp);
      cp.end();
      pass.record(frame);
      enc.submit();
      manual.settle(frame, 'submitted');
    };
    for (let i = 0; i < 25; i++) {
      tick(i / 60);
      await new Promise((r) => setTimeout(r, 2));
    }
    expect(streamed.loading).toBe(0);
    expect(streamed.levels).toEqual([16, 0]);
    const lod0 = await centerOf(root, screen.color);
    expect(lod0[0]).toBeCloseTo(0.5, 1);
    expect(lod0[1]).toBeGreaterThan(0.4);
    expect(lod0[2]).toBeLessThan(0.08);

    streamed.setBudget(8);
    for (let i = 0; i < 25; i++) tick(1 + i * 0.02);
    expect(streamed.levels).toEqual([0, 4]);
    const lod1 = await centerOf(root, screen.color);
    expect(lod1[0]).toBeCloseTo(0.5, 1);
    expect(lod1[1]).toBeLessThan(0.08);
    expect(lod1[2]).toBeGreaterThan(0.4);

    grouped.destroy();
    front.destroy();
    streamed.destroy();
    pass.destroy();
    screen.destroy();
  });
});
