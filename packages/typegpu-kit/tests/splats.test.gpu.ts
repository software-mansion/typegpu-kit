import { describe, expect, it } from 'vitest';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import * as cameras from '../src/cameras.ts';
import * as frames from '../src/frames.ts';
import * as passes from '../src/passes.ts';
import * as pipelines from '../src/pipelines.ts';
import * as tone from '../src/post/tone.ts';
import * as splats from '../src/render/splats.ts';
import * as targets from '../src/targets.ts';
import { gpuRoot } from '../src/testing/dawn.ts';

async function readCenterRgba(
  root: TgpuRoot,
  texture: GPUTexture,
  width: number,
  height: number,
): Promise<number[]> {
  const bytesPerRow = Math.ceil((width * 4) / 256) * 256;
  const staging = root.device.createBuffer({
    size: bytesPerRow * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = root.device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer: staging, bytesPerRow }, { width, height });
  root.device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const data = new Uint8Array(staging.getMappedRange());
  const x = Math.floor(width / 2);
  const y = Math.floor(height / 2);
  const o = y * bytesPerRow + x * 4;
  const rgba = [data[o]! / 255, data[o + 1]! / 255, data[o + 2]! / 255, data[o + 3]! / 255];
  staging.unmap();
  staging.destroy();
  return rgba;
}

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

/** Records one frame of `cloud` and submits it. */
function drawFrame(
  root: TgpuRoot,
  cloud: splats.Splats,
  record: (frame: frames.Frame) => void,
): void {
  const manual = frames.manual();
  const encoder = root.createCommandEncoder();
  const frame = manual.begin(encoder, 1 / 60);
  const compute = encoder.beginComputePass();
  cloud.sort(compute);
  compute.end();
  record(frame);
  encoder.submit();
  manual.settle(frame, 'submitted');
}

describe('tone inverses on Dawn GPU', () => {
  it('round-trip neutral, aces and reinhard within 1e-3', async () => {
    const root = await gpuRoot();
    const samples = [
      d.vec3f(0.02, 0.05, 0.1),
      d.vec3f(0.4, 0.6, 0.2),
      d.vec3f(0.85, 0.72, 0.5),
      d.vec3f(0.96, 0.92, 0.88),
    ];
    const inputs = root.createReadonly(d.arrayOf(d.vec3f, samples.length), samples);
    const out = root.createBuffer(d.arrayOf(d.vec4f, samples.length * 3)).$usage('storage');
    const outMut = out.as('mutable');

    const kernel = tgpu.computeFn({
      workgroupSize: [4],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      const i = gid.x;
      if (i >= samples.length) return;
      const c = inputs.$[i]!;
      outMut.$[i] = d.vec4f(tone.neutral(tone.neutralInverse(c)), 0);
      outMut.$[i + 4] = d.vec4f(tone.aces(tone.acesInverse(c)), 0);
      outMut.$[i + 8] = d.vec4f(tone.reinhard(tone.reinhardInverse(c)), 0);
    });
    const pipe = root.createComputePipeline({ compute: kernel });
    await pipe.initAsync();
    const enc = root['~unstable'].createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    pass.dispatchWorkgroups(1);
    pass.end();
    root.device.queue.submit([enc.finish()]);

    const read = await out.read();
    for (let i = 0; i < samples.length; i++) {
      const s = samples[i]!;
      for (const base of [0, 4, 8]) {
        const got = read[base + i]!;
        expect(got.x).toBeCloseTo(s.x, 3);
        expect(got.y).toBeCloseTo(s.y, 3);
        expect(got.z).toBeCloseTo(s.z, 3);
      }
    }
    out.destroy();
  });
});

const pic = (r: number, g: number, b: number, a: number) => ({
  width: 1,
  height: 1,
  pixels: new Uint8Array([r, g, b, a]),
});

async function renderTwoSplats(root: TgpuRoot, reversed: boolean) {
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
    reversed,
  });
  view.jump();
  const pass = passes.create(root, {
    camera: view,
    color: screen.color,
    depth: screen.depth,
    clearColor: [0, 0, 0, 1],
  });

  // Front red splat at z=1 (dist 3 from eye at z=4), back blue splat at z=-1 (dist 5)
  const cloudData = splats.data({
    positions: new Float32Array([0, 0, -1, 0, 0, 1]),
    scales: new Float32Array([0.6, 0.6, 0.6, 0.6, 0.6, 0.6]),
    rotations: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1]),
    colors: new Float32Array([0, 0, 1, 1, 0, 0]),
    opacities: new Float32Array([0.8, 0.6]),
  });
  const cloud = splats.create(root, cloudData, { antialias: false });
  const drawn = pass.add(cloud.drawing);
  await pipelines.compile([cloud, pass]);

  const manual = frames.manual();
  const enc = root['~unstable'].createCommandEncoder();
  const frame = manual.begin(enc, 1 / 60);
  screen.fit();
  const cp = frame.encoder.beginComputePass();
  cloud.sort(cp);
  cp.end();
  pass.record(frame, [drawn]);
  root.device.queue.submit([enc.finish()]);
  manual.settle(frame, 'submitted');

  const rgba = await readCenterRgba(root, root.unwrap(screen.color.output), 64, 64);
  cloud.destroy();
  screen.destroy();
  return rgba;
}

/** A capture whose splat `i` holds `i` in its position: 16 bits on x, the rest on y. */
const indexed = (width: number, height: number, count: number) => {
  const meansL = new Uint8Array(width * height * 4);
  const meansU = new Uint8Array(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    meansL.set([i & 255, (i >>> 16) & 255, 0, 255], i * 4);
    meansU.set([(i >>> 8) & 255, i >>> 24, 0, 255], i * 4);
  }
  const flat = (...rgba: number[]) => {
    const pixels = new Uint8Array(width * height * 4);
    for (let at = 0; at < pixels.length; at += 4) pixels.set(rgba, at);
    return { width, height, pixels };
  };
  const codebook = Array.from({ length: 256 }, () => 0);
  return {
    meta: {
      version: 2,
      count,
      means: { mins: [0, 0, 0], maxs: [1, 1, 1] },
      scales: { codebook },
      sh0: { codebook },
    },
    pictures: {
      meansL: { width, height, pixels: meansL },
      meansU: { width, height, pixels: meansU },
      quats: flat(128, 128, 128, 252),
      scales: flat(0, 0, 0, 255),
      sh0: flat(0, 0, 0, 255),
    },
  };
};

const SIZE = 128;
/** Pixels per world unit at the origin. */
const FOCAL = SIZE / 2 / Math.tan(0.4) / 4;
/** Looks down z at the origin from 4 units away. */
const stage = (root: TgpuRoot, reversed: boolean) => {
  const size = { width: SIZE, height: SIZE };
  const view = cameras.orbit(root, {
    size,
    target: [0, 0, 0],
    distance: 4,
    yaw: 0,
    pitch: 0,
    fov: 0.8,
    reversed,
  });
  view.jump();
  return { size, view };
};
/** A round splat at the origin. */
const single = (opacity: number, scale: number) =>
  splats.data({
    positions: new Float32Array(3),
    scales: new Float32Array([scale, scale, scale]),
    rotations: new Float32Array([0, 0, 0, 1]),
    colors: new Float32Array([1, 1, 1]),
    opacities: new Float32Array([opacity]),
  });
/** Counts the texels that pass, as the radius in pixels of a disc of that area. */
const discOf = (values: Float32Array, passing: (value: number) => boolean) =>
  Math.sqrt(values.filter(passing).length / Math.PI);

/** The 16 bits behind a decoded position, stored as `log(1 + x)`. */
const stepOf = (value: number) => Math.round(Math.log1p(value) * 65535);

/** Where the normalized plateau Gaussian of opacity 0.9 falls to `solid`, in sigmas. */
const F_FLOOR = Math.exp(-4);
const sigmas = (solid: number) => Math.sqrt(-2 * Math.log(F_FLOOR + (1 - F_FLOOR) * (solid / 0.9)));

describe('splats on Dawn GPU', () => {
  it('composites overlapping splats in back-to-front order identically under standard and reversed-Z', async () => {
    const root = await gpuRoot();
    const standard = await renderTwoSplats(root, false);
    const reversed = await renderTwoSplats(root, true);

    // Premultiplied over: front red (a=0.6) over back blue (a=0.8) over black
    // R = 1 * 0.6 = 0.6; B = 1 * 0.8 * (1 - 0.6) = 0.32
    expect(standard[0]).toBeCloseTo(0.6, 1);
    expect(standard[1]).toBeCloseTo(0, 1);
    expect(standard[2]).toBeCloseTo(0.32, 1);

    expect(reversed[0]).toBeCloseTo(standard[0]!, 2);
    expect(reversed[1]).toBeCloseTo(standard[1]!, 2);
    expect(reversed[2]).toBeCloseTo(standard[2]!, 2);
  });

  it('depth-tests against opaque geometry so front splats draw over and rear splats occlude', async () => {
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
    const opaquePass = passes.create(root, {
      camera: view,
      color: screen.color,
      depth: screen.depth,
      clearColor: [0, 0, 0, 1],
    });
    const splatPass = passes.create(root, {
      camera: view,
      color: screen.color,
      depthTest: screen.depth,
    });

    // Opaque green wall at z = 0 (between front red splat at z=1 and rear blue splat at z=-1)
    const WallV = d.struct({ position: d.vec4f });
    const WallP = d.struct({ color: d.vec4f });
    const wall = opaquePass.add(
      passes.drawing({
        Vertex: WallV,
        color: passes.shaded,
        at: (v) => {
          'use gpu';
          const x = d.f32(v & 1) * 4 - 2;
          const y = d.f32(v >>> 1) * 4 - 2;
          return WallV({ position: cameras.toClip(d.vec3f(x, y, 0)) });
        },
        pixelOf: () => {
          'use gpu';
          return WallP({ color: d.vec4f(0, 1, 0, 1) });
        },
        primitive: { topology: 'triangle-strip' },
        draw: (p) => p.draw(4),
      }),
    );

    const cloudData = splats.data({
      positions: new Float32Array([0, 0, -1, 0, 0, 1]),
      scales: new Float32Array([0.6, 0.6, 0.6, 0.6, 0.6, 0.6]),
      rotations: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1]),
      colors: new Float32Array([0, 0, 1, 1, 0, 0]),
      opacities: new Float32Array([0.9, 0.5]),
    });
    const cloud = splats.create(root, cloudData, { antialias: false });
    const drawnSplats = splatPass.add(cloud.drawing);
    await pipelines.compile([cloud, opaquePass, splatPass]);

    const manual = frames.manual();
    const enc = root['~unstable'].createCommandEncoder();
    const frame = manual.begin(enc, 1 / 60);
    screen.fit();
    const cp = frame.encoder.beginComputePass();
    cloud.sort(cp);
    cp.end();
    opaquePass.record(frame, [wall]);
    splatPass.record(frame, [drawnSplats], { clear: false });
    root.device.queue.submit([enc.finish()]);
    manual.settle(frame, 'submitted');

    const rgba = await readCenterRgba(root, root.unwrap(screen.color.output), 64, 64);
    // Front red (a=0.5) over green wall = (0.5, 0.5, 0); rear blue is occluded => B ≈ 0!
    expect(rgba[0]).toBeCloseTo(0.5, 1);
    expect(rgba[1]).toBeCloseTo(0.5, 1);
    expect(rgba[2]).toBeLessThan(0.05);

    cloud.destroy();
    screen.destroy();
  });

  it('runs SOG v2 GPU decode, edit/shade hooks and shadow depth-only cutout on Dawn', async () => {
    const root = await gpuRoot();
    const surface = { width: 64, height: 64 };
    const screen = targets.create(root, surface, {
      color: { format: 'rgba8unorm', sampled: true },
    });
    const shadowTargets = targets.create(
      root,
      { width: 32, height: 32 },
      {
        shadow: { format: 'depth32float' },
      },
    );
    const view = cameras.orbit(root, {
      size: surface,
      target: [0, 0, 0],
      distance: 4,
      yaw: 0,
      pitch: 0,
    });
    view.jump();
    const colorPass = passes.create(root, {
      camera: view,
      color: screen.color,
      clearColor: [0, 0, 0, 1],
    });
    const shadowPass = passes.create(root, {
      camera: view,
      depth: shadowTargets.shadow,
    });

    const codebook = Array.from({ length: 256 }, () => 0);
    const scaleBook = Array.from({ length: 256 }, () => Math.log(0.6));
    const sog = splats.readSog(
      {
        version: 2,
        count: 1,
        means: { mins: [0, 0, 0], maxs: [0, 0, 0] },
        scales: { codebook: scaleBook },
        sh0: { codebook },
      },
      {
        meansL: pic(0, 0, 0, 255),
        meansU: pic(0, 0, 0, 255),
        quats: pic(128, 128, 128, 252),
        scales: pic(0, 0, 0, 255),
        sh0: pic(0, 0, 0, 255),
      },
    );
    const cloud = splats.create(root, sog, {
      untone: null,
      antialias: false,
      edit: (s) => {
        'use gpu';
        const next = splats.Splat(s);
        next.position = d.vec3f(0, 0, 0);
        return next;
      },
      shade: () => {
        'use gpu';
        return d.vec3f(0.25, 0.75, 0.5);
      },
    });
    const drawnColor = colorPass.add(cloud.drawing);
    const drawnShadow = shadowPass.add(cloud.drawing);
    await pipelines.compile([cloud, colorPass, shadowPass]);

    const manual = frames.manual();
    const enc = root['~unstable'].createCommandEncoder();
    const frame = manual.begin(enc, 1 / 60);
    screen.fit();
    shadowTargets.fit();
    const cp = frame.encoder.beginComputePass();
    cloud.sort(cp);
    cp.end();
    shadowPass.record(frame, [drawnShadow]);
    colorPass.record(frame, [drawnColor]);
    root.device.queue.submit([enc.finish()]);
    manual.settle(frame, 'submitted');

    const rgba = await readCenterRgba(root, root.unwrap(screen.color.output), 64, 64);
    expect(rgba[0]).toBeCloseTo(0.25, 1);
    expect(rgba[1]).toBeCloseTo(0.75, 1);
    expect(rgba[2]).toBeCloseTo(0.5, 1);

    cloud.destroy();
    shadowTargets.destroy();
    screen.destroy();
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

  it.each([
    { bands: 1, degree: 1 },
    { bands: 2, degree: 1 },
    { bands: 2, degree: 2 },
  ] as const)(
    'reads SH palette entries at row ends, $bands bands kept to $degree',
    async ({ bands, degree }) => {
      const root = await gpuRoot();
      const entries = 130;
      const labels = [0, 63, 64, 127, 128, 129];
      const stride = bands === 1 ? 3 : 8;

      // Entry `e` holds only the coefficient of z, e + 1 steps of the codebook
      const centroids = { width: 64 * stride, height: 3 };
      const pixels = new Uint8Array(centroids.width * centroids.height * 4);
      for (let e = 0; e < entries; e++) {
        const texel = (e >>> 6) * centroids.width + (e & 63) * stride + 1;
        pixels.set([e + 1, 0, e + 1, 255], texel * 4);
      }
      const { meta, pictures } = indexed(labels.length, 1, labels.length);
      const cloud = splats.create(
        root,
        splats.readSog(
          {
            ...meta,
            scales: { codebook: meta.scales.codebook.map(() => Math.log(0.1)) },
            shN: {
              count: entries,
              bands,
              codebook: Array.from({ length: 256 }, (_, i) => -i / 256),
            },
          },
          {
            ...pictures,
            shN: {
              labels: {
                width: labels.length,
                height: 1,
                pixels: new Uint8Array(labels.flatMap((label) => [label, 0, 0, 255])),
              },
              centroids: { ...centroids, pixels },
            },
          },
          { degree },
        ),
        {
          untone: null,
          edit: (s, index) => {
            'use gpu';
            const next = splats.Splat(s);
            next.position = d.vec3f((d.f32(index) - 2.5) * 0.2, 0, 0);
            return next;
          },
          shade: (s) => {
            'use gpu';
            seenMut.$[d.u32(std.round(s.position.x / 0.2 + 2.5))] = d.vec4f(s.color, 1);
            return d.vec3f(s.color);
          },
        },
      );
      const seen = root.createBuffer(d.arrayOf(d.vec4f, labels.length)).$usage('storage');
      const seenMut = seen.as('mutable');

      const size = { width: 64, height: 64 };
      const screen = targets.create(root, size, { color: { format: 'rgba8unorm' } });
      const view = cameras.orbit(root, {
        size,
        target: [0, 0, 0],
        distance: 4,
        yaw: 0,
        pitch: 0,
      });
      view.jump();
      const pass = passes.create(root, { camera: view, color: screen.color });
      const drawn = pass.add(cloud.drawing);
      await pipelines.compile([cloud, pass]);
      screen.fit();
      drawFrame(root, cloud, (frame) => pass.record(frame, drawn));

      const colors = await seen.read();
      labels.forEach((label, i) => {
        const x = (i - 2.5) * 0.2;
        const towards = -4 / Math.hypot(4, x);
        // Y/Z flip negates SH coefficient 1 (z axis)
        const lobe = 0.4886025119029199 * towards * ((label + 1) / 256);
        expect(colors[i]!.x, `entry ${label}`).toBeCloseTo(0.5 + lobe, 2);
        expect(colors[i]!.y, `entry ${label}`).toBeCloseTo(0.5, 2);
        expect(colors[i]!.z, `entry ${label}`).toBeCloseTo(0.5 + lobe, 2);
      });

      seen.destroy();
      cloud.destroy();
      screen.destroy();
    },
  );

  it.each([false, true])('caps a colour splat at 2.83 sigma, reversed: %s', async (reversed) => {
    const root = await gpuRoot();
    const { size, view } = stage(root, reversed);
    const screen = targets.create(root, size, { color: { format: 'rgba8unorm' } });
    screen.fit();
    const pass = passes.create(root, { camera: view, color: screen.color });
    const cloud = splats.create(root, single(0.9, 0.4), { antialias: false });
    const drawn = pass.add(cloud.drawing);
    await pipelines.compile([cloud, pass]);
    drawFrame(root, cloud, (frame) => pass.record(frame, drawn));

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

  it('keeps reactive values outside the ellipse with an extra output attached', async () => {
    const root = await gpuRoot();
    const { size, view } = stage(root, false);
    const screen = targets.create(root, size, {
      color: { format: 'rgba8unorm', sampled: true },
      reactive: { format: 'r8unorm', sampled: true },
    });
    screen.fit();
    const pass = passes.create(root, {
      camera: view,
      color: screen.color,
      outputs: {
        reactive: {
          target: screen.reactive,
          write: splats.reactive,
          clearColor: { r: 0.5, g: 0, b: 0, a: 1 },
        },
      },
    });
    // Faint enough that its octagon's corners fall below the cutoff
    const cloud = splats.create(root, single(0.1, 0.3), { antialias: false });
    const drawn = pass.add(cloud.drawing);
    await pipelines.compile([cloud, pass]);
    drawFrame(root, cloud, (frame) => pass.record(frame, drawn));

    const reactive = await readTexels(root, root.unwrap(screen.reactive.output), Uint8Array, 1);
    const color = await readTexels(root, root.unwrap(screen.color.output), Uint8Array, 4);
    expect(reactive[(SIZE / 2) * SIZE + SIZE / 2]).toBeCloseTo(25, -0.5);
    const covered = reactive.filter((value) => value < 100).length;
    expect(covered).toBeGreaterThan(500);
    // Every texel holds the splat's coverage or what was there, and never a zero from a corner
    expect(reactive.filter((value) => value === 0).length).toBe(0);
    expect(reactive.filter((value) => value === 127 || value === 128).length).toBe(
      SIZE * SIZE - covered,
    );
    expect(color.filter((value, at) => at % 4 === 3 && value > 0).length).toBe(covered);

    cloud.destroy();
    screen.destroy();
  });

  it.each([false, true])('cuts a shadow splat to its ellipse, reversed: %s', async (reversed) => {
    const root = await gpuRoot();
    const { size, view } = stage(root, reversed);
    const screen = targets.create(root, size, { shadow: { format: 'depth32float' } });
    screen.fit();
    const pass = passes.create(root, { camera: view, depth: screen.shadow });
    const cloud = splats.create(root, single(0.9, 0.2), { antialias: false });
    const drawn = pass.add(cloud.drawing);
    await pipelines.compile([cloud, pass]);

    const empty = reversed ? 0 : 1;
    const radiusAt = async (solid: number) => {
      cloud.settings.patch({ solid });
      drawFrame(root, cloud, (frame) => pass.record(frame, drawn));
      const depth = await readTexels(root, root.unwrap(screen.shadow.output), Float32Array, 1);
      return discOf(depth, (value) => value !== empty);
    };
    const sigma = 0.2 * FOCAL;
    expect(await radiusAt(0.35)).toBeCloseTo(sigma * sigmas(0.35), 0);
    expect(await radiusAt(0.7)).toBeCloseTo(sigma * sigmas(0.7), 0);
    expect(await radiusAt(0)).toBeCloseTo(sigma * sigmas(1 / 255), 0);
    expect(await radiusAt(0.95)).toBe(0);

    cloud.destroy();
    screen.destroy();
  });
});

/** Renders `drawings` once from `yaw` around the origin, after `sort`, and reads every texel. */
async function renderFrom(
  root: TgpuRoot,
  yaw: number,
  drawings: readonly passes.Compound<splats.Seen, splats.Corner>[],
  sort: (pass: TgpuComputePass) => void,
): Promise<Uint8Array> {
  const size = { width: 64, height: 64 };
  const screen = targets.create(root, size, { color: { format: 'rgba8unorm', sampled: true } });
  screen.fit();
  const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 4, yaw, pitch: 0 });
  view.jump();
  const pass = passes.create(root, { camera: view, color: screen.color, clearColor: [0, 0, 0, 1] });
  const drawn = drawings.map((drawing) => pass.add(drawing));
  await pipelines.compile([pass]);
  const manual = frames.manual();
  const encoder = root.createCommandEncoder();
  const frame = manual.begin(encoder, 1 / 60);
  const compute = encoder.beginComputePass();
  sort(compute);
  compute.end();
  pass.record(frame, drawn);
  encoder.submit();
  manual.settle(frame, 'submitted');
  const texels = await readTexels(root, root.unwrap(screen.color.output), Uint8Array, 4);
  pass.destroy();
  screen.destroy();
  return texels;
}

const largestDifference = (a: Uint8Array, b: Uint8Array) =>
  a.reduce((most, value, at) => Math.max(most, Math.abs(value - b[at]!)), 0);

/** Round splats of opacity 0.6 at `positions`, coloured by `colors`. */
const cloudOf = (positions: number[], colors: number[]) =>
  splats.data({
    positions: new Float32Array(positions),
    scales: new Float32Array(positions.length).fill(0.6),
    rotations: new Float32Array((positions.length / 3) * 4).map((_, at) => (at % 4 === 3 ? 1 : 0)),
    colors: new Float32Array(colors),
    opacities: new Float32Array(positions.length / 3).fill(0.6),
  });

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
  raw[12] = degree;
  raw[13] = 12;
  let at = 16 + count * 9;
  for (let k = 0; k < count; k++) raw[at++] = 255;
  raw.fill(128, at, at + count * 3);
  at += count * 3;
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
async function shColors(
  root: TgpuRoot,
  data: splats.Data,
  rotation: readonly [number, number, number, number],
) {
  const count = data.count;
  const seen = root.createBuffer(d.arrayOf(d.vec4f, count)).$usage('storage');
  const seenMut = seen.as('mutable');
  const cloud = splats.create(root, data, {
    untone: null,
    antialias: false,
    settings: { rotation: d.vec4f(...rotation) },
    shade: (s) => {
      'use gpu';
      const k = d.u32(std.round((std.log(s.scale.x) + 10) * 16) - 100);
      seenMut.$[k] = d.vec4f(s.color, 1);
      return d.vec3f(s.color);
    },
  });
  const size = { width: 32, height: 32 };
  const screen = targets.create(root, size, { color: { format: 'rgba8unorm' } });
  screen.fit();
  const view = cameras.orbit(root, {
    size,
    target: [0, 0, 0],
    distance: 4,
    pitchRange: [-1.5708, 1.5708],
  });
  const pass = passes.create(root, { camera: view, color: screen.color });
  const drawn = pass.add(cloud.drawing);
  await pipelines.compile([cloud, pass]);

  const results: { name: string; eye: number[]; colors: d.v4f[] }[] = [];
  for (const axis of AXES) {
    view.goal.yaw = axis.yaw;
    view.goal.pitch = axis.pitch;
    view.jump();
    seen.write(Array.from({ length: count }, () => d.vec4f()));
    drawFrame(root, cloud, (frame) => pass.record(frame, drawn));
    const eye = cameras.eyeOf({ ...axis, distance: 4, target: [0, 0, 0] }, [0, 0, 0]);
    results.push({ name: axis.name, eye: [...eye], colors: await seen.read() });
  }
  seen.destroy();
  cloud.destroy();
  screen.destroy();
  return results;
}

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

      both.destroy();
      near.destroy();
      middle.destroy();
      merged.destroy();
    },
  );

  it('turns the normal shading sees toward the camera for splats facing either way', async () => {
    const root = await gpuRoot();
    const seen = root.createBuffer(d.arrayOf(d.vec4f, 2)).$usage('storage');
    const seenMut = seen.as('mutable');
    // Two flat splats, the second turned 180° about x, so their shortest axes oppose
    const flat = splats.data({
      positions: new Float32Array([-0.5, 0, 0, 0.5, 0, 0]),
      scales: new Float32Array([0.3, 0.3, 0.01, 0.3, 0.3, 0.01]),
      rotations: new Float32Array([0, 0, 0, 1, 1, 0, 0, 0]),
      colors: new Float32Array(6).fill(1),
      opacities: new Float32Array([0.9, 0.9]),
    });
    const light = d.vec3f(0.3, 0.2, 1);
    const cloud = splats.create(root, flat, {
      antialias: false,
      shade: (s, point) => {
        'use gpu';
        const lit = std.max(std.dot(point.normal, std.normalize(light)), 0);
        seenMut.$[std.select(d.u32(0), d.u32(1), s.position.x > 0)] = d.vec4f(
          point.normal,
          std.dot(point.normal, point.view),
        );
        return s.color * lit;
      },
    });
    const size = { width: 32, height: 32 };
    const screen = targets.create(root, size, { color: { format: 'rgba8unorm' } });
    screen.fit();
    const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 4, pitch: 0 });
    const pass = passes.create(root, { camera: view, color: screen.color });
    const drawn = pass.add(cloud.drawing);
    await pipelines.compile([cloud, pass]);

    for (const [yaw, facing] of [
      [0, 1],
      [Math.PI, -1],
    ] as const) {
      view.goal.yaw = yaw;
      view.jump();
      drawFrame(root, cloud, (frame) => pass.record(frame, drawn));
      const [a, b] = await seen.read();
      for (const normal of [a!, b!]) {
        expect(normal.x).toBeCloseTo(0, 5);
        expect(normal.y).toBeCloseTo(0, 5);
        expect(normal.z).toBeCloseTo(facing, 5);
        expect(normal.w).toBeGreaterThan(0.9);
      }
    }

    seen.destroy();
    cloud.destroy();
    screen.destroy();
  });

  it.each([1, 2, 3] as const)(
    'matches quantized SPZ SH to its float reference and the SH basis, degree %s',
    async (degree) => {
      const root = await gpuRoot();
      const fromBytes = await splats.read(isolatedSpz(degree));
      const fromFloats = isolatedColumns(degree);
      const half = Math.SQRT1_2;
      const rotations = [
        [0, 0, 0, 1],
        [0.5, 0.5, 0.5, 0.5],
        [half, 0, 0, half],
      ] as const;
      for (const rotation of rotations) {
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
            expect(color.w, at).toBe(1);
            expect(color.x, at).toBeCloseTo(expected[0]!, 3);
            expect(color.y, at).toBeCloseTo(expected[1]!, 3);
            expect(color.z, at).toBeCloseTo(expected[2]!, 3);
            const other = floats[view]!.colors[k]!;
            expect(other.x, at).toBeCloseTo(color.x, 4);
            expect(other.y, at).toBeCloseTo(color.y, 4);
            expect(other.z, at).toBeCloseTo(color.z, 4);
          });
        });
      }
    },
  );
});

describe('SOG v3 and splats.stream on Dawn GPU', () => {
  it('decodes SOG v3 exp-map rotations, over-unity plateau opacity and 24-bit SH labels', async () => {
    const root = await gpuRoot();
    // 2 splats: [0] identity exp-map & opacity byte 204 (A=1.0), [1] 90° about X & byte 255 (A=1.5625)
    const exp90X = Math.round(128 + 127 * 0.5); // r = 0.5 => theta = pi/4 => 90° about X
    const scaleBook = Array.from({ length: 256 }, () => Math.log(0.25));
    const colorBook = Array.from({ length: 256 }, (_, i) => (i - 128) / 64);

    // 24-bit label test: label = 65_537 => row = 1024, col = 1 (blue byte = 1!)
    const bigLabel = 65_537;
    const stride = 3;
    const cW = 64 * stride;
    const cH = Math.ceil((bigLabel + 1) / 64);
    const centroidsPixels = new Uint8Array(cW * cH * 4).fill(128);
    const cy = bigLabel >>> 6;
    const cx = (bigLabel & 63) * stride + 2; // coeff 2 (-C1 * x)
    centroidsPixels.set([192, 128, 64, 255], (cy * cW + cx) * 4);

    const meta: splats.SogMeta = {
      version: 3,
      count: 2,
      means: { mins: [0, 0, 0], maxs: [0, 0, 0] },
      scales: { codebook: scaleBook },
      sh0: { codebook: colorBook },
      shN: { count: bigLabel + 1, bands: 1, codebook: colorBook },
    };
    const sog = splats.readSog(meta, {
      meansL: { width: 2, height: 1, pixels: new Uint8Array([0, 0, 0, 255, 0, 0, 0, 255]) },
      meansU: { width: 2, height: 1, pixels: new Uint8Array([0, 0, 0, 255, 0, 0, 0, 255]) },
      quats: {
        width: 2,
        height: 1,
        pixels: new Uint8Array([128, 128, 128, 255, exp90X, 128, 128, 255]),
      },
      scales: { width: 2, height: 1, pixels: new Uint8Array([0, 0, 0, 255, 0, 0, 0, 255]) },
      sh0: {
        width: 2,
        height: 1,
        pixels: new Uint8Array([128, 128, 128, 204, 128, 128, 128, 255]),
      },
      shN: {
        labels: {
          width: 2,
          height: 1,
          pixels: new Uint8Array([
            bigLabel & 255,
            (bigLabel >>> 8) & 255,
            (bigLabel >>> 16) & 255,
            255,
            0,
            0,
            0,
            255,
          ]),
        },
        centroids: { width: cW, height: cH, pixels: centroidsPixels },
      },
    });

    const cloud = splats.create(root, sog, { untone: null, antialias: false });
    const out = root.createBuffer(d.arrayOf(d.vec4f, 4)).$usage('storage');
    const outMut = out.as('mutable');
    const { splat } = cloud.gpu;
    const readKernel = tgpu.computeFn({
      workgroupSize: [2],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      const s = splat(gid.x);
      outMut.$[gid.x * 2] = d.vec4f(s.rotation);
      outMut.$[gid.x * 2 + 1] = d.vec4f(s.color, s.opacity);
    });
    const enc = root.createCommandEncoder();
    const cp = enc.beginComputePass();
    cp.setPipeline(root.createComputePipeline({ compute: readKernel }));
    cp.dispatchWorkgroups(1);
    cp.end();
    enc.submit();

    const vals = await out.read();
    // Splat 0: identity before flipYZ => [1, 0, 0, 0] after 180° X flip, opacity = (204/204)^2 = 1.0
    expect(Math.abs(vals[0]!.x)).toBeCloseTo(1, 3);
    expect(vals[1]!.w).toBeCloseTo(1.0, 2);
    // Splat 1: 90° X exp-map + 180° X flip => ~270° X ([±sqrt(0.5), 0, 0, ∓sqrt(0.5)]), opacity = (255/204)^2 = 1.5625
    expect(Math.abs(vals[2]!.x)).toBeCloseTo(Math.SQRT1_2, 2);
    expect(Math.abs(vals[2]!.w)).toBeCloseTo(Math.SQRT1_2, 2);
    expect(vals[3]!.w).toBeCloseTo(1.5625, 2);

    // Plateau core widening check: opacity 1.5625 covers significantly more >0.95 pixels than opacity 1.0
    const { size, view } = stage(root, false);
    const screen = targets.create(root, size, { color: { format: 'rgba8unorm', sampled: true } });
    screen.fit();
    const pass = passes.create(root, {
      camera: view,
      color: screen.color,
      clearColor: [0, 0, 0, 0],
    });
    const renderOne = async (op: number) => {
      const c = splats.create(root, single(op, 0.25), { antialias: false });
      const dr = pass.add(c.drawing);
      await pipelines.compile([c, pass]);
      drawFrame(root, c, (frame) => pass.record(frame, dr));
      const rgba = await readTexels(root, root.unwrap(screen.color.output), Uint8Array, 4);
      c.destroy();
      let solidPx = 0;
      for (let i = 3; i < rgba.length; i += 4) if (rgba[i]! >= 245) solidPx++;
      return solidPx;
    };
    const coreAt1 = await renderOne(1.0);
    const coreAt156 = await renderOne(1.5625);
    expect(coreAt156).toBeGreaterThan(coreAt1 * 3);

    out.destroy();
    cloud.destroy();
    screen.destroy();
  });

  it('streams multi-LOD chunks on Dawn, tints via chunk.level and sorts in splats.group', async () => {
    const root = await gpuRoot();
    const surface = { width: 64, height: 64 };
    const screen = targets.create(root, surface, {
      color: { format: 'rgba8unorm', sampled: true },
      depth: { format: 'depth32float' },
    });
    screen.fit();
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

    const scaleBook = Array.from({ length: 256 }, () => Math.log(0.7));
    const colorBook = Array.from({ length: 256 }, () => 0); // DC = 0.5
    const makeUnit = (count: number): { meta: splats.SogMeta; pics: splats.SogPictures } => ({
      meta: {
        version: 3,
        count,
        means: { mins: [0, 0, 0], maxs: [0, 0, 0] },
        scales: { codebook: scaleBook },
        sh0: { codebook: colorBook },
      },
      pics: {
        meansL: { width: count, height: 1, pixels: new Uint8Array(count * 4).fill(128) },
        meansU: { width: count, height: 1, pixels: new Uint8Array(count * 4).fill(128) },
        quats: { width: count, height: 1, pixels: new Uint8Array(count * 4).fill(128) },
        scales: { width: count, height: 1, pixels: new Uint8Array(count * 4).fill(0) },
        sh0: { width: count, height: 1, pixels: new Uint8Array(count * 4).fill(204) },
      },
    });
    const fine = makeUnit(16);
    const coarse = makeUnit(4);
    const units: Record<string, { meta: splats.SogMeta; pics: splats.SogPictures }> = {
      '0_0/': fine,
      '1_0/': coarse,
    };

    const meta: splats.LodMeta = {
      version: 1,
      lodLevels: 2,
      counts: [16, 4],
      filenames: ['0_0/meta.json', '1_0/meta.json'],
      tree: {
        bound: { min: [-1, -1, -1], max: [1, 1, 1] },
        lods: {
          '0': { file: 0, offset: 0, count: 16 },
          '1': { file: 1, offset: 0, count: 4 },
        },
      },
    };
    const load: splats.Load = async (path) => {
      const dir = path.slice(0, path.lastIndexOf('/') + 1);
      if (path.endsWith('meta.json')) {
        return new TextEncoder().encode(JSON.stringify(units[dir]!.meta));
      }
      return new TextEncoder().encode(path);
    };
    const decode = async ({ bytes }: { bytes: Uint8Array }) => {
      const path = new TextDecoder().decode(bytes);
      const dir = path.slice(0, path.lastIndexOf('/') + 1);
      const file = path.slice(path.lastIndexOf('/') + 1);
      const p = units[dir]!.pics;
      const plane =
        file === 'means_l.webp'
          ? p.meansL
          : file === 'means_u.webp'
            ? p.meansU
            : file === 'quats.webp'
              ? p.quats
              : file === 'scales.webp'
                ? p.scales
                : p.sh0;
      return plane as { width: number; height: number; pixels: Uint8Array<ArrayBuffer> };
    };

    const lod = splats.readLod(meta, load, { degree: 0, decode });
    // Tint LOD 0 green and LOD 1 blue via `Chunk`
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
    // Front red static splat at z=1 sorted with streamed cloud at z=0 in splats.group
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
    const drawn = pass.add(grouped.drawing);
    await pipelines.compile([streamed, grouped, pass]);

    const manual = frames.manual();
    const runTick = (t: number) => {
      const enc = root.createCommandEncoder();
      const frame = manual.begin(enc, t);
      streamed.update(frame);
      const cp = frame.encoder.beginComputePass();
      grouped.sort(cp);
      cp.end();
      pass.record(frame, [drawn]);
      enc.submit();
      manual.settle(frame, 'submitted');
    };

    for (let i = 0; i < 25; i++) {
      runTick(i / 60);
      await new Promise((r) => setTimeout(r, 2));
    }
    expect(streamed.loading).toBe(0);
    expect(streamed.levels).toEqual([16, 0]);

    // Red (a=0.5) over green LOD 0 => R ≈ 0.5, G ≈ 0.5, B ≈ 0
    const rgbaLod0 = await readCenterRgba(root, root.unwrap(screen.color.output), 64, 64);
    expect(rgbaLod0[0]).toBeCloseTo(0.5, 1);
    expect(rgbaLod0[1]).toBeGreaterThan(0.4);
    expect(rgbaLod0[2]).toBeLessThan(0.08);

    // Lower budget so it crossfades smoothly to coarse LOD 1 (blue) => R ≈ 0.5, G ≈ 0, B ≈ 0.5
    streamed.setBudget(8);
    for (let i = 0; i < 25; i++) runTick(1.0 + i * 0.02);
    expect(streamed.levels).toEqual([0, 4]);
    const rgbaLod1 = await readCenterRgba(root, root.unwrap(screen.color.output), 64, 64);
    expect(rgbaLod1[0]).toBeCloseTo(0.5, 1);
    expect(rgbaLod1[1]).toBeLessThan(0.08);
    expect(rgbaLod1[2]).toBeGreaterThan(0.4);

    grouped.destroy();
    front.destroy();
    streamed.destroy();
    pass.destroy();
    screen.destroy();
  });
});
