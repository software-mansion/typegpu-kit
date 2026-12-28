import * as cameras from '../../src/cameras.ts';
import * as frames from '../../src/frames.ts';
import * as history from '../../src/history.ts';
import * as passes from '../../src/passes.ts';
import * as post from '../../src/post/post.ts';
import * as targets from '../../src/targets.ts';
import type { SizeSource } from '../../src/targets.ts';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { expect, it } from 'vitest';
import * as taa from '../../src/post/taa.ts';

const SIZE = 32;

// A white rectangle from `left` to `right` in clip space, full height, at an offset kept in a
// history so its motion is known.
const Corner = d.struct({ position: d.vec4f });
const span = tgpu.accessor(d.vec2f);

const at = (vertexIndex: number, _instanceIndex: number) => {
  'use gpu';
  const xs = [0, 1, 0, 0, 1, 1];
  const ys = [-1, -1, 1, 1, -1, 1];
  const x = std.mix(span.$.x, span.$.y, d.f32(xs[vertexIndex]));
  return Corner({ position: d.vec4f(x, d.f32(ys[vertexIndex]), 0.5, 1) });
};
const white = () => {
  'use gpu';
  return d.vec4f(1);
};

const clipX = (pixel: number) => (pixel / SIZE) * 2 - 1;

async function setup(brightness = 1) {
  const bright = () => {
    'use gpu';
    return d.vec4f(d.vec3f(brightness), 1);
  };
  const root = await gpuRoot();
  const screen = targets.create(
    root,
    { width: SIZE, height: SIZE },
    {
      hdr: { format: 'rgba16float', sampled: true },
      motion: { format: 'rg16float', sampled: true },
      depth: { format: 'depth24plus', sampled: true },
    },
  );
  const switched = { on: true };
  const aa = taa.create(root, {
    source: screen.hdr,
    motion: screen.motion,
    depth: screen.depth,
    enabled: () => switched.on,
  });
  const scene = passes.create(root, {
    color: screen.hdr,
    depth: screen.depth,
    motion: screen.motion,
    jitter: aa.jitter,
  });
  const now = root.createUniform(d.vec2f);
  const before = root.createUniform(d.vec2f);
  const placed = { at: d.vec2f(), shown: d.vec2f() };
  scene.add(
    passes
      .drawing({
        Vertex: Corner,
        at,
        pixelOf: bright,
        draw: (pass) => pass.draw(6),
      })
      .pipe((cfg) => cfg.with(span, history.temporal(now, before))),
  );
  await Promise.all([aa.initAsync(), scene.initAsync()]);

  const loop = frames.create(root, (frame) => {
    now.write(placed.at);
    before.write(placed.shown);
    placed.shown = placed.at;
    scene.record(frame);
    aa.record(frame.encoder);
  });
  const frame = () => loop.run(0);

  return { root, aa, placed, frame, switched };
}

/** The red channel of a row of an `rgba16float` SIZE × SIZE texture. */
const row = async (root: TgpuRoot, texture: GPUTexture, y: number) =>
  (await reds(root, texture, SIZE, SIZE))[y]!;

it('settles an edge on a share of each pixel and follows a moving rectangle without a trail', async () => {
  const { root, aa, placed, frame, switched } = await setup();
  const shown = () => row(root, root.unwrap(aa.output), 16);

  // The edge crosses pixel 10 three tenths in, so seven tenths of it are white.
  placed.at = d.vec2f(clipX(10.3), 1);
  switched.on = false;
  frame();
  expect((await shown()).slice(9, 12)).toEqual([0, 1, 1]);
  switched.on = true;
  for (let i = 0; i < 12; i++) frame();
  closeTo(await shown(), [
    ...Array<number>(10).fill(0),
    0.5908203125,
    ...Array<number>(21).fill(1),
  ]);

  // Eight pixels wide, moving right 0.7 pixels a frame, printed by the first resolve
  for (let i = 0; i < 16; i++) {
    placed.at = d.vec2f(clipX(4 + i * 0.7), clipX(12 + i * 0.7));
    frame();
  }
  closeTo(
    await shown(),
    [
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0498046875, 0.4931640625, 0.99951171875, 1, 1, 1, 1,
      1, 0.9326171875, 0.4091796875, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
  );
});

it('shows the share of a pixel a lamp covers and gives bloom most of its light', async () => {
  const { root, aa, placed, frame, switched } = await setup(40);
  const lit = post.picture(root, {
    source: aa,
    fragment: (uv) => {
      'use gpu';
      return d.vec4f(aa.radiance(post.sample(uv)), 1);
    },
  });
  const read = async () => {
    const encoder = root.createCommandEncoder();
    lit.record(encoder);
    encoder.submit();
    return {
      shown: (await row(root, root.unwrap(aa.output), 16))[11]!,
      light: (await row(root, root.unwrap(lit.output), 16))[11]!,
    };
  };
  // Covers pixel 10 and a quarter of pixel 11, whose mean is 10
  placed.at = d.vec2f(clipX(10), clipX(11.25));
  for (let i = 0; i < 56; i++) frame();
  const cycle: { shown: number; light: number }[] = [];
  for (let i = 0; i < 8; i++) {
    frame();
    cycle.push(await read());
  }
  const mean = (key: 'shown' | 'light') => cycle.reduce((sum, each) => sum + each[key], 0) / 8;
  expect(mean('shown')).toBeLessThan(1);
  // The box around history takes some of it
  expect(mean('light')).toBeGreaterThan(7);
  expect(mean('light')).toBeLessThan(12);

  // The source's alpha means nothing while off
  switched.on = false;
  frame();
  const off = await read();
  expect(off.light).toBeCloseTo(off.shown);
});

// A rectangle standing still in the world, x from 0 to 2.5, that writes no motion, under a camera
// at z = 5 with a 90° view, so a pixel at z = 0 spans 10 / SIZE.
const Point = d.struct({ position: d.vec4f });
const still = (vertexIndex: number, _instanceIndex: number) => {
  'use gpu';
  const xs = [0, 1, 0, 0, 1, 1];
  const ys = [-1, -1, 1, 1, -1, 1];
  const world = d.vec3f(d.f32(xs[vertexIndex]) * 2.5, d.f32(ys[vertexIndex]) * 10, 0);
  return Point({ position: cameras.current.$.viewProjection * d.vec4f(world, 1) });
};

async function panning(withCamera: boolean, withMotion = true, reversed = false) {
  const root = await gpuRoot();
  const screen = targets.create(
    root,
    { width: SIZE, height: SIZE },
    {
      hdr: { format: 'rgba16float', sampled: true },
      motion: { format: 'rg16float', sampled: true },
      depth: { format: 'depth24plus', sampled: true },
    },
  );
  const view = cameras.custom(root, { reversed });
  const aa = taa.create(root, {
    source: screen.hdr,
    ...(withMotion && { motion: screen.motion }),
    depth: screen.depth,
    ...(withCamera && { camera: view }),
  });
  const scene = passes.create(root, {
    color: screen.hdr,
    depth: screen.depth,
    motion: screen.motion,
    camera: view,
    jitter: aa.jitter,
  });
  scene.add(
    passes.drawing({
      Vertex: Point,
      at: still,
      pixelOf: white,
      only: 'color',
      draw: (pass) => pass.draw(6),
    }),
  );
  await Promise.all([aa.initAsync(), scene.initAsync()]);

  // Column-major: a 90° perspective into WebGPU's depth from 0 to 1, near 0.1 and far 100, or
  // from 1 to 0 when reversed, and a view from (x, 0, 5) down -z.
  const [near, far] = reversed ? [100, 0.1] : [0.1, 100];
  const projection = new Float32Array(16);
  projection.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, far / (near - far), -1]);
  projection[14] = (near * far) / (near - far);
  const frame = (x: number) => {
    const eye = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -x, 0, -5, 1]);
    view.write(eye, projection);
    const encoder = root.createCommandEncoder();
    scene.record(encoder);
    aa.record(encoder);
    encoder.submit();
  };

  // The camera pans left a pixel a frame, so the rectangle moves right across the screen.
  for (let i = 0; i < 16; i++) frame(5 - (i * 10) / SIZE);
  const seen = await row(root, root.unwrap(aa.output), 16);
  root.destroy();
  return seen;
}

it('moves what writes no motion as the camera moves it, from its depth, reversed or not', async () => {
  const followed = await panning(true);
  const stuck = await panning(false);
  const motionless = await panning(true, false);

  // The rectangle, 8 pixels wide, covers pixels 15 to 22 at the last frame. Held still, the
  // history smears it a pixel behind and lags its leading edge.
  expect(followed.slice(15, 23).every((shade) => shade > 0.95)).toBe(true);
  expect(followed[14]).toBeLessThan(0.05);
  expect(followed[23]).toBeLessThan(0.05);
  expect(stuck[14]).toBeGreaterThan(0.3);
  expect(stuck[22]).toBeLessThan(0.7);
  // A TAA given no motion moves every pixel with the camera.
  expect(motionless).toEqual(followed);

  const reversed = await panning(true, true, true);
  expect(reversed.slice(15, 23).every((shade) => shade > 0.95)).toBe(true);
  expect(Math.max(reversed[14]!, reversed[23]!)).toBeLessThan(0.05);
});

/** A channel, red by default, of the top-left texels of an `rgba16float` texture. */
async function reds(root: TgpuRoot, texture: GPUTexture, width: number, height: number, i = 0) {
  const bytesPerRow = Math.ceil((texture.width * 8) / 256) * 256;
  const buffer = root.device.createBuffer({
    size: bytesPerRow * texture.height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = root.device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, [
    texture.width,
    texture.height,
  ]);
  root.device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const halves = new Float16Array(buffer.getMappedRange().slice(0));
  buffer.destroy();
  return Array.from({ length: height }, (_row, y) =>
    Array.from({ length: width }, (_column, x) => halves[(y * bytesPerRow) / 2 + x * 4 + i]!),
  );
}

/** Samples `image` at `width` × `height` pixel centres, between its texels by bilinear weights. */
function stretch(image: number[][], width: number, height: number) {
  const rows = image.length;
  const columns = image[0]!.length;
  const texel = (x: number, y: number) =>
    image[Math.min(rows - 1, Math.max(0, y))]![Math.min(columns - 1, Math.max(0, x))]!;
  return Array.from({ length: height }, (_row, y) =>
    Array.from({ length: width }, (_column, x) => {
      const u = ((x + 0.5) * columns) / width - 0.5;
      const v = ((y + 0.5) * rows) / height - 0.5;
      const [i, j] = [Math.floor(u), Math.floor(v)];
      const [s, t] = [u - i, v - j];
      const top = texel(i, j) * (1 - s) + texel(i + 1, j) * s;
      const bottom = texel(i, j + 1) * (1 - s) + texel(i + 1, j + 1) * s;
      return top * (1 - t) + bottom * t;
    }),
  );
}

/** Averages each `n` × `n` block of `image`. */
function shrink(image: number[][], n: number) {
  return Array.from({ length: image.length / n }, (_row, y) =>
    Array.from({ length: image[0]!.length / n }, (_column, x) => {
      let sum = 0;
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) sum += image[y * n + j]![x * n + i]!;
      return sum / (n * n);
    }),
  );
}

const closeTo = (seen: number[], printed: number[]) =>
  seen.forEach((shade, x) => expect(shade).toBeCloseTo(printed[x]!, 3));

const rms = (a: number[][], b: number[][]) => {
  const squares = a.flatMap((line, y) => line.map((value, x) => (value - b[y]![x]!) ** 2));
  return Math.sqrt(squares.reduce((sum, value) => sum + value, 0) / squares.length);
};

/** Output pixels across the upscaling tests' picture. */
const OUTPUT = 48;
/** Rings whose spacing narrows from many source pixels at the middle to under one at the edge. */
const RINGS = 70;

// A full-screen triangle carrying its picture's UV, so jitter moves what each pixel sees
const Texel = d.struct({ position: d.vec4f, uv: d.vec2f });
const Tinted = d.struct({ color: d.vec4f });
const plate = (vertexIndex: number) => {
  'use gpu';
  const xs = [-1, 3, -1];
  const ys = [-1, -1, 3];
  const x = d.f32(xs[vertexIndex]);
  const y = d.f32(ys[vertexIndex]);
  return Texel({ position: d.vec4f(x, y, 0.5, 1), uv: d.vec2f(x + 1, 1 - y) * 0.5 });
};
const rings = (texel: d.Infer<typeof Texel>) => {
  'use gpu';
  const from = texel.uv - 0.5;
  const shade = 0.5 + 0.5 * std.cos(RINGS * std.dot(from, from) * Math.PI);
  return Tinted({ color: d.vec4f(shade, shade, shade, 1) });
};

/**
 * Draws the rings into an `hdr` target of `side` pixels, or the `resolution` of it, and resolves
 * them `frames` times, at `size` if given, or shows one frame as drawn for none. `traced` jitters
 * the rings' UV in place of the triangle.
 */
async function ringsThrough(
  root: TgpuRoot,
  side: number,
  options: { frames: number; resolution?: number; size?: SizeSource; traced?: boolean },
) {
  const screen = targets.create(
    root,
    { width: side, height: side },
    { hdr: { format: 'rgba16float', sampled: true } },
    { resolution: options.resolution ?? 1 },
  );
  const aa = taa.create(root, {
    source: screen.hdr,
    depth: null,
    region: screen.hdr.region,
    enabled: () => options.frames > 0,
    ...(options.size && { size: options.size }),
  });
  const { traced = false } = options;
  const scene = passes.create(root, {
    color: screen.hdr,
    ...(traced ? {} : { jitter: aa.jitter }),
  });
  const trace = (texel: d.Infer<typeof Texel>) => {
    'use gpu';
    return rings(Texel({ position: texel.position, uv: aa.unjitter(texel.uv) }));
  };
  scene.add(
    passes.drawing({
      Vertex: Texel,
      at: plate,
      pixelOf: traced ? trace : rings,
      draw: (pass) => pass.draw(3),
    }),
  );
  for (let i = 0; i < Math.max(1, options.frames); i++) {
    const encoder = root.createCommandEncoder();
    scene.record(encoder);
    aa.record(encoder);
    encoder.submit();
  }
  const { width, height } = aa.region;
  return reds(root, root.unwrap(aa.output), width, height);
}

it('resolves rings finer than a source pixel closer to the full picture than a stretch does', async () => {
  const root = await gpuRoot();
  const truth = shrink(await ringsThrough(root, OUTPUT * 4, { frames: 0 }), 4);
  const size = { width: OUTPUT, height: OUTPUT };

  // At 1.5, a texture two thirds the size; at 1.3, the region a resolution draws of a full one.
  // Five cycles of jitter each.
  for (const [side, resolution] of [
    [OUTPUT / 1.5, 1],
    [OUTPUT, 1 / 1.3],
  ] as const) {
    const up = await ringsThrough(root, side, { frames: 90, resolution, size });
    const resolved = await ringsThrough(root, side, { frames: 90, resolution });
    const drawn = await ringsThrough(root, side, { frames: 0, resolution });
    expect(rms(up, truth)).toBeLessThan(rms(stretch(resolved, OUTPUT, OUTPUT), truth));
    expect(rms(up, truth)).toBeLessThan(rms(stretch(drawn, OUTPUT, OUTPUT), truth));
  }

  // Rays through `unjitter` see what jittered geometry shows
  const geometry = await ringsThrough(root, OUTPUT, { frames: 3 });
  const rays = await ringsThrough(root, OUTPUT, { frames: 3, traced: true });
  expect(rms(rays, geometry)).toBeLessThan(0.002);
});
