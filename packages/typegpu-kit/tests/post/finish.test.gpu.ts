import * as targets from '../../src/targets.ts';
import * as bindings from '../../src/bindings.ts';
import * as bloom from '../../src/post/bloom.ts';
import * as post from '../../src/post/post.ts';
import * as finish from '../../src/post/finish.ts';
import * as frames from '../../src/frames.ts';
import * as tone from '../../src/post/tone.ts';
import { hable } from '@typegpu/color';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { common, d, std, tgpu, type TgpuCommandEncoder, type TgpuRoot } from 'typegpu';
import { expect, it } from 'vitest';

const WIDTH = 64;
const HEIGHT = 32;

/** The final pass's settings and its bloom's, whose fields don't overlap. */
type Look = d.Infer<typeof finish.Settings> & d.Infer<typeof bloom.Settings>;

/** A tone curve and a grade that give different colours in either order. */
const halve = (color: d.v3f) => {
  'use gpu';
  return color * 0.5;
};

const lift = (color: d.v3f, _uv: d.v2f) => {
  'use gpu';
  return color + 0.25;
};

/** An 8-bit WIDTH × HEIGHT texture's pixels, four bytes each. */
async function readPixels(root: TgpuRoot, texture: GPUTexture) {
  const readback = root.device.createBuffer({
    size: WIDTH * 4 * HEIGHT,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const copy = root.device.createCommandEncoder();
  copy.copyTextureToBuffer({ texture }, { buffer: readback, bytesPerRow: WIDTH * 4 }, [
    WIDTH,
    HEIGHT,
  ]);
  root.device.queue.submit([copy.finish()]);
  await readback.mapAsync(GPUMapMode.READ);

  return new Uint8Array(readback.getMappedRange().slice(0));
}

/**
 * Runs one frame: clears the source to `colour`, opaque unless it gives an alpha, blooms it and
 * draws every finish into `output`, in the first finish's format, which has 8 bits a channel.
 */
async function frame(
  colour: [number, number, number] | [number, number, number, number],
  build: Omit<finish.Options, 'source' | 'glow'>[],
  look: Partial<Look> = {},
  bright?: bloom.Options['bright'],
) {
  const root = await gpuRoot();
  const size = { width: WIDTH, height: HEIGHT };
  const screen = targets.create(root, size, {
    hdr: { format: 'rgba16float', sampled: true },
    output: { format: build[0].format },
  });
  screen.fit();

  const source = screen.hdr;
  const glow = bloom.create(root, { source, settings: look, ...(bright && { bright }) });
  const posts = build.map((options) =>
    finish.create(root, { ...options, source, settings: look, glow }),
  );
  await Promise.all([glow, ...posts].map((part) => part.initAsync()));

  const encoder = root.createCommandEncoder();
  const clear = encoder.beginRenderPass({
    colorAttachments: { view: screen.hdr.view, clearValue: [...colour, 1].slice(0, 4) },
  });
  clear.end();

  glow.record(encoder);
  for (const final of posts) final.record(encoder, screen.output.view);
  encoder.submit();

  // The last finish's pixels.
  const pixels = await readPixels(root, root.unwrap(screen.output.output));
  const at = ((HEIGHT / 2) * WIDTH + WIDTH / 2) * 4;
  const middle = [...pixels.subarray(at, at + 3)];

  root.destroy();
  return { pixels, middle };
}

it('runs the bloom chain and every tone curve and filter on a real device', async () => {
  const tones = [tone.aces, tone.agx, tone.neutral, tone.reinhard, hable, null];
  const filters: finish.Filter[] = ['linear', 'sharp'];
  const builds = tones.flatMap((curve) =>
    filters.map((filter) => ({ format: 'rgba8unorm' as const, tone: curve, filter })),
  );

  await frame([4, 2, 1], builds);
});

it('passes mid grey through as its sRGB encoding when nothing else touches it', async () => {
  const { middle } = await frame([0.18, 0.18, 0.18], [{ format: 'rgba8unorm', tone: null }]);

  // Below the bloom's threshold, so only the vignette darkens it, and not at the middle.
  for (const channel of middle) expect(channel).toBeGreaterThanOrEqual(116);
  for (const channel of middle) expect(channel).toBeLessThanOrEqual(119);
});

it('stores the source as it is with encode: false and no tone curve', async () => {
  const { pixels } = await frame(
    [0.4, 0.4, 0.4],
    [{ format: 'rgba8unorm', tone: null, encode: false }],
    { vignette: 0, dither: 0 },
  );

  // Encoded, 0.4 would store as 170.
  expect(new Set(pixels.filter((_, i) => i % 4 !== 3))).toEqual(new Set([102]));
});

it('grades after the tone curve and before the vignette', async () => {
  const vignette = 0.5;
  const { pixels } = await frame(
    [0.4, 0.4, 0.4],
    [{ format: 'rgba8unorm', tone: halve, grade: lift, encode: false }],
    { vignette, dither: 0 },
  );

  // Halved, lifted, then darkened towards the corners. Lifted first, the middle would be 83;
  // lifted after the vignette, the corners would be 90 rather than 60.
  const errors = Array.from({ length: WIDTH * HEIGHT }, (_, i) => {
    const u = ((i % WIDTH) + 0.5) / WIDTH - 0.5;
    const v = (Math.floor(i / WIDTH) + 0.5) / HEIGHT - 0.5;
    const expected = (0.4 * 0.5 + 0.25) * Math.max(0, 1 - (u * u + v * v) * 2 * vignette);
    return Math.abs(pixels[i * 4] - expected * 255);
  });
  expect(Math.max(...errors)).toBeLessThanOrEqual(1);
});

/** A grade that reads elsewhere what it was given here, so a flat picture leaves only the lift. */
const elsewhere = (color: d.v3f, uv: d.v2f) => {
  'use gpu';
  return finish.picture(uv + d.vec2f(0.1, -0.2)) - color + finish.glow(uv) + 0.25;
};

/** A bright pass that keeps half the red alone. */
const redOnly = (color: d.v3f) => {
  'use gpu';
  return d.vec3f(color.x * 0.5, 0, 0);
};

it('reads the picture and the glow anywhere from a grade', async () => {
  const { pixels } = await frame(
    [0.4, 0.4, 0.4],
    [{ format: 'rgba8unorm', tone: null, grade: elsewhere, encode: false }],
    { vignette: 0, dither: 0 },
  );

  // Below the threshold, the glow is zero.
  expect(new Set(pixels.filter((_, i) => i % 4 !== 3))).toEqual(new Set([64]));
});

it('blooms what its bright pass keeps', async () => {
  const { middle } = await frame(
    [0.25, 0.25, 0.25],
    [{ format: 'rgba8unorm', tone: null, encode: false }],
    { vignette: 0, dither: 0, glowIntensity: 0.5 },
    redOnly,
  );

  const [r, g, b] = middle;
  expect(r).toBeGreaterThan(g! + 10);
  expect(Math.abs(g! - 64)).toBeLessThanOrEqual(1);
  expect(b).toBe(g);
});

it('blooms only the positive channels of a source that holds negative ones', async () => {
  const root = await gpuRoot();
  const screen = targets.create(
    root,
    { width: WIDTH, height: HEIGHT },
    { hdr: { format: 'rgba16float', sampled: true } },
  );
  screen.fit();
  const glow = bloom.create(root, { source: screen.hdr });
  await glow.initAsync();

  const encoder = root.createCommandEncoder();
  encoder
    .beginRenderPass({ colorAttachments: { view: screen.hdr.view, clearValue: [8, -2, -2, 1] } })
    .end();
  glow.record(encoder);
  encoder.submit();

  // Mip 0 of the glow, half the source's size: 32 × 16 texels of four halves
  const bytesPerRow = (WIDTH / 2) * 8;
  const readback = root.device.createBuffer({
    size: bytesPerRow * (HEIGHT / 2),
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const copy = root.device.createCommandEncoder();
  copy.copyTextureToBuffer(
    { texture: root.unwrap(glow.output) },
    { buffer: readback, bytesPerRow },
    [WIDTH / 2, HEIGHT / 2],
  );
  root.device.queue.submit([copy.finish()]);
  await readback.mapAsync(GPUMapMode.READ);
  const halves = new Float16Array(readback.getMappedRange().slice(0));

  for (let i = 0; i < halves.length; i += 4) {
    expect(halves[i]).toBeGreaterThan(1);
    expect([halves[i + 1], halves[i + 2]]).toEqual([0, 0]);
  }
  root.destroy();
});

it('dithers by a step of what the output stores, on -srgb outputs too', async () => {
  // Linear 0.002 encodes to 6.6 steps of 255, and a step of noise either way stays within 5 to 8.
  // Near black, a step of linear light is about 12 encoded steps.
  for (const format of ['rgba8unorm', 'rgba8unorm-srgb'] as const) {
    const { pixels } = await frame([0.002, 0.002, 0.002], [{ format, tone: null }], {
      vignette: 0,
    });
    const reds = pixels.filter((_, i) => i % 4 === 0);

    expect(Math.min(...reds)).toBeGreaterThanOrEqual(5);
    expect(Math.max(...reds)).toBeLessThanOrEqual(8);
    expect(new Set(reds).size).toBeGreaterThan(1);
  }
});

it('keeps a clear pixel clear with premultiplied alpha, dither on, on -srgb outputs too', async () => {
  for (const format of ['rgba8unorm', 'rgba8unorm-srgb'] as const) {
    const { pixels } = await frame([0, 0, 0, 0], [{ format, alpha: 'premultiplied' }]);

    expect(new Set(pixels)).toEqual(new Set([0]));
  }
});

it('carries the source alpha and writes premultiplied colour, fading the corners out', async () => {
  // Premultiplied 0.2 at alpha 0.5 is 0.4 itself, stored as 0.2 under alpha 0.5.
  const { pixels } = await frame(
    [0.2, 0.2, 0.2, 0.5],
    [{ format: 'rgba8unorm', tone: null, encode: false, alpha: 'premultiplied' }],
    { dither: 0, glowIntensity: 0, vignette: 0.5 },
  );
  const at = ((HEIGHT / 2) * WIDTH + WIDTH / 2) * 4;
  const [red, green, blue, alpha] = pixels.subarray(at, at + 4);
  for (const channel of [red, green, blue]) expect(Math.abs(channel! - 51)).toBeLessThanOrEqual(1);
  expect(Math.abs(alpha! - 127.5)).toBeLessThanOrEqual(1);

  // In a corner, colour and alpha fade together, so the colour itself stays 0.4.
  const corner = [...pixels.subarray(0, 4)];
  expect(corner[3]).toBeLessThan(110);
  expect(Math.abs(corner[0] / corner[3] - 0.4)).toBeLessThan(0.02);
});

it('reads only the region a lower resolution drew, in the bloom, every filter and FXAA', async () => {
  const root = await gpuRoot();
  const screen = targets.create(
    root,
    { width: WIDTH, height: HEIGHT },
    {
      hdr: { format: 'rgba16float', sampled: true },
      output: { format: 'rgba8unorm' },
    },
    { resolution: 0.5 },
  );
  screen.fit();

  const region = screen.hdr.region;
  const source = screen.hdr;
  const glow = bloom.create(root, { source, region });
  const filters: finish.Filter[] = ['linear', 'sharp'];
  const posts = filters.map((filter) =>
    finish.create(root, {
      format: 'rgba8unorm',
      source,
      region,
      tone: null,
      filter,
      settings: { vignette: 0 },
      glow,
    }),
  );
  const smooth = post.fxaa(root, { format: 'rgba8unorm', source, region });

  // Mid grey in the region, and outside it a bright magenta that any read past the edge shows.
  const grey = root.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: tgpu.fragmentFn({ out: d.vec4f })(() => {
      'use gpu';
      return d.vec4f(0.18, 0.18, 0.18, 1);
    }),
    targets: { format: 'rgba16float' },
  });

  const encoder = root.createCommandEncoder();
  const fill = encoder.beginRenderPass({
    colorAttachments: { view: screen.hdr.view, clearValue: [50, 0, 50, 1] },
  });
  fill.setViewport(0, 0, region.width, region.height, 0, 1);
  fill.setPipeline(grey);
  fill.draw(3);
  fill.end();

  glow.record(encoder);
  encoder.submit();

  for (const final of [...posts, smooth]) {
    const draw = root.createCommandEncoder();
    const pass = draw.beginRenderPass({ colorAttachments: { view: screen.output.view } });
    final.draw(pass);
    pass.end();
    draw.submit();

    const pixels = await readPixels(root, root.unwrap(screen.output.output));
    const reds = pixels.filter((_, i) => i % 4 === 0);
    const greens = pixels.filter((_, i) => i % 4 === 1);

    expect(Math.max(...reds)).toBeLessThanOrEqual(120);
    expect(Math.max(...reds.map((red, i) => red - greens[i]))).toBeLessThanOrEqual(1);
  }

  root.destroy();
});

/** Draws `pattern` at each pixel into an `rgba8unorm` source and smooths it into `format`. */
async function smoothed(
  pattern: (at: d.v2f) => d.v4f,
  format: 'rgba8unorm' | 'rgba8unorm-srgb' = 'rgba8unorm',
  settings?: Partial<d.Infer<typeof post.FxaaSettings>>,
) {
  const root = await gpuRoot();
  const screen = targets.create(
    root,
    { width: WIDTH, height: HEIGHT },
    { ldr: { format: 'rgba8unorm', sampled: true }, output: { format } },
  );
  screen.fit();
  const draw = root.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: tgpu.fragmentFn({ in: { position: d.builtin.position }, out: d.vec4f })(
      ({ position }) => {
        'use gpu';
        return pattern(position.xy);
      },
    ),
    targets: { format: 'rgba8unorm' },
  });
  const smooth = post.fxaa(root, {
    format,
    source: screen.ldr,
    ...(settings && { settings }),
  });

  const encoder = root.createCommandEncoder();
  const picture = encoder.beginRenderPass({ colorAttachments: { view: screen.ldr.view } });
  picture.setPipeline(draw);
  picture.draw(3);
  picture.end();
  smooth.record(encoder, screen.output.view);
  encoder.submit();

  const before = await readPixels(root, root.unwrap(screen.ldr.output));
  const after = await readPixels(root, root.unwrap(screen.output.output));
  root.destroy();
  return { before, after };
}

const red = (pixels: Uint8Array, x: number, y: number) => pixels[(y * WIDTH + x) * 4];

/** White below a line that falls a pixel every 16 across, so the search runs out along a step. */
const edgeHeight = (x: number) => 4 + x / 16;
const stairs = (at: d.v2f) => {
  'use gpu';
  return d.vec4f(d.vec3f(std.step(4 + at.x / 16, at.y)), 1);
};

it('smooths a stair-stepped edge as FXAA 3.11 does, and leaves the rest as it was', async () => {
  const { before, after } = await smoothed(stairs);

  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      expect([0, 255]).toContain(red(before, x, y));
      if (Math.abs(y + 0.5 - edgeHeight(x + 0.5)) > 2)
        expect(red(after, x, y)).toBe(red(before, x, y));
    }
  }

  // Row 5 from x = 16, as a transcription of the reference code gives it.
  const reference = [242, 202, 202, 173, 173, 155, 155, 139, 116, 100, 100, 82, 82, 53, 53, 13];
  for (const [i, value] of reference.entries()) {
    expect(Math.abs(red(after, 16 + i, 5) - value)).toBeLessThanOrEqual(1);
  }
});

/** Grey with light dots on odd rows and columns: the pixels between dots see no contrast. */
const dots = (at: d.v2f) => {
  'use gpu';
  const odd = std.floor(at) % 2;
  return d.vec4f(d.vec3f(0.25 + odd.x * odd.y * 0.5), 1);
};

it('leaves a pixel without contrast as it was with both thresholds at 0', async () => {
  const { before, after } = await smoothed(dots, 'rgba8unorm', { edge: 0, floor: 0 });

  for (let y = 0; y < HEIGHT; y += 2) {
    for (let x = 0; x < WIDTH; x += 2) expect(red(after, x, y)).toBe(red(before, x, y));
  }
});

it('stores the same picture into an -srgb output', async () => {
  const plain = await smoothed(stairs);
  const srgb = await smoothed(stairs, 'rgba8unorm-srgb');

  const worst = Math.max(...plain.after.map((value, i) => Math.abs(value - srgb.after[i])));
  expect(worst).toBeLessThanOrEqual(1);
});

it('shows depth through a grade reading a shared part, before and after the target is rebuilt', async () => {
  const root = await gpuRoot();
  const size = { width: WIDTH / 2, height: HEIGHT / 2 };
  const screen = targets.create(root, size, {
    hdr: { format: 'rgba16float', sampled: true },
    depth: { format: 'depth24plus', sampled: true },
    output: { format: 'rgba8unorm' },
  });
  screen.fit();
  const shown = bindings.layout({ depth: { texture: d.textureDepth2d() } });
  const part = shown.bind({ depth: screen.depth });
  const shared = bindings.share(root, [part]);

  const depthOf = (_color: d.v3f, uv: d.v2f) => {
    'use gpu';
    const texel = d.vec2i(uv * d.vec2f(std.textureDimensions(part.$.depth)));
    return d.vec3f(1 - std.textureLoad(part.$.depth, texel, 0));
  };
  const final = finish.create(root, {
    format: 'rgba8unorm',
    source: screen.hdr,
    tone: null,
    encode: false,
    settings: { vignette: 0, dither: 0 },
    shared,
    grade: depthOf,
  });
  await final.initAsync();

  const draw = (depth: number) => {
    screen.fit();
    const encoder = root.createCommandEncoder();
    const clear = encoder.beginRenderPass({
      colorAttachments: { view: screen.hdr.view },
      depthStencilAttachment: {
        view: screen.depth.view,
        depthClearValue: depth,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    clear.end();
    const pass = encoder.beginRenderPass({ colorAttachments: { view: screen.output.view } });

    final.draw(pass);
    pass.end();
    encoder.submit();
  };

  draw(0.5);
  size.width = WIDTH;
  size.height = HEIGHT;
  draw(0.25);

  const pixels = await readPixels(root, root.unwrap(screen.output.output));
  for (const at of [0, (WIDTH * HEIGHT - 1) * 4]) expect(pixels[at]).toBeCloseTo(191, -1);
  expect(await root.takeErrors()).toEqual([]);
});

const size = { width: 64, height: 32 };

/** A grey source the exposure meters, and a probe that reads `finish.current` back. */
async function setup(region?: { width: number; height: number }) {
  const root = await gpuRoot();
  const screen = targets.create(root, size, {
    hdr: { format: 'rgba16float', sampled: true },
    adapted: { format: 'rgba8unorm' },
    manual: { format: 'rgba8unorm' },
  });
  screen.fit();
  const source = screen.hdr;
  const eye = finish.exposure(root, { source, ...(region && { region }) });

  const seen = root.createMutable(d.f32);
  const probe = root.pipe(eye.inject()).createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      seen.$ = finish.current.$;
    }),
  });
  await eye.initAsync();

  /** Adapts for `dt` seconds after what `encoder` holds and returns the exposure. */
  const meter = async (encoder: TgpuCommandEncoder, dt: number) => {
    eye.record(encoder, { dt });
    const pass = encoder.beginComputePass({});
    pass.setPipeline(probe);
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.submit();
    return seen.read();
  };

  /** Clears the source to `grey`, adapts for `dt` seconds and returns the exposure. */
  const adapt = (grey: number, dt: number) => {
    const encoder = root.createCommandEncoder();
    encoder
      .beginRenderPass({
        colorAttachments: { view: screen.hdr.view, clearValue: [grey, grey, grey, 1] },
      })
      .end();
    return meter(encoder, dt);
  };

  return { root, screen, source, eye, meter, adapt };
}

/** One step of easing in stops, as the shader takes it. */
const eased = (from: number, target: number, dt: number, rate: number) =>
  2 ** (Math.log2(from) + (Math.log2(target) - Math.log2(from)) * (1 - Math.exp(-dt * rate)));

it('takes the target at once, eases at its rise and fall rates and stays within its range', async () => {
  const { root, eye, adapt } = await setup();
  const { key, lowest, highest, rise, fall } = finish.exposureDefaults;

  // Grey values exact in rgba16float, whose luminance is the grey itself
  const bright = key / 2;
  const dark = key / 0.0625;

  expect(await adapt(2, 0.5)).toBeCloseTo(bright, 4);

  const rising = eased(bright, dark, 0.5, rise);
  expect(await adapt(0.0625, 0.5)).toBeCloseTo(rising, 3);

  for (let i = 0; i < 30; i++) await adapt(0.0625, 0.5);
  expect(await adapt(0.0625, 0.5)).toBeCloseTo(dark, 2);

  expect(await adapt(2, 0.5)).toBeCloseTo(eased(dark, bright, 0.5, fall), 3);

  eye.reset();
  expect(await adapt(0.001, 0.5)).toBeCloseTo(highest, 2);
  eye.reset();
  expect(await adapt(64, 0.5)).toBeCloseTo(lowest, 4);

  root.destroy();
});

it('meters the region alone, however bright the texture beyond it', async () => {
  const region = { width: 32, height: 16 };
  const { root, screen, meter } = await setup(region);
  const fill = root.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: tgpu.fragmentFn({ out: d.vec4f })(() => {
      'use gpu';
      return d.vec4f(0.0625, 0.0625, 0.0625, 1);
    }),
    targets: { format: 'rgba16float' },
  });

  const encoder = root.createCommandEncoder();
  const pass = encoder.beginRenderPass({
    colorAttachments: { view: screen.hdr.view, clearValue: [64, 64, 64, 1] },
  });
  pass.setViewport(0, 0, region.width, region.height, 0, 1);
  pass.setPipeline(fill);
  pass.draw(3);
  pass.end();

  expect(await meter(encoder, 0)).toBeCloseTo(finish.exposureDefaults.key / 0.0625, 3);

  root.destroy();
});

it('exposes the final pass as much as a manual exposure of the same value', async () => {
  const { root, screen, source, eye, adapt } = await setup();
  const options = { format: 'rgba8unorm', source, settings: { vignette: 0, dither: 0 } } as const;
  const adapted = finish.create(root, { ...options, exposure: eye });
  const manual = finish.create(root, {
    ...options,
    settings: { ...options.settings, exposure: 0.18 / 0.0625 },
  });
  await Promise.all([adapted.initAsync(), manual.initAsync()]);

  await adapt(0.0625, 0);
  const encoder = root.createCommandEncoder();
  adapted.record(encoder, screen.adapted.view);
  manual.record(encoder, screen.manual.view);
  encoder.submit();

  const [ours, theirs] = await Promise.all(
    [screen.adapted.output, screen.manual.output].map((texture) =>
      readPixels(root, root.unwrap(texture)),
    ),
  );
  expect(ours).toEqual(theirs);

  root.destroy();
});

it('rejects settings that leave no range to adapt within', async () => {
  const root = await gpuRoot();
  const screen = targets.create(root, size, { hdr: { format: 'rgba16float', sampled: true } });
  screen.fit();
  const source = screen.hdr;
  expect(() => finish.exposure(root, { source, settings: { lowest: 0 } })).toThrow(RangeError);
  expect(() => finish.exposure(root, { source, settings: { highest: 1 / 32 } })).toThrow(
    RangeError,
  );
  root.destroy();
});

it('keeps a reset pending across a discarded manual frame', async () => {
  const { root, eye, adapt } = await setup();
  const key = finish.exposureDefaults.key;
  expect(await adapt(1, 0)).toBeCloseTo(key, 4);
  eye.reset();
  const host = frames.manual();
  const pending = host.begin(root.createCommandEncoder(), 1);
  eye.record(pending);
  host.settle(pending, 'discarded');
  expect(await adapt(0.25, 0)).toBeCloseTo(key * 4, 4);
  expect(await adapt(1, 0)).toBeCloseTo(key * 4, 4);
  root.destroy();
});

it('clamps a displaced tap to a one-pixel side and measures texels in active UV', async () => {
  const root = await gpuRoot();
  const format = 'rgba8unorm';
  const screen = targets.create(root, size, { src: { format, sampled: true }, out: { format } });
  screen.fit();
  root.device.queue.writeTexture(
    { texture: root.unwrap(screen.src.output) },
    new Uint8Array([0, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255]),
    { bytesPerRow: 8 },
    [2, 2],
  );
  const warp = post.create(root, {
    source: screen.src,
    region: { width: 1, height: 2 },
    format,
    fragment: (uv) => {
      'use gpu';
      return post.sample(uv + post.texel() * 1.5);
    },
  });
  const encoder = root.createCommandEncoder();
  warp.record(encoder, screen.out.view);
  encoder.submit();
  const bytes = await readPixels(root, root.unwrap(screen.out.output));
  expect([...bytes.subarray(0, 4)]).toEqual([0, 255, 0, 255]);
  expect([...bytes.subarray(-4)]).toEqual([0, 255, 0, 255]);
  root.destroy();
});

it('reuses beforeTone through picture with a shared part, glow and adapted exposure', async () => {
  const root = await gpuRoot();
  const format = 'rgba8unorm';
  const screen = targets.create(root, size, {
    src: { format: 'rgba16float', sampled: true },
    out: { format },
  });
  screen.fit();
  const gain = bindings
    .layout({ gain: { uniform: d.f32 } })
    .bind({ gain: root.createUniform(d.f32, 2) });
  const eye = finish.exposure(root, { source: screen.src, settings: { key: 0.25 } });
  const final = finish.create(root, {
    source: screen.src,
    format,
    shared: [gain],
    glow: screen.src,
    exposure: eye,
    encode: false,
    tone: halve,
    settings: { vignette: 0, dither: 0, glowIntensity: 1, exposure: 0.5 },
    beforeTone: (color, _uv) => {
      'use gpu';
      return d.vec4f(color.xyz * gain.$.gain, color.w);
    },
    grade: (color, uv) => {
      'use gpu';
      return d.vec3f(color.x, finish.picture(uv).y, 0);
    },
  });
  const encoder = root.createCommandEncoder();
  encoder
    .beginRenderPass({
      colorAttachments: { view: screen.src.view, clearValue: [0.125, 0.125, 0.125, 1] },
    })
    .end();
  eye.record(encoder);
  final.record(encoder, screen.out.view);
  encoder.submit();
  const bytes = await readPixels(root, root.unwrap(screen.out.output));
  expect([...bytes.subarray(0, 4)]).toEqual([48, 48, 0, 255]);
  root.destroy();
});
