import { describe, expect, it } from 'vitest';
import { d, type TgpuRoot } from 'typegpu';
import * as cameras from '../src/cameras.ts';
import * as frames from '../src/frames.ts';
import type * as images from '../src/images.ts';
import * as passes from '../src/passes.ts';
import * as pipelines from '../src/pipelines.ts';
import * as splats from '../src/render/splats.ts';
import { floatToHalf } from '../src/render/half.ts';
import * as table from '../src/table.ts';
import * as targets from '../src/targets.ts';
import { recordingRoot } from '../src/testing.ts';

const utf8 = (text: string) => new TextEncoder().encode(text);
const tick = (ms = 0) => new Promise((resolve) => setTimeout(resolve, ms));

function buildPly(
  count: number,
  coeffs = 0,
  place = (i: number): [number, number, number] => [i + 1, 2, 3],
): Uint8Array {
  const rest = Array.from({ length: coeffs * 3 }, (_, i) => `f_rest_${i}`);
  const names = ['x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2', ...rest, 'opacity'];
  names.push('scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3');
  const head = utf8(
    ['ply', 'format binary_little_endian 1.0', `element vertex ${count}`]
      .concat(
        names.map((name) => `property float ${name}`),
        'end_header\n',
      )
      .join('\n'),
  );
  const vertex = (i: number) => {
    const at = place(i);
    return [...at, 0, 0, 0, ...rest.map((_, k) => k * 0.01 + at[0] * 0.1), 0, 0];
  };
  const floats = Array.from({ length: count }, (_, i) =>
    vertex(i).concat(Math.log(0.5), Math.log(0.25), 1, 0, 0, 0),
  );
  const body = new Uint8Array(new Float32Array(floats.flat()).buffer);
  const out = new Uint8Array(head.length + body.length);
  out.set(head);
  out.set(body, head.length);
  return out;
}

function buildSpz(version: 2 | 3, count: number, degree: 0 | 1): Uint8Array {
  const rotation = version === 3 ? 4 : 3;
  const raw = new Uint8Array(16 + count * (16 + rotation + degree * 9));
  const view = new DataView(raw.buffer);
  view.setUint32(0, 0x5053474e, true);
  view.setUint32(4, version, true);
  view.setUint32(8, count, true);
  raw.set([degree, 12, 1], 12);
  let at = 16;
  for (let i = 0; i < count; i++) {
    for (const value of [i - 0.5, 1.25, -2.5]) {
      const fixed = Math.round(value * 4096);
      raw.set([fixed & 255, (fixed >>> 8) & 255, (fixed >>> 16) & 255], at);
      at += 3;
    }
  }
  raw.fill(204, at, (at += count));
  raw.fill(128, at, (at += count * 3));
  raw.fill(160, at, (at += count * 3));
  for (let i = 0; i < count; i++, at += rotation) {
    if (version === 3) view.setUint32(at, 3 << 30, true);
    else raw.fill(128, at, at + 3);
  }
  raw.fill(160, at);
  return raw;
}

const flat = (width: number, ...rgba: number[]) => ({
  width,
  height: 1,
  pixels: new Uint8Array(width * 4).map((_, at) => rgba[at % 4]!),
});

const codebook = Array.from({ length: 256 }, (_, i) => (i - 128) / 128);

/** A SOG unit of `count` splats with one band of SH. */
function sog(count: number, version: 2 | 3 = 3) {
  const meta: splats.SogMeta = {
    version,
    count,
    model: 'antialiased',
    means: { mins: [-1, -1, -1], maxs: [1, 1, 1] },
    scales: { codebook: codebook.map((_, i) => -4 + i * 0.02) },
    sh0: { codebook },
    shN: { count: 2, bands: 1, codebook },
  };
  const pictures = {
    meansL: flat(count, 128, 128, 128, 255),
    meansU: flat(count, 128, 128, 128, 255),
    quats: flat(count, 128, 128, 128, version === 2 ? 252 : 255),
    scales: flat(count, 100, 100, 100, 255),
    sh0: flat(count, 128, 128, 128, version === 3 ? 255 : 230),
    shN: { labels: flat(count, 0, 0, 0, 255), centroids: flat(192, 128, 128, 128, 255) },
  };
  return { meta, pictures };
}

/** Serves SOG units by directory as files whose bytes are their path, which `decode` looks up. */
function serve(units: Record<string, ReturnType<typeof sog>>) {
  const planes = new Map<string, images.DecodedImage>();
  for (const [dir, { pictures: p }] of Object.entries(units)) {
    const files = { means_l: p.meansL, means_u: p.meansU, quats: p.quats, scales: p.scales };
    Object.entries({ ...files, sh0: p.sh0, shN_labels: p.shN.labels }).forEach(([name, picture]) =>
      planes.set(`${dir}${name}.webp`, picture),
    );
    planes.set(`${dir}shN_centroids.webp`, p.shN.centroids);
  }
  const fetched: string[] = [];
  const load: splats.Load = async (path) => {
    fetched.push(path);
    const dir = path.slice(0, path.lastIndexOf('/') + 1);
    return utf8(path.endsWith('meta.json') ? JSON.stringify(units[dir]!.meta) : path);
  };
  const decode = async ({ bytes }: { bytes: Uint8Array }) =>
    planes.get(new TextDecoder().decode(bytes))!;
  return { load, decode, fetched };
}

const box = (minX: number, maxX: number) => ({ min: [minX, -1, -1], max: [maxX, 1, 1] });

/** Two leaves over three files: fine 96 + 96 at level 0, coarse 32 + 32 at level 1. */
function lodFixture() {
  const meta: splats.LodMeta = {
    version: 1,
    lodLevels: 2,
    counts: [192, 64],
    model: 'antialiased',
    filenames: ['0_0/meta.json', '1_0/meta.json', '0_1/meta.json'],
    tree: {
      bound: box(-2, 2),
      children: [0, 1].map((leaf) => ({
        bound: box(leaf * 2 - 2, leaf * 2),
        lods: {
          '0': { file: leaf * 2, offset: 0, count: 96 },
          '1': { file: 1, offset: leaf * 32, count: 32 },
        },
      })),
    },
  };
  return { meta, ...serve({ '0_0/': sog(96), '1_0/': sog(64), '0_1/': sog(96) }) };
}

function stage(root: TgpuRoot, size = 64, distance = 4, yaw = 0) {
  const surface = { width: size, height: size };
  const screen = targets.create(root, surface, {
    hdr: { format: 'rgba16float', sampled: true },
    depth: { format: 'depth24plus' },
  });
  const view = cameras.orbit(root, { size: surface, target: [0, 0, 0], distance, yaw });
  view.jump();
  const pass = passes.create(root, { camera: view, color: screen.hdr, depth: screen.depth });
  return { screen, view, pass };
}

async function settle(loop: frames.Frames, count = 30) {
  for (let i = 0; i < count; i++) {
    loop.run(0);
    await tick();
  }
}

/** Leaf `i`'s ranges, `own` splats long, in a fine file of its own, a middle one shared by turns and a coarse one. */
const rangesOf = (i: number, own: readonly number[], at: readonly number[]) => ({
  '0': { file: 3 + i, offset: at[0]!, count: own[0]! },
  '1': { file: 1 + (i % 2), offset: at[1]!, count: own[1]! },
  '2': { file: 0, offset: at[2]!, count: 32 },
});

const offline = async () => {
  throw new Error('offline');
};

describe('splats readers', () => {
  it('sniffs and decodes PLY, SPZ v2/v3 and .splat into Y-up bounds, rejecting bad SH degrees', async () => {
    const ply = await splats.read(buildPly(6, 3));
    expect([ply.count, ply.degree, ply.bounds.min, ply.bounds.max]).toEqual([
      6,
      1,
      [1, -2, -3],
      [6, -2, -3],
    ]);
    const sub = await splats.read(buildPly(10, 15), { maxCount: 4, degree: 2 });
    expect([sub.count, sub.degree]).toEqual([4, 2]);
    const spz2 = await splats.read(buildSpz(2, 4, 1));
    expect([spz2.count, spz2.degree]).toEqual([4, 1]);
    const spz3 = await splats.read(buildSpz(3, 5, 1), { degree: 0 });
    expect([spz3.count, spz3.degree]).toEqual([5, 0]);

    const raw = new Uint8Array(64);
    new Float32Array(raw.buffer, 0, 6).set([1, 2, 3, 0.1, 0.1, 0.1]);
    raw.fill(255, 24, 28).fill(255, 56, 60);
    const splat = await splats.read(raw);
    expect([splat.count, splat.degree, splat.bounds.min]).toEqual([2, 0, [0, -2, -3]]);

    const { meta, pictures } = sog(4, 2);
    expect(splats.readSog(meta, pictures).count).toBe(4);

    const badSpz = new Uint8Array(16);
    new DataView(badSpz.buffer).setUint32(0, 0x5053474e, true);
    badSpz.set([2, 0, 0, 0, 1, 0, 0, 0, 4, 12], 4);
    await expect(splats.read(badSpz)).rejects.toThrow(RangeError);
  });

  it('orders the splats of a file by where they are, with their harmonics', async () => {
    const count = 4096;
    const spots = Array.from({ length: count }, (_, i): [number, number, number] => [
      Math.sin(i * 12.9) * 4,
      Math.sin(i * 78.2) * 4,
      // One in a hundred lies far out, where the curve's cells are coarse
      Math.sin(i * 37.7) * (i % 100 === 0 ? 900 : 4),
    ]);
    const [one, other] = await Promise.all(
      // 2 731 shares no factor with the count, so it visits every spot once
      [1, 2731].map((step) => splats.read(buildPly(count, 3, (i) => spots[(i * step) % count]!))),
    );
    expect(other!.source).toEqual(one!.source);

    const { source } = one!;
    if (source.kind !== 'packed') throw new Error('expected packed splats');
    const at = new Float32Array(source.splats.buffer);
    const step = (i: number) => Math.hypot(...[0, 1, 2].map((k) => at[i + 10 + k]! - at[i + k]!));
    const steps = Array.from({ length: count - 1 }, (_, i) => step(i * 10)).toSorted(
      (a, b) => a - b,
    );
    // Random neighbours in the 8-unit box lie about 5 apart
    expect(steps[count / 2]).toBeLessThan(1);
  });

  it('reads around text in PLY comments, values that are not finite and SPZ axes', async () => {
    const ply = buildPly(20);
    const comment = utf8('comment café end_header\n');
    const noted = new Uint8Array(ply.length + comment.length);
    noted.set(ply.subarray(0, 4));
    noted.set(comment, 4);
    noted.set(ply.subarray(4), 4 + comment.length);
    // The first splat's y, after the header
    const y = noted.length - 20 * 14 * 4 + 4;
    new DataView(noted.buffer).setFloat32(y, NaN, true);
    expect((await splats.read(noted)).bounds).toEqual({ min: [2, -2, -3], max: [20, -2, -3] });

    const raw = buildSpz(3, 1, 0);
    const spz = new Uint8Array(raw.length + 12);
    spz.set(raw);
    spz[14] = 2;
    const record = new DataView(spz.buffer, raw.length);
    const read = async (axes: number) => {
      [0xadbe0003, 4, axes].forEach((word, k) => record.setUint32(k * 4, word, true));
      return (await splats.read(spz)).bounds.min;
    };
    expect(await read(4)).toEqual([-0.5, 1.25, -2.5]);
    expect(await read(6)).toEqual([-0.5, -1.25, 2.5]);
    await expect(read(8)).rejects.toThrow(/coordinate system 8/);
  });

  it('validates SOG versions and texel capacity, clamps SH bands and packs halves', () => {
    const { meta, pictures } = sog(4);
    expect(splats.readSog(meta, pictures).degree).toBe(1);
    expect(splats.readSog({ ...meta, shN: { ...meta.shN!, bands: 4 } }, pictures).degree).toBe(3);
    expect(() => splats.readSog({ ...meta, version: 1 }, pictures)).toThrow(/version 2 or 3/i);
    expect(() => splats.readSog({ ...meta, count: 16 }, pictures)).toThrow(/fewer texels/i);
    expect([0, 1, -1, NaN, 1e9].map(floatToHalf)).toEqual([0, 0x3c00, 0xbc00, 0, 0x7bff]);
  });
});

const Dot = table.define('Dot', { host: { pos: d.vec3f } });
const splat = (row: table.RowOf<typeof Dot>) => {
  'use gpu';
  return splats.Splat({
    position: row.pos,
    opacity: 1,
    scale: d.vec3f(0.1),
    rotation: d.vec4f(0, 0, 0, 1),
    color: d.vec3f(1),
  });
};

describe('splats on recordingRoot', () => {
  it('groups static and table-driven clouds with zero steady-frame allocations', async () => {
    const { root, log } = recordingRoot();
    const { screen, pass } = stage(root);
    const rows = table.create(root, Dot, { capacity: 8 });
    rows.add({ pos: d.vec3f(0, 0, 0) });
    rows.flush();

    const a = splats.create(root, await splats.read(buildPly(8, 3)), { label: 'test' });
    const b = splats.from(root, rows, { splat });
    const both = splats.group(root, [a, b]);
    expect(both.capacity).toBe(16);
    pass.add(both.drawing);
    await pipelines.compile([both, pass]);

    const loop = frames.create(root, (frame) => {
      const compute = frame.encoder.beginComputePass();
      both.sort(compute);
      compute.end();
      pass.record(frame);
    });
    loop.run(0);
    const counts = log.counts();
    loop.run(1 / 60);
    loop.run(2 / 60);
    expect(log.counts()).toEqual(counts);

    for (const each of [loop, both, a, b, rows, pass, screen]) each.destroy();
    expect(log.alive({ uniforms: false })).toHaveLength(0);
  });

  it('rests a static cloud, but none over rows, which can change unseen', async () => {
    const { root, log } = recordingRoot();
    const { pass } = stage(root);
    const compares = async (cloud: splats.Splats) => {
      const from = log.shaders.length;
      pass.add(cloud.drawing);
      await pass.initAsync();
      return log.shaders.slice(from).some((code) => code.includes('fn moves'));
    };
    expect(await compares(splats.create(root, await splats.read(buildPly(8, 3))))).toBe(true);
    const { host } = table.create(root, Dot, { capacity: 8 }).buffers;
    const borrowed = splats.from(root, table.view(Dot, { host: host! }), { splat });
    expect(await compares(borrowed)).toBe(false);
  });

  it('decodes a static SOG in one setup submit and keeps no staging textures', () => {
    const { root, log } = recordingRoot();
    const { meta, pictures } = sog(8);
    let open = 1;
    const meansL = Object.assign({ close: () => open-- }, pictures.meansL);
    splats.close(splats.readSog(meta, { ...pictures, meansL }));
    expect(open).toBe(0);
    // Through a structured clone, as from a worker
    const cloud = splats.create(root, structuredClone(splats.readSog(meta, pictures)));
    expect(log.submissions).toBe(1);
    expect(log.alive({ uniforms: false }).filter((each) => each.startsWith('texture'))).toEqual([]);
    cloud.destroy();
    expect(log.alive({ uniforms: false })).toHaveLength(0);
  });
});

describe('splats.stream on recordingRoot', () => {
  it('streams into frame.encoder, rolls back discarded frames, settles and coarsens on budget', async () => {
    const { root, log } = recordingRoot();
    const { screen, view, pass } = stage(root, 128);
    const fixture = lodFixture();
    const lod = splats.readLod(fixture.meta, fixture.load, { degree: 1, decode: fixture.decode });
    expect([lod.levels, lod.count]).toEqual([2, 192]);
    const streamed = splats.stream(root, lod, { camera: view, capacity: 512, label: 'town' });
    pass.add(streamed.drawing);
    await pipelines.compile([streamed, pass]);
    expect(log.submissions).toBe(0);

    const manual = frames.manual();
    const step = (t: number, outcome: frames.Outcome = 'submitted') => {
      const encoder = root.createCommandEncoder();
      const frame = manual.begin(encoder, t);
      const changed = streamed.update(frame);
      const compute = frame.encoder.beginComputePass();
      streamed.sort(compute);
      compute.end();
      pass.record(frame);
      if (outcome === 'submitted') encoder.submit();
      manual.settle(frame, outcome);
      return changed;
    };

    step(0);
    await tick(20);
    expect(fixture.fetched.length).toBeGreaterThan(0);
    const before = streamed.resident;
    step(1 / 60, 'discarded');
    expect(streamed.resident).toBe(before);
    for (let i = 2; i < 30; i++) {
      step(i / 60);
      await tick();
    }
    expect([streamed.loading, streamed.resident, streamed.drawn]).toEqual([0, 256, 192]);
    expect(streamed.levels).toEqual([192, 0]);

    const steady = log.counts();
    step(1.0);
    step(1.02);
    expect(log.counts()).toEqual(steady);

    streamed.setBudget(96);
    expect(step(1.05)).toBe(true);
    for (let f = 1; f <= 30; f++) step(1.05 + f * 0.02);
    expect([streamed.drawn, streamed.levels]).toEqual([64, [0, 64]]);

    for (const each of [streamed, pass, screen]) each.destroy();
    expect(log.alive({ uniforms: false })).toHaveLength(0);
  });

  it('refines the leaves nearest the eye first', async () => {
    const { root } = recordingRoot();
    const view = cameras.orbit(root, {
      size: { width: 64, height: 64 },
      target: [0, 0, 0],
      distance: 6,
      yaw: -Math.PI / 2,
    });
    view.jump();
    const fixture = lodFixture();
    const lod = splats.readLod(fixture.meta, fixture.load, { degree: 0, decode: fixture.decode });
    const streamed = splats.stream(root, lod, { camera: view, capacity: 130 });
    const loop = frames.create(root, (frame) => void streamed.update(frame));

    await settle(loop);
    expect(streamed.levels).toEqual([96, 32]);
    expect(fixture.fetched).toContain('0_0/meta.json');
    expect(fixture.fetched).not.toContain('0_1/meta.json');
    view.goal.yaw = Math.PI / 2;
    view.jump();
    await settle(loop);
    expect([streamed.levels, streamed.loading]).toEqual([[96, 32], 0]);
    expect(fixture.fetched).toContain('0_1/meta.json');

    loop.destroy();
    streamed.destroy();
  });

  it('defers pool destruction until an unsettled decode frame finishes', async () => {
    const { root, log } = recordingRoot();
    const size = { width: 64, height: 64 };
    const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 4 });
    view.jump();
    const fixture = lodFixture();
    const lod = splats.readLod(fixture.meta, fixture.load, { degree: 0, decode: fixture.decode });
    const streamed = splats.stream(root, lod, { camera: view, capacity: 256 });

    const manual = frames.manual();
    const first = root.createCommandEncoder();
    const f1 = manual.begin(first, 0);
    streamed.update(f1);
    first.submit();
    manual.settle(f1, 'submitted');
    await tick(20);

    const f2 = manual.begin(root.createCommandEncoder(), 1 / 60);
    streamed.update(f2);
    streamed.destroy();
    expect(log.alive({ uniforms: false }).length).toBeGreaterThan(0);
    manual.settle(f2, 'discarded');
    expect(log.alive({ uniforms: false })).toHaveLength(0);
  });

  it('reports a file that keeps failing once, and loads it when the network is back', async () => {
    const { root } = recordingRoot();
    const { view } = stage(root);
    const fixture = lodFixture();
    let [tries, online] = [0, false];
    const load: splats.Load = (path) => {
      tries++;
      return online ? fixture.load(path) : offline();
    };
    const lod = splats.readLod(fixture.meta, load, { degree: 0, decode: fixture.decode });
    const errors: string[] = [];
    const streamed = splats.stream(root, lod, {
      camera: view,
      capacity: 256,
      onError: (_error, file) => errors.push(file),
    });
    const loop = frames.create(root, (frame) => void streamed.update(frame));
    const run = async (from: number, to: number) => {
      for (let second = from; second < to; second += 0.25) {
        loop.run(second);
        await tick();
      }
    };
    await run(0, 60);
    expect(errors.toSorted()).toEqual([...fixture.meta.filenames].toSorted());
    expect(tries).toBeLessThan(10 * errors.length);
    online = true;
    await run(60, 95);
    expect([streamed.drawn > 0, streamed.loading]).toEqual([true, 0]);
    loop.destroy();
    streamed.destroy();
  });

  it('gives up files it draws in the meantime when wanted ones need their pages', async () => {
    const { root } = recordingRoot();
    const { view } = stage(root, 64, 12);
    // Eight leaves take turns on two middle files, so each file still draws after half its leaves
    // refine. Leaves behind the camera own the rest of every file
    const P = 4096;
    const fine = Array.from({ length: 8 }, (_, i) => (i === 7 ? P : 2 * P));
    const names = ['coarse/', 'mid0/', 'mid1/', ...fine.map((_, i) => `${i}/`)];
    const meta: splats.LodMeta = {
      lodLevels: 3,
      filenames: names.map((dir) => `${dir}meta.json`),
      tree: {
        bound: { min: [-4, -1, -101], max: [4, 1, 1] },
        children: fine.flatMap((size, i) => [
          {
            bound: { min: [i - 4, -0.5, -0.5], max: [i - 3, 0.5, 0.5] },
            lods: rangesOf(i, [3600, 1000], [0, (i >> 1) * 1000, i * 32]),
          },
          {
            bound: { min: [-1, -1, -101], max: [1, 1, -100] },
            lods: rangesOf(i, [size - 3600, 3000], [3600, 4000 + (i >> 1) * 3000, 256 + i * 32]),
          },
        ]),
      },
    };
    const sizes = [512, 4 * P, 4 * P, ...fine];
    const files = serve(Object.fromEntries(names.map((dir, i) => [dir, sog(sizes[i]!)])));
    const world = splats.stream(root, splats.readLod(meta, files.load, files), {
      camera: view,
      capacity: 8 * P,
    });
    const loop = frames.create(root, (frame) => void world.update(frame));
    world.setBudget(9000);
    await settle(loop, 60);
    expect(world.levels).toEqual([0, 8000, 256]);
    world.setBudget(8 * P);
    for (let i = 60; i < 180; i++) {
      loop.run(i / 60);
      await tick();
    }
    expect([world.levels, world.loading]).toEqual([[28_800, 0, 256], 0]);
    loop.destroy();
    world.destroy();
  });

  it('spends its budget on files that fit the pool, counting only leaves in view', async () => {
    const { root } = recordingRoot();
    const { view } = stage(root, 64, 12);
    // Eight leaves in view, each with a fine file of four pages, share a middle file of two. Every
    // fine file would fit the budget, but only three fit the pool. Eight more are behind the camera
    const P = 4096;
    const names = ['coarse/', 'mid/', ...Array.from({ length: 8 }, (_, i) => `${i}/`)];
    const meta: splats.LodMeta = {
      lodLevels: 3,
      filenames: names.map((dir) => `${dir}meta.json`),
      tree: {
        bound: { min: [-4, -1, -101], max: [4, 1, 1] },
        children: Array.from({ length: 8 }, (_, i) => [
          {
            bound: { min: [i - 4, -0.5, -0.5], max: [i - 3, 0.5, 0.5] },
            lods: {
              '0': { file: 2 + i, offset: 4 * P - 3000, count: 3000 },
              '1': { file: 1, offset: i * 1000, count: 1000 },
              '2': { file: 0, offset: i * 32, count: 32 },
            },
          },
          {
            bound: { min: [-1, -1, -101], max: [1, 1, -100] },
            lods: { '2': { file: 0, offset: 256 + i * 480, count: 480 } },
          },
        ]).flat(),
      },
    };
    const sizes = [P, 2 * P, ...Array.from({ length: 8 }, () => 4 * P)];
    const files = serve(Object.fromEntries(names.map((dir, i) => [dir, sog(sizes[i]!)])));
    const world = splats.stream(root, splats.readLod(meta, files.load, files), {
      camera: view,
      capacity: 8 * P,
    });
    const loop = frames.create(root, (frame) => void world.update(frame));
    await settle(loop, 60);
    expect([world.levels, world.loading]).toEqual([[9000, 5000, 3840], 0]);
    // Less than the coarsest level holds, but room for two of the leaves in view
    world.setBudget(2300);
    await settle(loop, 60);
    expect(world.levels).toEqual([0, 2000, 6 * 32 + 3840]);
    loop.destroy();
    world.destroy();
  });

  it('refines from files larger than its capacity', async () => {
    const { root } = recordingRoot();
    const { view } = stage(root);
    // One small leaf of each of 12 files of five pages, at a capacity under two
    const [fileSize, leafSize] = [20_000, 1000];
    const filenames = ['coarse/', ...Array.from({ length: 12 }, (_, i) => `${i}/`)];
    const meta: splats.LodMeta = {
      lodLevels: 2,
      filenames: filenames.map((dir) => `${dir}meta.json`),
      tree: {
        bound: box(-1, 1),
        children: filenames.slice(1).map((_, i) => ({
          bound: box(-1, 1),
          lods: {
            '0': { file: i + 1, offset: fileSize - leafSize, count: leafSize },
            '1': { file: 0, offset: i * 100, count: 100 },
          },
        })),
      },
    };
    const files = serve(
      Object.fromEntries(filenames.map((dir, i) => [dir, sog(i ? fileSize : 1200)])),
    );
    const world = splats.stream(root, splats.readLod(meta, files.load, files), {
      camera: view,
      capacity: 5000,
    });
    const loop = frames.create(root, (frame) => void world.update(frame));
    await settle(loop, 30);
    expect(world.levels[0]).toBeGreaterThan(0);
    loop.destroy();
    world.destroy();
  });

  it('sizes the baseline pool from each file rounded to pages, so many files never deadlock', async () => {
    const { root } = recordingRoot();
    const { view } = stage(root, 64, 10);
    // Two pages a file: 20 pages, past the 16 a pooled count would round to
    const perFile = 4097;
    const filenames = Array.from({ length: 10 }, (_, i) => `f_${i}/meta.json`);
    const meta: splats.LodMeta = {
      lodLevels: 1,
      counts: [10 * perFile],
      filenames,
      tree: {
        bound: box(-5, 5),
        children: filenames.map((_, i) => ({
          bound: box(i - 5, i - 4),
          lods: { '0': { file: i, offset: 0, count: perFile } },
        })),
      },
    };
    const unit = utf8(JSON.stringify({ ...sog(1).meta, count: perFile, shN: undefined }));
    const lod = splats.readLod(
      meta,
      async (path) => (path.endsWith('meta.json') ? unit : new Uint8Array(1)),
      {
        degree: 0,
        decode: async () => ({ width: 64, height: 65, pixels: new Uint8Array(64 * 65 * 4) }),
      },
    );
    const streamed = splats.stream(root, lod, { camera: view, capacity: 10_000 });
    let most = 0;
    const loop = frames.create(root, (frame) => {
      streamed.update(frame);
      most = Math.max(most, streamed.loading);
    });
    await settle(loop, 40);
    expect([streamed.resident, streamed.loading]).toEqual([10 * perFile, 0]);
    // Decoded pictures wait for a frame each, so no more are fetched than a few
    expect(most).toBe(4);
    loop.destroy();
    streamed.destroy();
  });
});
