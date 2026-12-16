import { deflateRawSync } from 'node:zlib';
import { describe, expect, it } from 'vitest';
import { d } from 'typegpu';
import * as cameras from '../src/cameras.ts';
import * as frames from '../src/frames.ts';
import * as passes from '../src/passes.ts';
import * as pipelines from '../src/pipelines.ts';
import * as splats from '../src/render/splats.ts';
import { floatToHalf } from '../src/render/splats/readers.ts';
import * as table from '../src/table.ts';
import * as targets from '../src/targets.ts';
import { recordingRoot } from '../src/testing.ts';

function buildPly(count: number, coeffs = 0): Uint8Array {
  const restNames = Array.from({ length: coeffs * 3 }, (_, i) => `property float f_rest_${i}`);
  const header = [
    'ply',
    'format binary_little_endian 1.0',
    `element vertex ${count}`,
    'property float x',
    'property float y',
    'property float z',
    'property float f_dc_0',
    'property float f_dc_1',
    'property float f_dc_2',
    ...restNames,
    'property float opacity',
    'property float scale_0',
    'property float scale_1',
    'property float scale_2',
    'property float rot_0',
    'property float rot_1',
    'property float rot_2',
    'property float rot_3',
    'end_header\n',
  ].join('\n');
  const headBytes = new TextEncoder().encode(header);
  const floatsPerVertex = 14 + coeffs * 3;
  const out = new Uint8Array(headBytes.length + count * floatsPerVertex * 4);
  out.set(headBytes, 0);
  const view = new DataView(out.buffer, headBytes.length);
  for (let i = 0; i < count; i++) {
    let o = i * floatsPerVertex * 4;
    const w = (v: number) => {
      view.setFloat32(o, v, true);
      o += 4;
    };
    w(i + 1);
    w(2);
    w(3);
    w(0);
    w(0);
    w(0);
    for (let k = 0; k < coeffs * 3; k++) w(k * 0.01);
    w(0); // sigmoid(0) = 0.5
    w(0); // exp(0) = 1
    w(Math.log(0.5));
    w(Math.log(0.25));
    w(1);
    w(0);
    w(0);
    w(0);
  }
  return out;
}

function buildSpz(version: 2 | 3, numPoints: number, shDegree: 0 | 1 = 0): Uint8Array {
  const shCoeffs = shDegree === 1 ? 3 : 0;
  const posBytes = numPoints * 9;
  const rotBytes = version === 3 ? numPoints * 4 : numPoints * 3;
  const total =
    16 + posBytes + numPoints + numPoints * 3 + numPoints * 3 + rotBytes + numPoints * shCoeffs * 3;
  const raw = new Uint8Array(total);
  const view = new DataView(raw.buffer);
  view.setUint32(0, 0x5053474e, true);
  view.setUint32(4, version, true);
  view.setUint32(8, numPoints, true);
  raw[12] = shDegree;
  raw[13] = 12;
  raw[14] = 1; // antialiased
  raw[15] = 0;

  let off = 16;
  const write24 = (val: number) => {
    const fixed = Math.round(val * 4096);
    raw[off++] = fixed & 0xff;
    raw[off++] = (fixed >>> 8) & 0xff;
    raw[off++] = (fixed >>> 16) & 0xff;
  };
  for (let i = 0; i < numPoints; i++) {
    write24(i - 0.5);
    write24(1.25);
    write24(-2.5);
  }
  for (let i = 0; i < numPoints; i++) raw[off++] = 204;
  for (let i = 0; i < numPoints; i++) {
    raw[off++] = 128;
    raw[off++] = 128;
    raw[off++] = 128;
  }
  for (let i = 0; i < numPoints; i++) {
    raw[off++] = 160;
    raw[off++] = 160;
    raw[off++] = 160;
  }
  for (let i = 0; i < numPoints; i++) {
    if (version === 3) {
      view.setUint32(off, 3 << 30, true);
      off += 4;
    } else {
      raw[off++] = 128;
      raw[off++] = 128;
      raw[off++] = 128;
    }
  }
  for (let i = 0; i < numPoints * shCoeffs * 3; i++) raw[off++] = 160;
  return raw;
}

function makePicture(w: number, h: number, fill: [number, number, number, number]) {
  const pixels = new Uint8Array(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    pixels[i * 4] = fill[0];
    pixels[i * 4 + 1] = fill[1];
    pixels[i * 4 + 2] = fill[2];
    pixels[i * 4 + 3] = fill[3];
  }
  return { width: w, height: h, pixels };
}

function makeSogFixture(
  count = 4,
  version: 2 | 3 = 3,
  withSh = false,
): { meta: splats.SogMeta; pictures: splats.SogPictures } {
  const codebook = Array.from({ length: 256 }, (_, i) => (i - 128) / 128);
  const meta: splats.SogMeta = {
    version,
    count,
    model: 'antialiased',
    means: { mins: [-1, -1, -1], maxs: [1, 1, 1] },
    scales: { codebook: Array.from({ length: 256 }, (_, i) => -4 + i * 0.02) },
    sh0: { codebook },
    ...(withSh ? { shN: { count: 2, bands: 1, codebook } } : {}),
  };
  const pictures: splats.SogPictures = {
    meansL: makePicture(count, 1, [128, 128, 128, 255]),
    meansU: makePicture(count, 1, [128, 128, 128, 255]),
    quats: makePicture(count, 1, [128, 128, 128, version === 2 ? 252 : 255]),
    scales: makePicture(count, 1, [100, 100, 100, 255]),
    sh0: makePicture(count, 1, [128, 128, 128, version === 3 ? 255 : 230]),
    ...(withSh
      ? {
          shN: {
            labels: makePicture(count, 1, [0, 0, 0, 255]),
            centroids: makePicture(64 * 3, 1, [128, 128, 128, 255]),
          },
        }
      : {}),
  };
  return { meta, pictures };
}

interface ZipFile {
  readonly name: string;
  readonly bytes: Uint8Array;
  readonly deflate?: boolean;
}

const header = (size: number, fill: (view: DataView) => void) => {
  const bytes = new Uint8Array(size);
  fill(new DataView(bytes.buffer));
  return bytes;
};

function zip(files: readonly ZipFile[]): Uint8Array {
  const encoder = new TextEncoder();
  const parts: Uint8Array[] = [];
  const central: Uint8Array[] = [];
  let offset = 0;
  for (const file of files) {
    const name = encoder.encode(file.name);
    const body = file.deflate ? new Uint8Array(deflateRawSync(file.bytes)) : file.bytes;
    const method = file.deflate ? 8 : 0;
    const local = header(30 + name.length, (view) => {
      view.setUint32(0, 0x04034b50, true);
      view.setUint16(4, 20, true);
      view.setUint16(8, method, true);
      view.setUint32(18, body.length, true);
      view.setUint32(22, file.bytes.length, true);
      view.setUint16(26, name.length, true);
    });
    local.set(name, 30);
    parts.push(local, body);
    const entry = header(46 + name.length, (view) => {
      view.setUint32(0, 0x02014b50, true);
      view.setUint16(4, 20, true);
      view.setUint16(6, 20, true);
      view.setUint16(10, method, true);
      view.setUint32(20, body.length, true);
      view.setUint32(24, file.bytes.length, true);
      view.setUint16(28, name.length, true);
      view.setUint32(42, offset, true);
    });
    entry.set(name, 46);
    central.push(entry);
    offset += local.length + body.length;
  }
  const directory = central.reduce((sum, each) => sum + each.length, 0);
  const end = header(22, (view) => {
    view.setUint32(0, 0x06054b50, true);
    view.setUint16(8, files.length, true);
    view.setUint16(10, files.length, true);
    view.setUint32(12, directory, true);
    view.setUint32(16, offset, true);
  });
  const all = [...parts, ...central, end];
  const out = new Uint8Array(all.reduce((sum, each) => sum + each.length, 0));
  let at = 0;
  for (const each of all) {
    out.set(each, at);
    at += each.length;
  }
  return out;
}

const encodeUtf8 = (name: string) => new TextEncoder().encode(name);

function makeSogArchive(version: 2 | 3 = 3) {
  const { meta, pictures } = makeSogFixture(4, version, true);
  const metaWithFiles: splats.SogMeta = {
    ...meta,
    means: { ...meta.means, files: ['means_l.webp', 'means_u.webp'] },
    quats: { files: ['quats.webp'] },
    scales: { ...meta.scales, files: ['scales.webp'] },
    sh0: { ...meta.sh0, files: ['sh0.webp'] },
    shN: { ...meta.shN!, files: ['shN_centroids.webp', 'shN_labels.webp'] },
  };
  const planeByName: Record<string, ReturnType<typeof makePicture>> = {
    'means_l.webp': pictures.meansL as ReturnType<typeof makePicture>,
    'means_u.webp': pictures.meansU as ReturnType<typeof makePicture>,
    'quats.webp': pictures.quats as ReturnType<typeof makePicture>,
    'scales.webp': pictures.scales as ReturnType<typeof makePicture>,
    'sh0.webp': pictures.sh0 as ReturnType<typeof makePicture>,
    'shN_centroids.webp': pictures.shN!.centroids as ReturnType<typeof makePicture>,
    'shN_labels.webp': pictures.shN!.labels as ReturnType<typeof makePicture>,
  };
  const bytes = zip([
    { name: 'meta.json', bytes: encodeUtf8(JSON.stringify(metaWithFiles)), deflate: true },
    ...Object.keys(planeByName).map((name) => ({ name, bytes: encodeUtf8(name) })),
  ]);
  const decode = async ({ bytes: raw }: { bytes: Uint8Array }) =>
    planeByName[new TextDecoder().decode(raw)]!;
  return { bytes, decode };
}

/** Builds a 2-LOD, 2-leaf, 3-file virtual PlayCanvas `lod-meta.json` fixture in memory. */
function makeLodFixture(counts = { coarseA: 32, coarseB: 32, fineA: 96, fineB: 96 }) {
  const coarseTotal = counts.coarseA + counts.coarseB;
  const fineA = makeSogFixture(counts.fineA, 3, true);
  const fineB = makeSogFixture(counts.fineB, 3, true);
  const coarse = makeSogFixture(coarseTotal, 3, true);

  const meta: splats.LodMeta = {
    version: 1,
    lodLevels: 2,
    counts: [counts.fineA + counts.fineB, coarseTotal],
    model: 'antialiased',
    filenames: ['0_0/meta.json', '1_0/meta.json', '0_1/meta.json'],
    tree: {
      bound: { min: [-2, -1, -1], max: [2, 1, 1] },
      children: [
        {
          bound: { min: [-2, -1, -1], max: [0, 1, 1] },
          lods: {
            '0': { file: 0, offset: 0, count: counts.fineA },
            '1': { file: 1, offset: 0, count: counts.coarseA },
          },
        },
        {
          bound: { min: [0, -1, -1], max: [2, 1, 1] },
          lods: {
            '0': { file: 2, offset: 0, count: counts.fineB },
            '1': { file: 1, offset: counts.coarseA, count: counts.coarseB },
          },
        },
      ],
    },
  };

  const units: Record<string, { meta: splats.SogMeta; pictures: splats.SogPictures }> = {
    '0_0/': fineA,
    '1_0/': coarse,
    '0_1/': fineB,
  };
  const fetched: string[] = [];
  const load: splats.Load = async (path) => {
    fetched.push(path);
    const slash = path.lastIndexOf('/');
    const dir = path.slice(0, slash + 1);
    const file = path.slice(slash + 1);
    const unit = units[dir]!;
    if (file === 'meta.json') {
      return new TextEncoder().encode(JSON.stringify(unit.meta));
    }
    return new TextEncoder().encode(`${dir}${file}`);
  };
  const decode = async ({ bytes }: { bytes: Uint8Array }) => {
    const key = new TextDecoder().decode(bytes);
    const slash = key.lastIndexOf('/');
    const dir = key.slice(0, slash + 1);
    const file = key.slice(slash + 1);
    const pics = units[dir]!.pictures;
    const pic =
      file === 'means_l.webp'
        ? pics.meansL
        : file === 'means_u.webp'
          ? pics.meansU
          : file === 'quats.webp'
            ? pics.quats
            : file === 'scales.webp'
              ? pics.scales
              : file === 'sh0.webp'
                ? pics.sh0
                : file === 'shN_centroids.webp'
                  ? pics.shN!.centroids
                  : pics.shN!.labels;
    return pic as { width: number; height: number; pixels: Uint8Array<ArrayBuffer> };
  };
  return { meta, load, decode, fetched };
}

describe('splats readers', () => {
  it('sniffs and decodes PLY, SPZ v2/v3, .sog v2/v3 and .splat into Y-up bounds', async () => {
    const ply = await splats.read(buildPly(6, 3));
    expect(ply.count).toBe(6);
    expect(ply.degree).toBe(1);
    expect(ply.bounds.min).toEqual([1, -2, -3]);
    expect(ply.bounds.max).toEqual([6, -2, -3]);

    const sub = await splats.read(buildPly(10, 15), { maxCount: 4, degree: 2 });
    expect(sub.count).toBe(4);
    expect(sub.degree).toBe(2);

    const spz2 = await splats.read(buildSpz(2, 4, 1));
    expect(spz2.count).toBe(4);
    expect(spz2.degree).toBe(1);

    const spz3 = await splats.read(buildSpz(3, 5, 1), { degree: 0 });
    expect(spz3.count).toBe(5);
    expect(spz3.degree).toBe(0);

    const splatBytes = new Uint8Array(64);
    const dv = new DataView(splatBytes.buffer);
    dv.setFloat32(0, 1, true);
    dv.setFloat32(4, 2, true);
    dv.setFloat32(8, 3, true);
    dv.setFloat32(12, 0.1, true);
    dv.setFloat32(16, 0.1, true);
    dv.setFloat32(20, 0.1, true);
    splatBytes.fill(255, 24, 28);
    splatBytes.fill(255, 56, 60);
    const rawSplat = await splats.read(splatBytes);
    expect(rawSplat.count).toBe(2);
    expect(rawSplat.degree).toBe(0);

    for (const v of [2, 3] as const) {
      const archive = makeSogArchive(v);
      const sog = await splats.read(archive.bytes, { decode: archive.decode });
      expect(sog.count).toBe(4);
      expect(sog.degree).toBe(1);
    }
  });

  it('readSog validates version 2/3, texel capacity and SH band clamping', () => {
    const { meta, pictures } = makeSogFixture(4, 3, true);
    expect(splats.readSog(meta, pictures).degree).toBe(1);
    expect(splats.readSog({ ...meta, shN: { ...meta.shN!, bands: 4 } }, pictures).degree).toBe(3);
    expect(() => splats.readSog({ ...meta, version: 1 }, pictures)).toThrow(/version 2 or 3/i);
    expect(() => splats.readSog({ ...meta, count: 16 }, pictures)).toThrow(/fewer texels/i);
  });

  it('floatToHalf packs normal, subnormal, infinity and NaN values', () => {
    expect(floatToHalf(0)).toBe(0);
    expect(floatToHalf(1)).toBe(0x3c00);
    expect(floatToHalf(-1)).toBe(0xbc00);
    expect(floatToHalf(NaN)).toBe(0);
    expect(floatToHalf(1e9)).toBe(0x7bff);
  });
});

describe('splats renderer on recordingRoot', () => {
  it('allocates once, creates zero GPU objects in steady frames and frees on destroy', async () => {
    const { root, log } = recordingRoot();
    const surface = { width: 128, height: 128 };
    const screen = targets.create(root, surface, {
      hdr: { format: 'rgba16float', sampled: true },
      depth: { format: 'depth24plus' },
    });
    const view = cameras.orbit(root, { size: surface, target: [0, 0, 0], distance: 4 });
    view.jump();
    const pass = passes.create(root, { camera: view, color: screen.hdr, depth: screen.depth });

    const cloud = splats.create(root, await splats.read(buildPly(16, 3)), { label: 'test' });
    const drawn = pass.add(cloud.drawing);
    await pipelines.compile([cloud, pass]);
    screen.fit();

    const loop = frames.create(root, (frame) => {
      const cp = frame.encoder.beginComputePass();
      cloud.sort(cp);
      cp.end();
      pass.record(frame, [drawn]);
    });
    loop.run(0);
    const counts = log.counts();
    loop.run(1 / 60);
    loop.run(2 / 60);
    expect(log.counts()).toEqual(counts);

    loop.destroy();
    cloud.destroy();
    pass.destroy();
    screen.destroy();
    expect(log.alive({ uniforms: false })).toHaveLength(0);
  });

  it('decodes static SOG v3 in setup and leaves zero staging textures alive', () => {
    const { root, log } = recordingRoot();
    const { meta, pictures } = makeSogFixture(8, 3, true);
    const cloud = splats.create(root, splats.readSog(meta, pictures));
    // Setup decoded in one submit and destroyed all 7 staging textures
    expect(log.submissions).toBe(1);
    expect(
      log.alive({ uniforms: false }).filter((entry) => entry.startsWith('texture')),
    ).toHaveLength(0);
    cloud.destroy();
    expect(log.alive({ uniforms: false })).toHaveLength(0);
  });

  it('composes splats.from and splats.group with zero steady-frame allocations', async () => {
    const { root, log } = recordingRoot();
    const surface = { width: 64, height: 64 };
    const screen = targets.create(root, surface, {
      hdr: { format: 'rgba16float', sampled: true },
      depth: { format: 'depth24plus' },
    });
    const view = cameras.orbit(root, { size: surface, target: [0, 0, 0], distance: 4 });
    view.jump();
    const pass = passes.create(root, { camera: view, color: screen.hdr, depth: screen.depth });

    const Dot = table.define('Dot', { host: { pos: d.vec3f } });
    const rows = table.create(root, Dot, { capacity: 8 });
    rows.add({ pos: d.vec3f(0, 0, 0) });
    rows.flush();

    const a = splats.create(root, await splats.read(buildPly(8, 0)));
    const b = splats.from(root, rows, {
      splat: (row) => {
        'use gpu';
        return splats.Splat({
          position: row.pos,
          opacity: 1,
          scale: d.vec3f(0.1),
          rotation: d.vec4f(0, 0, 0, 1),
          color: d.vec3f(1),
        });
      },
    });
    const both = splats.group(root, [a, b]);
    expect(both.capacity).toBe(16);
    const drawn = pass.add(both.drawing);
    await pipelines.compile([both, pass]);
    screen.fit();

    const loop = frames.create(root, (frame) => {
      const cp = frame.encoder.beginComputePass();
      both.sort(cp);
      cp.end();
      pass.record(frame, [drawn]);
    });
    loop.run(0);
    const counts = log.counts();
    loop.run(1 / 60);
    expect(log.counts()).toEqual(counts);

    loop.destroy();
    both.destroy();
    a.destroy();
    b.destroy();
    rows.destroy();
    pass.destroy();
    screen.destroy();
    expect(log.alive({ uniforms: false })).toHaveLength(0);
  });
});

describe('splats.stream multi-LOD lifecycle on recordingRoot', () => {
  it('streams chunks into frame.encoder with zero hidden submits, settles via onSettle and reaches steady state', async () => {
    const { root, log } = recordingRoot();
    const surface = { width: 128, height: 128 };
    const screen = targets.create(root, surface, {
      hdr: { format: 'rgba16float', sampled: true },
      depth: { format: 'depth24plus' },
    });
    const view = cameras.orbit(root, { size: surface, target: [0, 0, 0], distance: 4 });
    view.jump();
    const pass = passes.create(root, { camera: view, color: screen.hdr, depth: screen.depth });

    const fixture = makeLodFixture();
    const lod = splats.readLod(fixture.meta, fixture.load, { degree: 1, decode: fixture.decode });
    expect(lod.levels).toBe(2);
    expect(lod.count).toBe(192);

    const streamed = splats.stream(root, lod, { camera: view, capacity: 512, label: 'town' });
    const drawn = pass.add(streamed.drawing);
    await pipelines.compile([streamed, pass]);
    screen.fit();

    // Creation never submits
    expect(log.submissions).toBe(0);

    const manual = frames.manual();
    const stepFrame = (t: number, outcome: frames.Outcome = 'submitted') => {
      const enc = root.createCommandEncoder();
      const frame = manual.begin(enc, t);
      const changed = streamed.update(frame);
      const cp = frame.encoder.beginComputePass();
      streamed.sort(cp);
      cp.end();
      pass.record(frame, [drawn]);
      if (outcome === 'submitted') enc.submit();
      manual.settle(frame, outcome);
      return changed;
    };

    // Frame 1 kicks off async fetches for coarsest + fine chunks
    stepFrame(0);
    await new Promise((r) => setTimeout(r, 20));
    expect(fixture.fetched.length).toBeGreaterThan(0);

    // Discard one frame while a decoded chunk is ready: must roll back and NOT increase resident
    const beforeDiscard = streamed.resident;
    stepFrame(1 / 60, 'discarded');
    expect(streamed.resident).toBe(beforeDiscard);

    // Submit frames until all 3 files decode and arrival fades settle
    for (let i = 2; i < 30; i++) {
      stepFrame(i / 60, 'submitted');
      await new Promise((r) => setTimeout(r, 0));
    }
    expect(streamed.loading).toBe(0);
    expect(streamed.resident).toBe(32 + 32 + 96 + 96);
    expect(streamed.drawn).toBe(192);
    expect(streamed.levels).toEqual([192, 0]);

    // Steady camera frames create zero GPU objects
    const steady = log.counts();
    stepFrame(1.0);
    stepFrame(1.02);
    expect(log.counts()).toEqual(steady);

    // Tightening budget crossfades leaves back to coarsest level and settles cleanly
    streamed.setBudget(96);
    const changedOnBudget = stepFrame(1.05);
    expect(changedOnBudget).toBe(true);
    expect(streamed.levels).toEqual([0, 64]);
    for (let f = 1; f <= 30; f++) stepFrame(1.05 + f * 0.02);
    expect(streamed.drawn).toBe(64);
    expect(streamed.levels).toEqual([0, 64]);

    streamed.destroy();
    pass.destroy();
    screen.destroy();
    expect(log.alive({ uniforms: false })).toHaveLength(0);
  });

  it('refines the leaves nearest the eye first', async () => {
    const { root } = recordingRoot();
    const size = { width: 64, height: 64 };
    // From beside the first leaf, with a budget that refines only one of the two
    const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 6, yaw: -Math.PI / 2 });
    view.jump();
    const fixture = makeLodFixture();
    const lod = splats.readLod(fixture.meta, fixture.load, { degree: 0, decode: fixture.decode });
    const streamed = splats.stream(root, lod, { camera: view, capacity: 130 });
    const loop = frames.create(root, (frame) => void streamed.update(frame));
    const settle = async () => {
      for (let i = 0; i < 30; i++) {
        loop.run(0);
        await new Promise((r) => setTimeout(r, 0));
      }
    };

    await settle();
    expect(streamed.levels).toEqual([96, 32]);
    expect(fixture.fetched).toContain('0_0/meta.json');
    expect(fixture.fetched).not.toContain('0_1/meta.json');

    view.goal.yaw = Math.PI / 2;
    view.jump();
    await settle();
    expect(streamed.levels).toEqual([96, 32]);
    expect(fixture.fetched).toContain('0_1/meta.json');
    expect(streamed.loading).toBe(0);

    loop.destroy();
    streamed.destroy();
  });

  it('refines a level at a time and keeps within its budget', async () => {
    const { root } = recordingRoot();
    const size = { width: 64, height: 64 };
    const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 4 });
    view.jump();
    const fixture = makeLodFixture();
    // The fixture's three files as levels 2, 1 and 0, the finest for the left leaf alone
    const meta: splats.LodMeta = {
      ...fixture.meta,
      lodLevels: 3,
      counts: [96, 96, 64],
      tree: {
        bound: fixture.meta.tree.bound,
        children: [
          {
            bound: { min: [-2, -1, -1], max: [0, 1, 1] },
            lods: {
              '0': { file: 2, offset: 0, count: 96 },
              '1': { file: 0, offset: 0, count: 48 },
              '2': { file: 1, offset: 0, count: 32 },
            },
          },
          {
            bound: { min: [0, -1, -1], max: [2, 1, 1] },
            lods: {
              '1': { file: 0, offset: 48, count: 48 },
              '2': { file: 1, offset: 32, count: 32 },
            },
          },
        ],
      },
    };
    const lod = splats.readLod(meta, fixture.load, { degree: 0, decode: fixture.decode });
    const streamed = splats.stream(root, lod, { camera: view, capacity: 160 });
    streamed.setBudget(130);
    const loop = frames.create(root, (frame) => void streamed.update(frame));
    const settle = async () => {
      for (let i = 0; i < 30; i++) {
        loop.run(0);
        await new Promise((r) => setTimeout(r, 0));
      }
    };

    await settle();
    expect(streamed.levels).toEqual([0, 96, 0]);
    expect(streamed.drawn).toBe(96);

    streamed.setBudget(144);
    await settle();
    expect(streamed.levels).toEqual([96, 48, 0]);
    expect(streamed.drawn).toBe(144);

    loop.destroy();
    streamed.destroy();
  });

  it('defers pool destruction until an unsettled decode frame finishes', async () => {
    const { root, log } = recordingRoot();
    const view = cameras.orbit(root, {
      size: { width: 64, height: 64 },
      target: [0, 0, 0],
      distance: 4,
    });
    view.jump();

    const fixture = makeLodFixture();
    const lod = splats.readLod(fixture.meta, fixture.load, { degree: 0, decode: fixture.decode });
    const streamed = splats.stream(root, lod, { camera: view, capacity: 256 });

    const manual = frames.manual();
    const enc1 = root.createCommandEncoder();
    const f1 = manual.begin(enc1, 0);
    streamed.update(f1);
    enc1.submit();
    manual.settle(f1, 'submitted');
    await new Promise((r) => setTimeout(r, 20));

    // Start frame 2 which records a decode, then destroy BEFORE settling
    const enc2 = root.createCommandEncoder();
    const f2 = manual.begin(enc2, 1 / 60);
    streamed.update(f2);
    streamed.destroy();
    // Pool stays alive until frame 2 settles
    expect(log.alive({ uniforms: false }).length).toBeGreaterThan(0);

    manual.settle(f2, 'discarded');
    expect(log.alive({ uniforms: false })).toHaveLength(0);
  });

  it('rejects malformed SPZ degree-4 headers and handles failed stream fetches cleanly', async () => {
    // 16-byte SPZ v2 header declaring 1 point and invalid SH degree 4 with no payload
    const badSpz = new Uint8Array(16);
    const dv = new DataView(badSpz.buffer);
    dv.setUint32(0, 0x5053474e, true);
    dv.setUint32(4, 2, true);
    dv.setUint32(8, 1, true);
    badSpz[12] = 4;
    badSpz[13] = 12;
    await expect(splats.read(badSpz)).rejects.toThrow(RangeError);

    // Failed chunk fetch invokes onError after bounded retries and stops retrying forever
    const { root } = recordingRoot();
    const view = cameras.orbit(root, {
      size: { width: 64, height: 64 },
      target: [0, 0, 0],
      distance: 4,
    });
    view.jump();
    const fixture = makeLodFixture();
    const errors: string[] = [];
    const lod = splats.readLod(
      fixture.meta,
      async () => {
        throw new Error('offline');
      },
      { degree: 0, decode: fixture.decode },
    );
    const streamed = splats.stream(root, lod, {
      camera: view,
      capacity: 256,
      onError: (_err, file) => errors.push(file),
    });
    const loop = frames.create(root, (frame) => void streamed.update(frame));
    for (let i = 0; i < 12; i++) {
      loop.run(i / 60);
      await new Promise((r) => setTimeout(r, 5));
    }
    expect(errors.length).toBeGreaterThan(0);
    expect(streamed.loading).toBe(0);
    loop.destroy();
    streamed.destroy();
  });

  it('sizes the baseline pool from individually rounded file pages so multi-file baselines never deadlock', async () => {
    const { root } = recordingRoot();
    const view = cameras.orbit(root, {
      size: { width: 64, height: 64 },
      target: [0, 0, 0],
      distance: 10,
    });
    view.jump();
    const nFiles = 10;
    const perFile = 4097; // 2 pages per file -> 20 pages total (> 16 naive pages)
    const filenames = Array.from({ length: nFiles }, (_, i) => `f_${i}/meta.json`);
    const meta: splats.LodMeta = {
      lodLevels: 1,
      counts: [nFiles * perFile],
      filenames,
      tree: {
        bound: { min: [-5, -1, -1], max: [5, 1, 1] },
        children: filenames.map((_, i) => ({
          bound: { min: [-5 + i, -1, -1], max: [-4 + i, 1, 1] },
          lods: { '0': { file: i, offset: 0, count: perFile } },
        })),
      },
    };
    const unitMeta = JSON.stringify({
      version: 3,
      count: perFile,
      means: { mins: [-1, -1, -1], maxs: [1, 1, 1], files: ['means_l.webp', 'means_u.webp'] },
      scales: { codebook: Array.from({ length: 256 }, () => -3), files: ['scales.webp'] },
      quats: { files: ['quats.webp'] },
      sh0: { codebook: Array.from({ length: 256 }, () => 0), files: ['sh0.webp'] },
    });
    const unitBytes = new TextEncoder().encode(unitMeta);
    const lod = splats.readLod(
      meta,
      async (p) => (p.endsWith('meta.json') ? unitBytes : new Uint8Array(1)),
      {
        degree: 0,
        decode: async () => ({ width: 64, height: 65, pixels: new Uint8Array(64 * 65 * 4) }),
      },
    );
    const streamed = splats.stream(root, lod, { camera: view, capacity: 10_000 });
    const loop = frames.create(root, (frame) => void streamed.update(frame));
    for (let i = 0; i < 40; i++) {
      loop.run(i / 60);
      await new Promise((r) => setTimeout(r, 0));
    }
    expect(streamed.resident).toBe(nFiles * perFile);
    expect(streamed.loading).toBe(0);
    loop.destroy();
    streamed.destroy();
  });
});
