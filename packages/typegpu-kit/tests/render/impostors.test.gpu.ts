import { Camera } from '../../src/cameras.ts';
import * as cameras from '../../src/cameras.ts';
import * as frames from '../../src/frames.ts';
import * as passes from '../../src/passes.ts';
import * as targets from '../../src/targets.ts';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { meshes } from '@typegpu/kit/geometry';
import { d, type TgpuRoot } from 'typegpu';
import { describe, expect, it } from 'vitest';
import type * as clips from '../../src/render/clips.ts';
import * as impostors from '../../src/render/impostors.ts';
import * as instances from '../../src/render/instances.ts';
import * as lighting from '../../src/render/lighting.ts';
import * as materials from '../../src/render/materials.ts';
import * as meshPool from '../../src/render/meshPool.ts';
import * as shading from '../../src/render/shading.ts';
import * as poses from '../../src/render/poses.ts';
import { leg } from './leg.ts';

const SIZE = 64;

const Figure = instances.define('Figure', {
  host: { pose: d.u32 },
  deform: (vertex, figure, i) => {
    'use gpu';
    return poses.skinned(i, vertex, figure.pose);
  },
});

/** A colour target and depth, and passes that draw into them, seen through `view`. */
function described(root: TgpuRoot, view: cameras.View) {
  const screen = targets.create(
    root,
    { width: SIZE, height: SIZE },
    { color: { format: 'rgba8unorm' }, depth: { format: 'depth24plus' } },
  );
  return { screen, into: passes.create(root, { ...screen, camera: view }) };
}

/** Draws the casters' shadow and then the renderers into the cleared targets, and reads them. */
function drawer(
  root: TgpuRoot,
  { screen, into }: ReturnType<typeof described>,
  light: lighting.Lighting & { shadow: lighting.Shadow },
  renderers: instances.Renderer[],
  casters: instances.Renderer[],
) {
  const { device } = root;
  const color = root.unwrap(screen.color.output);

  const loop = frames.create(root, (frame) => {
    light.shadow.record(frame, { drawings: casters });
    into.record(frame, { drawings: renderers });
  });

  return async () => {
    loop.run(0);
    const buffer = device.createBuffer({
      size: SIZE * SIZE * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture: color }, { buffer, bytesPerRow: SIZE * 4 }, [
      SIZE,
      SIZE,
    ]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const pixels = new Uint8Array(buffer.getMappedRange().slice(0));
    buffer.destroy();
    return pixels;
  };
}

/** How many pixels of two images are far apart, and how far apart they are on average. */
function apart(seen: Uint8Array, shown: Uint8Array) {
  let far = 0;
  let total = 0;
  for (let i = 0; i < SIZE * SIZE; i++) {
    let gap = 0;
    for (let c = 0; c < 3; c++) gap = Math.max(gap, Math.abs(seen[i * 4 + c] - shown[i * 4 + c]));
    total += gap;
    if (gap > 40) far++;
  }
  return { far: far / (SIZE * SIZE), mean: total / (SIZE * SIZE) };
}

/**
 * A box with a ball on it, on the ground under a sun, as meshes and as one impostor. `leaning`
 * captures the ball that far to the side and draws the card mirrored, beside meshes that lean back.
 */
async function scene(sampling: impostors.Sampling, leaning = 0) {
  const root = await gpuRoot();
  const pool = meshPool.create(root);
  const box = pool.add(meshes.box({ width: 1, height: 2, depth: 1 }));
  const ball = pool.add(meshes.sphere({ radius: 0.6 }));
  const ground = pool.add(meshes.plane({ width: 20, depth: 20 }));
  const light = lighting.create(root, {
    shading: { reflect: shading.lambert },
    settings: {
      sunDirection: [0.5, 1, 0.3],
      sunIntensity: 1,
      skyTop: [0.2, 0.2, 0.2],
      skyBottom: [0.1, 0.1, 0.1],
    },
    shadow: { size: 512, extent: 10, filter: 1 },
  });
  // Between the atlas's views: they lie at whole steps of the hemisphere's grid.
  const view = cameras.orbit(root, {
    size: { width: SIZE, height: SIZE },
    target: [0, 1.2, 0],
    distance: 7,
    yaw: 0.37,
    pitch: 0.31,
  });

  const parts = [
    { model: box, position: [0, 1, 0], color: [0.8, 0.3, 0.2] },
    { model: ball, position: [leaning, 2.4, 0], color: [0.2, 0.6, 0.9] },
  ] as const;
  const atlas = impostors.create(root, pool, parts, { views: 12, size: 128 });
  const capturing = root.createCommandEncoder();
  atlas.record(capturing);
  capturing.submit();

  const floor = instances.create(root, pool, { capacity: 1 });
  floor.add(ground, materials.matte(d.vec3f(0.7)));
  const solid = instances.create(root, pool, { capacity: 2 });
  for (const { model, position, color } of parts) {
    const [x, y, z] = position;
    solid.add(model, { position: [-x, y, z], color: [...color] });
  }
  const cards = instances.create(root, pool, { capacity: 1 });
  cards.add(atlas.model, { scale: [leaning ? -1 : 1, 1, 1] });

  const drawn = described(root, view);
  const grounds = floor.renderer().pipe(light.inject());
  const asMeshes = solid.renderer().pipe(light.inject());
  const asCards = cards.renderer().pipe(light.inject()).pipe(impostors.sampled(sampling));

  return {
    root,
    view,
    asMeshes,
    asCards,
    meshesSeen: drawer(root, drawn, light, [grounds, asMeshes], [grounds, asMeshes]),
    cardsSeen: drawer(root, drawn, light, [grounds, asCards], [grounds, asCards]),
    meshesUnderCards: drawer(root, drawn, light, [grounds, asMeshes], [grounds, asCards]),
  };
}

const SAMPLINGS = ['nearest', 'blended', 'parallax'] as const;
/** The mean gap from the meshes each sampling stays under: blending views without parallax blurs them. */
const MEAN = { nearest: 2.2, blended: 2.8, parallax: 2 };

describe.each(SAMPLINGS)('impostors, %s', (sampling) => {
  it('show a subject as its meshes do from a view between the atlas’s, standing in its shadow', async () => {
    const { root, meshesSeen, cardsSeen } = await scene(sampling);
    // Only the outline's pixels may differ much.
    const { far, mean } = apart(await meshesSeen(), await cardsSeen());
    expect(far).toBeLessThan(0.015);
    expect(mean).toBeLessThan(MEAN[sampling]);
    root.destroy();
  });

  it('show it mirrored under a negative scale', async () => {
    const { root, meshesSeen, cardsSeen } = await scene(sampling, 0.4);
    const { far, mean } = apart(await meshesSeen(), await cardsSeen());
    expect(far).toBeLessThan(0.02);
    expect(mean).toBeLessThan(3);
    root.destroy();
  });

  it('cast the shadow its meshes do, on themselves and the ground, and none on lit faces', async () => {
    const { root, meshesSeen, meshesUnderCards } = await scene(sampling);
    const { far, mean } = apart(await meshesSeen(), await meshesUnderCards());
    expect(far).toBeLessThan(0.005);
    expect(mean).toBeLessThan(0.5);
    root.destroy();
  });
});

it('leave the depth of their meshes in a prepass, without the lag that a shadow map needs', async () => {
  const { root, view, asMeshes, asCards } = await scene('blended');
  const maps = targets.create(
    root,
    { width: SIZE, height: SIZE },
    { meshes: { format: 'depth32float' }, cards: { format: 'depth32float' } },
  );
  const encoder = root.createCommandEncoder();
  const reads = [
    { depth: maps.meshes, drawing: asMeshes },
    { depth: maps.cards, drawing: asCards },
  ].map(({ depth, drawing }) => {
    passes.create(root, { depth, camera: view }).record(encoder, { drawings: [drawing] });
    const buffer = root.device.createBuffer({
      size: SIZE * SIZE * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    root
      .unwrap(encoder)
      .copyTextureToBuffer(
        { texture: root.unwrap(depth.output) },
        { buffer, bytesPerRow: SIZE * 4 },
        [SIZE, SIZE],
      );
    return async () => {
      await buffer.mapAsync(GPUMapMode.READ);
      return new Float32Array(buffer.getMappedRange().slice(0));
    };
  });
  encoder.submit();
  const [solid, flat] = await Promise.all(reads.map((each) => each()));
  // How far a depth lies from the eye, under the camera's projection
  const { near, far } = view.clip;
  const away = (depth: number) => (near * far) / (far - depth * (far - near));
  const gaps = [...solid.keys()]
    .filter((i) => solid[i] < 1 && flat[i] < 1)
    .map((i) => away(flat[i]) - away(solid[i]));
  expect(gaps.length).toBeGreaterThan(300);
  // A shadow map's lag is a third of a unit here
  expect(Math.abs(gaps.reduce((sum, gap) => sum + gap, 0) / gaps.length)).toBeLessThan(0.05);
  root.destroy();
});

/** A square of side 2 facing +z, of `material`, with its uvs' (0, 0) at the top left. */
const square = (material: Partial<meshPool.MaterialData>): meshPool.MeshData => ({
  positions: new Float32Array([-1, 1, 0, -1, -1, 0, 1, -1, 0, 1, 1, 0]),
  normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
  uvs: new Float32Array([0, 0, 0, 1, 1, 1, 1, 0]),
  indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
  material: {
    color: [1, 1, 1, 1],
    roughness: 1,
    metallic: 0,
    emission: [0, 0, 0],
    textures: {},
    ...material,
  },
});

it('captures every pose phase beyond the bound mesh’s box, preserving each and borrowing the poses', async () => {
  const root = await gpuRoot();
  const pool = meshPool.create(root);
  const source = square({ color: [0.2, 0.7, 0.3, 1] });
  const model = pool.add({
    meshes: [
      {
        ...source,
        joints: new Uint16Array(16),
        weights: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
      },
    ],
    images: [],
  });
  const move: clips.ClipData = {
    name: 'move',
    duration: 1,
    channels: [
      {
        joint: 'hip',
        path: 'position',
        interpolation: 'linear',
        times: [0, 1],
        values: [0, 0, 0, 3, 0, 0],
      },
    ],
  };
  const figures = poses.create(root, leg, { move }, { capacity: 256 });
  const posed = [0.5, 1].map((from) => figures.add('move', 0, { from, speed: 0, loop: false }));
  const pose = posed[0];
  const atlas = impostors.create(root, pool, [{ model, pose: posed }], {
    poses: figures,
    views: 8,
  });
  // The figures move in the encoder the capture records into, before it.
  const encoder = root.createCommandEncoder();
  const compute = encoder.beginComputePass();
  figures.animate(compute, 0);
  compute.end();
  atlas.record(encoder);
  encoder.submit();
  const Captured = instances.define('Captured', { host: { shown: d.u32 } });
  const solid = instances.create(root, pool, { kind: Figure, capacity: 1 });
  const body = solid.add(model, { pose });
  const cards = instances.create(root, pool, { kind: Captured, capacity: 1 });
  const card = cards.add(atlas.model);
  const light = lighting.create(root, {
    shading: { reflect: shading.lambert },
    settings: { sunIntensity: 0, skyTop: [0.4, 0.4, 0.4], skyBottom: [0.4, 0.4, 0.4] },
    shadow: {},
  });
  const view = orthographic(root);
  view.uniform.patch({
    viewProjection: d.mat4x4f(0.5, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, -0.1, 0, -1.5, 0, 0.5, 1),
    position: [3, 0, 10],
  });
  const into = described(root, view);
  const asMesh = solid.renderer().pipe(light.inject()).pipe(figures.inject());
  const asCard = cards
    .renderer()
    .pipe(light.inject())
    .pipe(impostors.sampled('nearest'))
    .pipe((cfg) => cfg.with(impostors.phase, Captured.shown));
  expect(atlas.phases).toBe(posed.length);
  for (const [phase, current] of posed.entries()) {
    solid.write(body, { pose: current });
    cards.write(card, { shown: phase });
    const meshesSeen = await drawer(root, into, light, [asMesh], [])();
    const cardsSeen = await drawer(root, into, light, [asCard], [])();
    expect(meshesSeen.some((value, i) => i % 4 === 1 && value > 40)).toBe(true);
    expect(apart(meshesSeen, cardsSeen).mean).toBeLessThan(2);
  }
  atlas.destroy();
  expect(figures.has(pose)).toBe(true);
  expect(figures.count).toBe(posed.length);
  root.destroy();
});

/** Looks down -z with no perspective: a world unit is 16 pixels, the origin centred. */
function orthographic(
  root: TgpuRoot,
): cameras.View & { uniform: import('typegpu').TgpuUniform<typeof Camera> } {
  const uniform = root.createUniform(Camera, {
    viewProjection: d.mat4x4f(0.5, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, -0.1, 0, 0, 0, 0.5, 1),
    position: d.vec3f(0, 0, 10),
    right: d.vec3f(1, 0, 0),
    up: d.vec3f(0, 1, 0),
  });
  return { uniform, inject: () => (cfg) => cfg.with(cameras.current, uniform) };
}
