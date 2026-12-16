import * as cameras from '../../src/cameras.ts';
import * as passes from '../../src/passes.ts';
import * as targets from '../../src/targets.ts';
import { recordingRoot } from '@typegpu/kit/testing';
import { meshes } from '@typegpu/kit/geometry';
import { type TgpuRoot } from 'typegpu';
import { describe, expect, it } from 'vitest';
import * as impostors from '../../src/render/impostors.ts';
import * as instances from '../../src/render/instances.ts';
import * as lighting from '../../src/render/lighting.ts';
import * as meshPool from '../../src/render/meshPool.ts';

const FIRST_INSTANCE = ['indirect-first-instance'];

/** Passes into an HDR target and depth, of `samples`, seen through `view`. */
const hdr = (root: TgpuRoot, view: cameras.View, samples = 1) => {
  const screen = targets.create(
    root,
    { width: 1, height: 1 },
    {
      hdr: { format: 'rgba16float', samples },
      depth: { format: 'depth24plus', samples },
    },
  );
  screen.fit();
  return passes.create(root, { color: screen.hdr, depth: screen.depth, camera: view });
};

/** Adds `renderer` to passes seen through `view`, and to the lighting's shadow when it has one. */
function compiled(
  root: TgpuRoot,
  view: cameras.View,
  light: lighting.Lighting,
  renderer: instances.Renderer,
  samples = 1,
) {
  const lit = hdr(root, view, samples);
  lit.add(renderer);
  light.shadow?.add(renderer);
  return Promise.all([lit.initAsync(), light.shadow?.initAsync()]).then(() => undefined);
}

function scene() {
  const { root, log } = recordingRoot({ features: FIRST_INSTANCE });
  const pool = meshPool.create(root, { vertices: 200, indices: 400, capacity: 8 });
  const box = pool.add(meshes.box());
  const plane = pool.add(meshes.plane());
  const card = pool.add(impostors.CARD).meshes[0];
  return { root, log, pool, box, plane, card };
}

describe('impostors', () => {
  it('capture the sphere around the parts, each view in a pass drawing every part, then the mipmaps, into the encoder given', () => {
    const { root, log, pool, box, plane, card } = scene();
    const start = log.events.length;
    const atlas = impostors.create(
      root,
      pool,
      [{ mesh: box }, { mesh: plane, position: [0, 1, 0] }],
      { card, views: 3, size: 16 },
    );
    expect(log.events.slice(start)).toEqual([]);

    const encoder = root.createCommandEncoder();
    atlas.record(encoder);
    expect(log.events.slice(start)).not.toContain('submit');
    encoder.submit();

    const capture = log.events.slice(start);
    // The sphere's extents emptied, its box and its radius fitted, then the sphere written.
    const fit = ['begin-compute', 'dispatch', 'dispatch', 'dispatch', 'dispatch', 'end-compute'];
    expect(capture.slice(0, fit.length)).toEqual(fit);
    const view = ['begin-render', 'draw-indexed', 'draw-indexed', 'end-render'];
    const views = capture.slice(fit.length, fit.length + 9 * 4);
    expect(views).toEqual(Array.from({ length: 9 }, () => view).flat());
    // Four levels below the first of 16 texels, nine layers each, of both textures.
    const level = ['begin-render', 'draw', 'end-render'];
    expect(capture.slice(fit.length + 9 * 4, -1)).toEqual(
      Array.from({ length: 2 * 4 * 9 }, () => level).flat(),
    );
    expect(capture.at(-1)).toBe('submit');
  });

  it('share the card, adding nothing to the pool, and free what they own when destroyed', () => {
    const { root, log, pool, box, card } = scene();
    const before = log.alive();
    const count = pool.meshes.length;
    const atlas = impostors.create(root, pool, box, { card, size: 16 });
    impostors.create(root, pool, box, { card, size: 16 }).destroy();
    expect(pool.meshes).toHaveLength(count);
    const encoder = root.createCommandEncoder();
    atlas.record(encoder);
    encoder.submit();
    // The atlas's two textures, its three multisampled targets, the sphere, its extents and the
    // parts.
    expect(log.alive()).toHaveLength(before.length + 8);
    atlas.destroy();
    expect(log.alive()).toEqual(before);
  });

  it('read one atlas each way a renderer asks, through pipelines of its own', async () => {
    const { root, log, pool, box, card } = scene();
    const atlas = impostors.create(root, pool, box, { card, size: 16 });
    const view = cameras.orbit(root, {
      size: { width: 1, height: 1 },
      target: [0, 0, 0],
      distance: 5,
    });
    const light = lighting.create(root);
    const cards = instances.create(root, pool, { kind: impostors.Impostor, capacity: 1024 });
    cards.add(card);

    const shaders = log.shaders.length;
    for (const sampling of ['nearest', 'blended', 'parallax'] as const) {
      await compiled(
        root,
        view,
        light,
        cards.renderer().pipe(light.inject()).pipe(atlas.inject(sampling)),
      );
    }
    const fragments = log.shaders.slice(shaders).filter((code) => code.includes('@fragment'));
    expect(fragments).toHaveLength(3);
    expect(new Set(fragments).size).toBe(3);
  });
});
