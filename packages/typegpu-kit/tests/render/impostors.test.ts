import * as cameras from '../../src/cameras.ts';
import * as passes from '../../src/passes.ts';
import * as targets from '../../src/targets.ts';
import { recordingRoot } from '@typegpu/kit/testing';
import { meshes } from '@typegpu/kit/geometry';
import { describe, expect, it } from 'vitest';
import * as impostors from '../../src/render/impostors.ts';
import * as instances from '../../src/render/instances.ts';
import * as lighting from '../../src/render/lighting.ts';
import * as meshPool from '../../src/render/meshPool.ts';

function scene() {
  const { root, log } = recordingRoot({ features: ['indirect-first-instance'] });
  const pool = meshPool.create(root);
  const box = pool.add(meshes.box());
  const plane = pool.add(meshes.plane());
  return { root, log, pool, box, plane };
}

describe('impostors', () => {
  it('capture the sphere around the pieces, each view in a pass drawing every one, then the mipmaps, into the encoder given', () => {
    const { root, log, pool, box, plane } = scene();
    const atlas = impostors.create(
      root,
      pool,
      [{ model: box }, { model: plane, position: [0, 1, 0] }],
      { views: 3, size: 16 },
    );
    void pool.indices;
    const start = log.events.length;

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

  it('free what they own when destroyed', () => {
    const { root, log } = recordingRoot();
    const pool = meshPool.create(root, { room: { vertices: 4, indices: 6 } });
    const box = pool.add(meshes.box());
    void pool.indices;
    const before = log.alive();
    const atlas = impostors.create(root, pool, box, { size: 16 });
    const encoder = root.createCommandEncoder();
    atlas.record(encoder);
    encoder.submit();
    // Two textures, three multisampled targets, the sphere, its extents and the pieces
    expect(log.alive()).toHaveLength(before.length + 8);
    atlas.destroy();
    expect(log.alive()).toEqual(before);
  });

  it('draw every card through one pipeline, each way a renderer samples through its own', async () => {
    const { root, log, pool, box, plane } = scene();
    const cards = [box, plane].map((model) => {
      const atlas = impostors.create(root, pool, model, { size: 16 });
      return atlas.model;
    });
    const view = cameras.orbit(root, {
      size: { width: 1, height: 1 },
      target: [0, 0, 0],
      distance: 5,
    });
    const things = instances.create(root, pool, { capacity: 2 });
    for (const card of cards) things.add(card);

    const shaders = log.shaders.length;
    for (const sampling of ['nearest', 'blended', 'parallax'] as const) {
      const screen = targets.create(
        root,
        { width: 1, height: 1 },
        { hdr: { format: 'rgba16float' }, depth: { format: 'depth24plus' } },
      );
      screen.fit();
      const lit = passes.create(root, { color: screen.hdr, depth: screen.depth, camera: view });
      lit.add(
        things.renderer().pipe(lighting.create(root).inject()).pipe(impostors.sampled(sampling)),
      );
      await lit.initAsync();
    }
    const fragments = log.shaders
      .slice(shaders)
      .filter((code) => code.includes('@fragment') && code.includes('texture_2d_array'));
    expect(fragments).toHaveLength(3);
    expect(new Set(fragments).size).toBe(3);
  });
});
