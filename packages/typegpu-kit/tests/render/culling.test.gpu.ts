import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { meshes } from '@typegpu/kit/geometry';
import { d } from 'typegpu';
import { expect, it } from 'vitest';
import * as passes from '../../src/passes.ts';
import { createCulling, ENTRY_BITS, RECORD } from '../../src/render/culling.ts';
import * as meshPool from '../../src/render/meshPool.ts';

const CAPACITY = 1000;
const LAYERS = 3;
const FIRST = Array.from({ length: 600 }, (_, i) => i);
const SECOND = Array.from({ length: 300 }, (_, i) => 899 - i);

/** Layer 0 sees rows not divisible by 3, layer 1 every row, and layer 2 the even rows. */
const seen = (row: number) => {
  'use gpu';
  if (passes.layer.$ === 0) return row % 3 !== 0;
  if (passes.layer.$ === 1) return true;
  return row % 2 === 0;
};
const SEEN = [(row: number) => row % 3 !== 0, () => true, (row: number) => row % 2 === 0];

/**
 * 900 rows over several workgroups: model 0 lists rows 0 to 599, model 1 none, and model 2, of two
 * parts, rows 600 to 899 backwards.
 */
it('lists the rows each active layer sees in order, with a draw per part, frame after frame', async () => {
  const root = await gpuRoot({ features: ['indirect-first-instance'] });
  const pool = meshPool.create(root);
  const box = pool.add(meshes.box());
  pool.add(meshes.plane());
  const pair = pool.group([box, box]);
  const listed = root.createReadonly(d.arrayOf(d.u32, CAPACITY + 1), [
    FIRST.length + SECOND.length,
    ...FIRST,
    ...SECOND,
    ...Array<number>(CAPACITY - FIRST.length - SECOND.length).fill(0),
  ]);
  let skipped = 1;
  const culling = createCulling(root, root.pipe(pool.inject()), {
    pool,
    capacity: CAPACITY,
    layers: LAYERS,
    levels: 1,
    listed,
    modelOf: (slot) => {
      'use gpu';
      return d.u32(slot >= 600) * 2;
    },
    seen,
    active: (layer) => layer !== skipped,
  });

  const frame = async () => {
    const encoder = root.createCommandEncoder();
    const pass = encoder.beginComputePass();
    culling.record(pass, FIRST.length + SECOND.length);
    pass.end();
    encoder.submit();
    const [culled, draws] = await Promise.all([culling.culled.read(), culling.draws.read()]);
    return Array.from({ length: LAYERS }, (_, layer) => {
      const drawOf = ({ index }: meshPool.Part) => {
        const at = (layer * meshPool.MOST + index) * RECORD;
        const [indexCount, count, , , first] = draws.slice(at, at + RECORD);
        expect(indexCount).toBe(36);
        expect(first! >>> ENTRY_BITS).toBe(count ? index : 0);
        const start = first! & 0xffffff;
        return culled.slice(start, start + count!);
      };
      return [box, pair].map((model) => model.parts.map(drawOf));
    });
  };

  const listsOf = (layer: number) => {
    const rows = [FIRST, SECOND].map((each) => each.filter(SEEN[layer]!));
    return [[rows[0]], [rows[1], rows[1]]];
  };
  for (let i = 0; i < 2; i++) {
    expect(await frame()).toEqual([listsOf(0), [[[]], [[], []]], listsOf(2)]);
  }
  skipped = -1;
  expect(await frame()).toEqual([listsOf(0), listsOf(1), listsOf(2)]);
  root.destroy();
});
