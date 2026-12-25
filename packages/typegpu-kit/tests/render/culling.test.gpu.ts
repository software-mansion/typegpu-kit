import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d } from 'typegpu';
import { expect, it } from 'vitest';
import { createCulling } from '../../src/render/culling.ts';

const CAPACITY = 1000;
const GROUPS = 3;
const LISTS = 3;
const FIRST = Array.from({ length: 600 }, (_, i) => i);
const SECOND = Array.from({ length: 300 }, (_, i) => 899 - i);

/** List 0 takes rows not divisible by 3, list 1 every row, and list 2 the even rows. */
const seen = (row: number, list: number) => {
  'use gpu';
  if (list === 0) return row % 3 !== 0;
  if (list === 1) return true;
  return row % 2 === 0;
};
const SEEN = [(row: number) => row % 3 !== 0, () => true, (row: number) => row % 2 === 0];

/** 900 rows over several workgroups: group 0 holds rows 0 to 599, group 2 rows 600 to 899 backwards. */
it('lists the rows each active list takes in order, by group, frame after frame', async () => {
  const root = await gpuRoot();
  const listed = root.createReadonly(d.arrayOf(d.u32, CAPACITY + 1), [
    FIRST.length + SECOND.length,
    ...FIRST,
    ...SECOND,
    ...Array<number>(CAPACITY - FIRST.length - SECOND.length).fill(0),
  ]);
  /** Where each list's rows of a group start and how many there are. */
  const spans = root.createBuffer(d.arrayOf(d.vec2u, GROUPS * LISTS)).$usage('storage');
  const span = spans.as('mutable');
  let on: number[] = [];
  const culling = createCulling(root, root, {
    capacity: CAPACITY,
    groups: GROUPS,
    lists: LISTS,
    listed,
    groupOf: (slot) => {
      'use gpu';
      return d.u32(slot >= 600) * 2;
    },
    seen,
    found: (list, group, first, count) => {
      'use gpu';
      span.$[list * GROUPS + group] = d.vec2u(first, count);
    },
    active: (list) => on.includes(list),
  });

  /** Submits a frame that culls each of `records` in turn, and reads what every list holds. */
  const frame = async (...records: number[][]) => {
    const encoder = root.createCommandEncoder();
    const pass = encoder.beginComputePass();
    for (on of records) culling.record(pass, FIRST.length + SECOND.length);
    pass.end();
    encoder.submit();
    const [visible, found] = await Promise.all([culling.visible.read(), spans.read()]);
    return Array.from({ length: LISTS }, (_, list) =>
      Array.from({ length: GROUPS }, (__, group) => {
        const { x, y } = found[list * GROUPS + group]!;
        return visible.slice(x, x + y);
      }),
    );
  };

  const listOf = (list: number) =>
    [FIRST, [], SECOND].map((rows: number[]) => rows.filter(SEEN[list]!));
  const none = [[], [], []];
  expect(await frame([0], [2])).toEqual([listOf(0), none, listOf(2)]);
  expect(await frame([0, 2])).toEqual([listOf(0), none, listOf(2)]);
  expect(await frame([0, 1, 2])).toEqual([listOf(0), listOf(1), listOf(2)]);
  root.destroy();
});
