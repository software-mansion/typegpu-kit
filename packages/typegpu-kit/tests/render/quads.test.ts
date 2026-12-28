import * as lists from '../../src/lists.ts';
import * as passes from '../../src/passes.ts';
import * as pipelines from '../../src/pipelines.ts';
import * as quads from '../../src/render/quads.ts';
import * as table from '../../src/table.ts';
import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { d } from 'typegpu';
import { expect, it } from 'vitest';

const Card = table.define('Card', { host: { at: d.vec2f } });

it('draws the live rows in one draw, allocates nothing and skips an empty table', async () => {
  const { root, log } = recordingRoot();
  const surface = offscreenSurface(root, { width: 64, height: 64, format: 'rgba8unorm' });
  const cards = table.create(root, Card, { capacity: 8 });
  const { at } = cards.gpu;
  const before = log.counts();
  const strips = quads.each(cards.live(), (row) => {
    'use gpu';
    return quads.fringed(quads.moved(quads.anchored(at(row), d.vec2f(8)), d.vec2f(1)));
  });
  const drawing = passes.drawing({
    ...strips,
    pixelOf: ({ local, size }) => {
      'use gpu';
      return d.vec4f(1) * quads.coverage(local, size);
    },
  });
  expect(log.counts()).toEqual(before);

  const pass = passes.create(root, { color: surface });
  pass.add(drawing);
  await pipelines.compile([pass]);
  const draws: number[][] = [];
  const record = () => {
    const encoder = root.createCommandEncoder();
    pass.record(encoder);
    encoder.submit();
    strips.draw({ draw: (...counts: number[]) => draws.push(counts) } as never);
  };
  record();
  expect(draws).toEqual([]);

  cards.add({ at: [0, 0] });
  const gone = cards.add({ at: [1, 0] });
  cards.add({ at: [1, 1] });
  cards.remove(gone);
  record();
  const counts = log.counts();
  record();
  expect(log.counts()).toEqual(counts);
  expect(log.pipelines).toBe(1);
  // Four vertices for each row up to the last live one, where the removed one collapses
  expect(draws).toEqual([
    [4, 3],
    [4, 3],
  ]);
});

const drawn = (live: Parameters<typeof quads.each>[0]) => {
  const calls: string[] = [];
  const pass = {
    draw: (...counts: number[]) => calls.push(`draw ${counts}`),
    drawIndirect: () => calls.push('indirect'),
  };
  quads
    .each(live, () => {
      'use gpu';
      return quads.anchored(d.vec2f(), d.vec2f(1));
    })
    .draw(pass as never);
  return calls;
};

it('draws a list by its own command, or up to its capacity when that draws no quad', () => {
  const { root } = recordingRoot();
  const cards = table.create(root, Card, { capacity: 8 });
  const own = lists.create(root, cards.live(), { draws: [quads.STRIP] });
  const bare = lists.create(root, cards.live());
  const pairs = lists.create(root, cards.live(), { draws: [{ vertexCount: 6 }] });
  const compute = root.createCommandEncoder().beginComputePass();
  own.compact(compute);
  compute.end();
  expect(drawn(own.groups[0])).toEqual(['indirect']);
  expect(drawn(bare.groups[0])).toEqual(['draw 4,8']);
  expect(drawn(pairs.groups[0])).toEqual(['draw 4,8']);
});
