import { frames, scope, text } from '@typegpu/kit';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { expect, it } from 'vitest';
import { createBoard } from '../src/split-flap/board.ts';
import { FACE, PLANE } from '../src/split-flap/flights.ts';
import { createReel } from '../src/split-flap/reel.ts';
import { createStage } from '../src/split-flap/shows.ts';
import { fontFromDisk } from './utils/examples.ts';

it('leaves the scene of the last wave sent, wherever an earlier one still runs', async () => {
  const device = await gpuRoot();
  const root = scope(device);
  const grid = { columns: 60, rows: 30 };
  const { json, atlas } = await fontFromDisk('inter');
  const font = root.add(text.font(root, text.read(json as text.FontData, atlas)));
  const board = createBoard(root, createReel(root, font), createStage(root, () => grid).scene);
  await root.compile();
  board.lay(grid);

  let time = 0;
  const loop = frames.create(root, (frame) => {
    board.record(frame, { pace: 28, contrast: 1.6 }, { tempo: 1, listening: false });
  });
  const run = (count: number) => {
    for (let i = 0; i < count; i++) loop.run((time += 1 / 30));
  };
  // The first comes from a corner, and is still on its way when the last has passed the middle
  board.send(-20, 15, PLANE);
  run(20);
  board.send(0, 0, FACE);
  run(90);

  const modules = await board.modules.buffer.read();
  const shown = modules.slice(0, grid.columns * grid.rows).map(({ show }) => show);
  expect(new Set(shown)).toEqual(new Set([FACE]));
  loop.destroy();
  root.destroy();
  device.destroy();
});
