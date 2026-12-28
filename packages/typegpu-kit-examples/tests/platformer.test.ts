import { expect, it } from 'vitest';
import type { Score } from '../src/platformer/game.ts';
import { createScene } from '../src/platformer/scene.ts';
import { building } from './utils/examples.ts';

/** A strip of ground with a coin, a far critter and the flag. */
const STRIP = ['', '', '', '@ o          w             F', '###########################'];

const build = building('platformer', createScene);

it('keeps the best time to the flag and starts over', async () => {
  const scores: Score[] = [];
  const { scene, run } = await build({
    map: STRIP,
    onScore: (score) => scores.push({ ...score }),
  });
  scene.input.right = true;
  await run(4.5 * 60, 1 / 60);

  const best = scores.find((score) => score.best !== undefined)?.best;
  expect(best).toBeGreaterThan(3);
  expect(best).toBeLessThan(4.5);
});
