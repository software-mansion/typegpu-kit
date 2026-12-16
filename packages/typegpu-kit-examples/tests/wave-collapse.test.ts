import { expect, it } from 'vitest';
import { createScene } from '../src/wave-collapse/scene.ts';
import { describeExample, recorded } from './utils/examples.ts';

/** Seconds the wave takes over a 32-cell map at 60 cells a second, and the map to come to rest. */
const SPREADS = 0.5;
const RESTS = 3;

/** The dispatches and render passes among `events`. */
const countsOf = (events: readonly string[]) => ({
  dispatches: events.filter((event) => event === 'dispatch').length,
  passes: events.filter((event) => event === 'begin-render').length,
});

describeExample(
  'wave-collapse',
  createScene,
  (build) => {
    it('solves and redraws the shadow while the wave spreads, then only culls and draws', async () => {
      const { log, next, run } = await build({ passes: 3 });
      await run(2);
      const spreading = countsOf(recorded(log, next));

      await run(Math.ceil((SPREADS + RESTS) / 0.04));
      const resting = countsOf(recorded(log, next));
      // Two kernels for each of 3 passes, the pieces, and two lists of two kernels that cast
      expect(spreading.dispatches - resting.dispatches).toBe(3 * 2 + 1 + 2 * 2);
      // The shadow's pass
      expect(spreading.passes - resting.passes).toBe(1);
    });

    it('wakes for a tap on the map and a stroke across it, and not for one beside it', async () => {
      const { log, scene, next, run } = await build();
      const { pointing, view } = scene;
      // Far enough for the table's surroundings to fill the corners
      view.goal.distance = 60;
      const rest = () => run(Math.ceil((SPREADS + RESTS) / 0.04));
      await rest();
      const resting = countsOf(recorded(log, next));

      pointing.press!(0, 0);
      expect(countsOf(recorded(log, next))).toEqual(resting);

      pointing.press!(0.5, 0.5);
      expect(countsOf(recorded(log, next)).passes).toBe(resting.passes + 1);
      await rest();
      expect(countsOf(recorded(log, next))).toEqual(resting);

      pointing.drag!(0.5, 0.5, true);
      pointing.drag!(0.52, 0.5, false);
      await rest();
      expect(countsOf(recorded(log, next)).passes, 'held').toBe(resting.passes + 1);
      pointing.end!();
      await rest();
      expect(countsOf(recorded(log, next))).toEqual(resting);
    });

    it('starts another map by itself when asked to', async () => {
      const { log, next, run } = await build({ again: 1 });
      await run(Math.ceil((SPREADS + RESTS) / 0.04));
      let woken = 0;
      for (let i = 0; i < 100; i++) {
        if (countsOf(recorded(log, next)).dispatches > 8) woken++;
        await run(1);
      }
      expect(woken).toBeGreaterThan(0);
    });
  },
  {
    options: { size: 32, spread: 60 },
    // The solver's narrowing and deciding; the pieces' laying and, for tiles and plants, two lists
    // of two each; the board's, tiles' and plants' depth and colour, and the shadows of the latter
    // two; the occlusion's 2, the resolve, the bloom's 3 and the final pass
    pipelines: 26,
  },
);
