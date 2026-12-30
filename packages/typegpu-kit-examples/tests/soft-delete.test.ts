import { mulberry32 } from 'math/random';
import { recordingRoot } from '@typegpu/kit/testing';
import { d } from 'typegpu';
import { expect, it } from 'vitest';
import { Air, createFleet } from '../src/soft-delete/canopy.ts';
import { createCards } from '../src/soft-delete/cards.ts';
import { createDesk } from '../src/soft-delete/desk.ts';
import { CELLS, COWARD, createFiles } from '../src/soft-delete/files.ts';
import { createHands } from '../src/soft-delete/hands.ts';
import { BUTTON_Y, BUTTONS, cellAt, WINDOW, type ButtonName } from '../src/soft-delete/layout.ts';
import { createScene } from '../src/soft-delete/scene.ts';
import { createStory } from '../src/soft-delete/story.ts';
import { createWindow } from '../src/soft-delete/window.ts';
import { building } from './utils/examples.ts';

const build = building('soft-delete', createScene, { options: { files: 24 } });

it('allocates nothing after its first frame, however many fly and whoever plays', async () => {
  const { log, scene, end, run, warmUp } = await build();
  await warmUp();
  const work = async () => {
    const before = log.events.length;
    await run(1);
    return log.events.length - before;
  };
  const idle = await work();

  const counts = log.counts();

  // The show lets go of its first file at 0.42 s
  await run(100);
  expect(await work(), 'passes and dispatches with a canopy out').toBeGreaterThan(idle);
  expect(log.counts()).toEqual(counts);

  // A stroke and a tap in the sky, until the show takes over again
  scene.pointing.drag?.(0.6, 0.6, true);
  scene.pointing.drag?.(0.8, 0.5, false);
  scene.pointing.end?.();
  scene.pointing.press?.(0.7, 0.6);
  await run(800);
  expect(log.counts()).toEqual(counts);

  end();
});

/** A desk and its pointer, seen straight on, where a point is its place on the window's plane. */
function desktop(count = 48) {
  const { root } = recordingRoot();
  const entries = createFiles(count);
  const fleet = createFleet(root, entries.length);
  const random = mulberry32.create(1);
  const desk = createDesk(
    entries,
    fleet,
    createCards(root, fleet, entries),
    createWindow(root),
    () => mulberry32.sample(random),
  );
  const pushed: ButtonName[] = [];
  const dropped: number[] = [];
  const view = {
    rayAt(x: number, y: number, ray: { origin: number[]; direction: number[] }) {
      ray.origin = [x, y, 40];
      ray.direction = [0, 0, -1];
      return ray;
    },
  };
  const hands = createHands(view as unknown as Parameters<typeof createHands>[0], desk, fleet, {
    touch() {},
    stir() {},
    push: (name) => pushed.push(name),
    pick() {},
    drop: (file) => dropped.push(file),
    restore() {},
  });
  const air: d.Infer<typeof Air> = {
    wind: d.vec3f(),
    time: 0,
    start: d.vec3f(),
    density: 1,
    along: d.vec3f(0, 0, -1),
    reach: 4,
    gust: d.vec3f(),
    gravity: 10,
    count: 0,
  };
  const goal = { target: [0, 0, 0], distance: 1, yaw: 0, pitch: 0 };
  const story = createStory(
    { goal, damping: 1, projectAt: () => undefined } as unknown as Parameters<
      typeof createStory
    >[0],
    desk,
    hands,
    { push() {}, undo: desk.undo },
  );
  /** Runs `seconds` and returns how many canopies move in the last frame. */
  const run = (seconds: number) => {
    let awake = 0;
    for (let t = 0; t < seconds; t += 1 / 60) {
      if (story.playing) story.update(1 / 60, 1.6);
      hands.update(1 / 60, air);
      ({ awake } = desk.update(1 / 60, false, hands.held));
    }
    return awake;
  };
  story.stop();
  return { desk, story, pointing: hands.pointing, pushed, dropped, run };
}

/** A click as each host sends it: the web presses before the stroke ends, native after. */
const CLICKS = {
  web: ['drag', 'move', 'press', 'end'],
  native: ['drag', 'end', 'move', 'press'],
} as const;

it.each(['web', 'native'] as const)(
  'chooses a file and pushes a button once for a click on %s',
  (host) => {
    const { desk, pointing, pushed, dropped, run } = desktop();
    const click = (x: number, y: number) => {
      let stroking = false;
      for (const event of CLICKS[host]) {
        if (event === 'drag') pointing.drag?.(x, y, true);
        if (event === 'move' && stroking) pointing.drag?.(x + 0.05, y, false);
        if (event === 'press') pointing.press?.(x, y);
        if (event === 'end') pointing.end?.();
        stroking = event === 'drag';
      }
      run(0.1);
    };
    const [x, y] = cellAt(4);
    click(x, y);
    expect(desk.files[4]).toMatchObject({ place: 'window', choose: true });
    click(x, y);
    expect(desk.files[4]).toMatchObject({ place: 'window', choose: false });

    click(WINDOW.x + BUTTONS.bin[0] + 1, WINDOW.y + BUTTON_Y);
    expect(pushed).toEqual(['bin']);

    // The coward is nudged, and never leaves for a click
    const [shyX, shyY] = cellAt(COWARD);
    click(shyX, shyY);
    expect(desk.files[COWARD]!.place).toBe('window');
    expect(dropped).toEqual([]);
  },
);

it('folds away the canopy of a file called back before it opened', () => {
  const { desk, pointing, dropped, run } = desktop();
  const [x, y] = cellAt(9);
  pointing.drag?.(x, y, true);
  pointing.drag?.(5, 34, false);
  pointing.end?.();
  expect(dropped).toEqual([9]);
  run(0.5);
  expect(desk.files[9]).toMatchObject({ place: 'air', open: false });
  desk.undo();
  expect(run(6), 'canopies that still move').toBe(0);
  expect(desk.files[9]!.place).toBe('window');
});

it('deletes only what is chosen, and the whole list when all of it is', () => {
  const { desk, run } = desktop();
  for (let i = 0; i < 15; i++) desk.choose(i, true);
  expect(desk.discard().chosen).toHaveLength(15);
  run(3);
  expect(desk.out).toBe(15);

  desk.chooseAll();
  desk.discard();
  run(5);
  expect(desk.out, 'all but the coward').toBe(CELLS * 2 - 1);
});

it('keeps a file that is taken out of a wave and put back, and lets a second press call it off', () => {
  const { desk, pointing, run } = desktop();
  desk.chooseAll();
  const { chosen } = desk.discard();
  // The first column leaves last
  const [x, y] = cellAt(0);
  pointing.drag?.(x, y, true);
  pointing.drag?.(x + 1, y, false);
  pointing.end?.();
  run(3);
  expect(desk.files[0]!.place).toBe('window');
  expect(desk.out).toBe(chosen.length - 1);

  desk.undo();
  run(3);
  desk.chooseAll();
  desk.discard();
  expect(desk.discard().chosen, 'chosen by a second press').toEqual([]);
  expect(desk.gone).toBe(chosen.length);
  desk.undo();
  run(3);
  expect(desk.gone).toBe(0);
});

it('leaves the coward where it is when the show takes over from a person', () => {
  const { desk, story, run } = desktop();
  desk.discard();
  story.resume();
  run(2);
  expect(desk.files[COWARD]!.place).toBe('window');
  expect(desk.out).toBe(0);
});
