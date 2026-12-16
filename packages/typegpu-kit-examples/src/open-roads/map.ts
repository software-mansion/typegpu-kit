// The map you paint and play: the land, the planner that makes tiles of it, what each cell shows,
// the heap you raise and the ground they stand on. Its frame records them in the order they hand
// over to each other, so a scene only says where the pointer is and what the brush holds

import { pipelines, type cameras, type Frame } from '@typegpu/kit';
import { d, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { createAim } from './aim.ts';
import { createGrid } from './grid.ts';
import { createHand } from './hand.ts';
import { createHeights } from './heights.ts';
import { Climate, createLand } from './land.ts';
import { GROWN } from './lay.ts';
import { createPlanner } from './planner.ts';
import { createRelief, EASES } from './relief.ts';
import { createDisplay } from './shown.ts';

/** The first land's seed. */
const FIRST = 5;
/** Seconds a new land takes to rise across the map. */
const RISES = 0.9;
/** Passes of the collapse at once as a heap changes, which tell what fits there in the same frame. */
const SORTS = 8;
/** The share of the collapse's speed that a heap comes down with, which is there to be watched. */
const FALL_PACE = 0.42;
/** Seconds after the last change until nothing but cars and water moves. */
const SETTLES = Math.max(GROWN, EASES);
/** How bright the brush's ring is. */
const RING = 0.7;

/** What a frame of the map is given. */
export interface Brushing {
  /** The pointer's ray, or undefined while it is away. */
  readonly ray: cameras.CpuRay | undefined;
  /** Whether the pointer is over the land rather than the cards. */
  readonly onLand: boolean;
  /** How far around the pointer a stroke paints, in cells. */
  readonly radius: number;
  /** Whether each place takes its climate from a map of noise, rather than `climate`. */
  readonly varied: boolean;
  readonly climate: d.Infer<typeof Climate>;
  /** Whether a stroke levels the land before it paints. */
  readonly levels: boolean;
  /** Passes of the collapse shown in a 60th of a second. */
  readonly pace: number;
}

export function createMap(root: TgpuRoot) {
  const grid = createGrid(root);
  const land = createLand(root, grid);
  const planner = createPlanner(root, grid, land);
  const display = createDisplay(root, grid, land, planner);
  const hand = createHand(root, grid, land, planner, display);
  const relief = createRelief(root, grid, land, display);
  const aim = createAim(root, grid, land, relief, display);
  const heights = createHeights(root, relief);

  let size = 0;
  let now = 0;
  /** How many strokes and new lands there have been, each with a seed of its own. */
  let strokes = 0;
  /** How far from `middle` a new land has risen, or undefined once it has. */
  let reach: number | undefined;
  let middle: [number, number] = [0, 0];
  /** Whether the whole map is made new, rather than painted over. */
  let fresh = true;
  /** Whether a stroke has started that the land does not know of. */
  let begins = false;
  let painting = false;
  let lifted = false;
  /** Whether it is a heap that comes down, rather than painted ground. */
  let falling = false;
  let changedAt = 0;
  const seedOf = () => FIRST + strokes - 1;

  /** Makes a new land, or paints all of this one. */
  const sweep = (anew: boolean) => {
    fresh = anew;
    begins = true;
    strokes++;
    reach = 0;
    hand.drop();
    middle = [size / 2, size / 2];
    planner.wave.seed.write(seedOf());
  };

  return {
    grid,
    land,
    planner,
    display,
    hand,
    relief,
    aim,
    heights,
    get size() {
      return size;
    },
    /** Whether a new land is still rising, which takes no strokes. */
    get rising() {
      return reach !== undefined;
    },
    get painting() {
      return painting;
    },
    /** Seconds since the map last changed. */
    get still() {
      return now - changedAt;
    },

    initAsync: () => pipelines.compile([land, planner, display, hand, relief, aim]),

    sweep,
    /** Starts a map `across` cells wide. */
    resize(across: number) {
      size = across;
      for (const each of [land, planner, display, hand, relief]) each.reset();
      strokes = 0;
      sweep(true);
    },
    /** Starts a stroke where the pointer is. */
    stroke() {
      painting = true;
      begins = true;
      lifted = false;
      hand.drop();
      strokes++;
    },
    /** Ends the stroke after the next frame has painted it. */
    lift() {
      lifted = true;
    },

    /** Records a frame of the map, and returns whether it still moves. */
    record(pass: TgpuComputePass, { time, dt }: Frame, brushing: Brushing) {
      const { ray, onLand } = brushing;
      now = time;
      grid.begin(size, now, dt);
      const choosing = hand.busy;
      const rising = reach !== undefined;
      if (reach !== undefined) reach += (size * Math.SQRT1_2 * dt) / RISES + 0.01;
      const paints = rising || painting;
      land.brush.write({
        radius: brushing.radius,
        seed: seedOf(),
        stroke: strokes,
        fresh: rising && fresh ? 1 : 0,
        reach: reach ?? 0,
        middle,
        ring: ray && !choosing ? RING : 0,
        frame: ray && !painting && onLand && !rising ? 1 : 0,
        varied: brushing.varied ? 1 : 0,
        climate: brushing.climate,
      });

      if (begins) land.begin(pass, brushing.levels);
      if (ray) {
        const { origin: o, direction: to } = ray;
        aim.cast(pass, {
          origin: [o[0], o[1], o[2]],
          direction: [to[0], to[1], to[2]],
          start: begins ? 1 : 0,
          strokes: painting ? 1 : 0,
        });
      }
      begins = false;
      const { changed, fell } = hand.act(pass, now);
      if (fell) planner.choose(hand.plan);
      falling = (falling || fell) && !paints;
      if (choosing) changedAt = now;
      if (paints) {
        land.paint(pass);
        display.open();
        changedAt = now;
        if (reach !== undefined && reach > size * Math.SQRT1_2) reach = undefined;
        if (reach === undefined) planner.start();
      }
      if (lifted) painting = false;

      const made = planner.step(pass, size);
      if (made) {
        display.publish(pass, made);
        changedAt = now;
      }
      if (display.playing) changedAt = now;
      const stirred = now - changedAt < SETTLES;
      if (stirred) {
        const pace = falling ? brushing.pace * FALL_PACE : brushing.pace;
        const least = changed ? SORTS : 0;
        display.change(pass, dt, pace, { waits: choosing, asked: planner.asked, least });
        relief.step(pass);
      }
      return stirred;
    },

    /** Reads back what the CPU needs after the frame's compute pass. */
    capture(frame: Frame, stirred: boolean) {
      planner.capture(frame);
      hand.capture(frame);
      if (stirred) heights.capture(frame);
    },

    destroy() {
      for (const each of [heights, relief, hand, display, planner, land, grid]) each.destroy();
    },
  };
}
