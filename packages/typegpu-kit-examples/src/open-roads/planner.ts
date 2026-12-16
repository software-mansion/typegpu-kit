// Turns a painted land into a map, a few passes a frame and out of sight: water finds its level and
// rivers run, the tiles that no longer fit solve again, roads that lead nowhere go and the rest
// link up. Only a finished map is shown. Painting on starts it over once it is done

import { pipelines, type Frame } from '@typegpu/kit';
import type { TgpuComputePass, TgpuRoot } from 'typegpu';
import { createCollapse } from './collapse.ts';
import type { Grid } from './grid.ts';
import type { Ground } from './land.ts';
import { createLinks } from './links.ts';
import type { Roads } from './roads.ts';
import type { Rules } from './rules.ts';

/** Passes a frame of the water, of the solver and of the links, and how many cells each reaches. */
const SINKS = { passes: 96, reach: 3 };
const SOLVES = 12;
const FLOODS = { passes: 64, reach: 1.5 };
/** Rounds of links after which the map is shown as it is. A land needs four or so. */
const MOST_ROUNDS = 12;
/** Frames after which a stage that hears nothing back goes on. */
const PATIENCE = 120;

/** What a map was made for: a land that was painted, or a heap that came down. */
export type Made = 'land' | 'heap';

export function createPlanner(
  root: TgpuRoot,
  grid: Grid,
  rules: Rules,
  land: Ground,
  roads: Roads,
) {
  const wave = createCollapse(root, grid, rules, land);
  const links = createLinks(root, grid, wave, land, roads);

  let stage: 'rest' | 'sink' | 'solve' | 'measure' | 'flood' = 'rest';
  let making: Made = 'land';
  let stale = false;
  /** Writes what came down into the plan, or undefined with nothing new. */
  let choices: ((pass: TgpuComputePass) => void) | undefined;
  let tick = 0;
  /** The first frame whose counts speak for the stage. */
  let since = 0;
  let passes = 0;
  let rounds = 0;

  const enter = (next: typeof stage) => {
    stage = next;
    since = tick + 1;
    passes = 0;
  };
  /** Whether counts from a frame of this stage have come back, `each` of them a frame. */
  const heard = (counted: { readonly tick: number } | undefined, each: number) =>
    counted !== undefined && counted.tick / each >= since;
  const waited = () => tick - since > PATIENCE;

  return {
    wave,
    links,
    get stage() {
      return stage;
    },
    get rounds() {
      return rounds;
    },
    /** Whether a heap has come down that no map knows of yet. */
    get asked() {
      return choices !== undefined || (stage !== 'rest' && making === 'heap');
    },

    initAsync: () => pipelines.compile([wave, links]),

    /** Plans the map again, as the land has changed. */
    start() {
      stale = true;
    },

    /** Plans again where a heap came down, which `write` puts into the plan once its turn comes. */
    choose(write: NonNullable<typeof choices>) {
      choices = write;
    },

    /** Goes on by a frame, and returns what it has made a map for once there is one to show. */
    step(pass: TgpuComputePass, size: number): Made | undefined {
      tick++;
      wave.region.patch({ tick });
      if (stage === 'rest') {
        if (stale) {
          making = 'land';
          stale = false;
          enter('sink');
          land.brim(pass);
        } else if (choices) {
          making = 'heap';
          choices(pass);
          choices = undefined;
          enter('solve');
        } else return undefined;
        rounds = 0;
      }

      if (stage === 'sink') {
        land.sink(pass, SINKS.passes);
        passes += SINKS.passes;
        if (passes >= size * SINKS.reach) {
          land.survey(pass);
          enter('solve');
        }
      } else if (stage === 'solve') {
        const { latest } = wave.counts;
        if ((heard(latest, SOLVES) && latest?.open === 0) || waited()) {
          links.measure(pass, size, making === 'land' && rounds === 0);
          enter('measure');
          since = tick;
        } else wave.step(pass, SOLVES);
      } else if (stage === 'measure') {
        const { latest } = links.counts;
        if (!heard(latest, 1) && !waited()) return undefined;
        const joined = (latest?.networks ?? 0) <= 1;
        if ((joined && latest?.pruned === 0) || rounds >= MOST_ROUNDS || waited()) {
          enter('rest');
          return making;
        }
        rounds++;
        enter('flood');
        passes = joined ? Infinity : 0;
      }

      if (stage === 'flood') {
        if (passes < size * FLOODS.reach) {
          links.flood(pass, FLOODS.passes);
          passes += FLOODS.passes;
        } else {
          links.link(pass);
          enter('solve');
        }
      }
      return undefined;
    },

    /** Reads this frame's counts back. */
    capture(frame: Frame) {
      if (stage === 'solve') wave.counts.capture(frame);
      // Measured once, in the stage's first frame
      if (stage === 'measure' && tick === since) links.counts.capture(frame);
    },

    reset() {
      wave.reset();
      stage = 'rest';
      choices = undefined;
    },

    destroy() {
      for (const made of [links, wave]) made.destroy();
    },
  };
}
