// Turns a painted land into a map, a few passes a frame and out of sight: water finds its level and
// rivers run, the tiles that no longer fit solve again, roads that lead nowhere go and the rest
// link up. Only a finished map is shown. Painting on starts it over once it is done

import { pipelines, type Frame } from '@typegpu/kit';
import type { TgpuComputePass, TgpuRoot } from 'typegpu';
import { createCollapse } from './collapse.ts';
import type { Grid } from './grid.ts';
import type { Ground } from './land.ts';
import { createLinks } from './links.ts';
import { createPlan } from './plan.ts';
import { createSurvey } from './survey.ts';

/** Passes a frame of the water, of the solver and of the links, and how many cells each reaches. */
const SINKS = { passes: 96, reach: 3 };
const SOLVES = 12;
const FLOODS = { passes: 64, reach: 1.5 };
/** Rounds of links after which the map is shown as it is. A land needs four or so. */
const MOST_ROUNDS = 12;

/** What a map was made for: a land that was painted, or a heap that came down. */
export type Made = 'land' | 'heap';

export type Planner = ReturnType<typeof createPlanner>;

export function createPlanner(root: TgpuRoot, grid: Grid, land: Ground) {
  const plan = createPlan(root);
  const survey = createSurvey(root, grid, land, plan);
  const wave = createCollapse(root, grid, land, plan);
  const links = createLinks(root, grid, wave, land, plan);

  let stage: 'rest' | 'sink' | 'solve' | 'measure' | 'flood' = 'rest';
  let making: Made = 'land';
  let painted = false;
  /** Writes what came down into the plan, or undefined with nothing new. */
  let choices: ((pass: TgpuComputePass) => void) | undefined;
  let passes = 0;
  let rounds = 0;
  /** What this frame counted, and what was counted for a stage that is over. */
  let solved = false;
  let measured = false;
  const stale = new Set<typeof wave.counts | typeof links.counts>();

  const enter = (next: typeof stage) => {
    if (stage === 'solve') stale.add(wave.counts);
    if (stage === 'measure') stale.add(links.counts);
    stage = next;
    passes = 0;
  };

  return {
    plan,
    wave,
    links,
    get stage() {
      return stage;
    },
    /** Whether a heap has come down that no map knows of yet. */
    get asked() {
      return choices !== undefined || (stage !== 'rest' && making === 'heap');
    },

    initAsync: () => pipelines.compile([survey, wave, links]),

    /** Plans the map again, as the land has changed. */
    start() {
      painted = true;
    },

    /** Plans again where a heap came down, which `write` puts into the plan once its turn comes. */
    choose(write: NonNullable<typeof choices>) {
      choices = write;
    },

    /** Goes on by a frame, and returns what it has made a map for once there is one to show. */
    step(pass: TgpuComputePass, size: number): Made | undefined {
      if (stage === 'rest') {
        if (painted) {
          making = 'land';
          painted = false;
          enter('sink');
          survey.brim(pass);
        } else if (choices) {
          making = 'heap';
          choices(pass);
          choices = undefined;
          enter('solve');
        } else return undefined;
        rounds = 0;
      }

      if (stage === 'sink') {
        survey.sink(pass, SINKS.passes);
        passes += SINKS.passes;
        if (passes >= size * SINKS.reach) {
          survey.survey(pass);
          enter('solve');
        }
      } else if (stage === 'solve') {
        if (wave.counts.latest?.open === 0) {
          links.measure(pass, size, making === 'land' && rounds === 0);
          measured = true;
          enter('measure');
        } else {
          wave.step(pass, SOLVES);
          solved = true;
        }
      } else if (stage === 'measure') {
        const { latest } = links.counts;
        if (!latest) return undefined;
        const joined = latest.networks <= 1;
        if ((joined && latest.pruned === 0) || rounds >= MOST_ROUNDS) {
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

    /** Reads this frame's counts back, and forgets those of a stage that is over. */
    capture(frame: Frame) {
      if (solved) wave.counts.capture(frame);
      if (measured) links.counts.capture(frame);
      for (const counts of stale) counts.clear(frame);
      stale.clear();
      solved = measured = false;
    },

    reset() {
      plan.clear();
      wave.reset();
      enter('rest');
      choices = undefined;
    },

    destroy() {
      for (const made of [links, wave, survey, plan]) made.destroy();
    },
  };
}
