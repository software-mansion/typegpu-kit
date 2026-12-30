import {
  bloom,
  clock,
  finish,
  passes,
  targets,
  tone,
  type Frame,
  type Scope,
  type Surface,
  type Baked,
} from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { createBakes } from './bakes.ts';
import { createBeach, layOut, reframe, SLOPE } from './beach.ts';
import { createChrome, type Hand } from './chrome.ts';
import { createCrab } from './crab.ts';
import { createErrand } from './errand.ts';
import { createEvening, eveningAt } from './evening.ts';
import { createSand } from './sand.ts';
import { createSea, DRIFT, GRAVITY } from './sea.ts';
import { createShore } from './shore.ts';
import { createStrokes, KIND } from './strokes.ts';
import { createTeller, layThread } from './thread.ts';

const STEP = 1 / 60;
/** The days a visitor can start from, each with a thread of its own. */
const OPENINGS = ['Tuesday', 'Wednesday', 'Thursday', 'Friday'] as const;
/** Seconds a wave digs in the sand for. */
const SOAKED = 5;
const HDR = { format: 'rgba16float', sampled: true } as const;

/** What each way to touch the sand does: half the width it presses, and how deep or high. */
const HANDS = {
  write: { radius: 0.0105, depth: 0.0132, kind: KIND.groove },
  wall: { radius: 0.056, depth: 0.08, kind: KIND.wall },
  dig: { radius: 0.03, depth: 0.022, kind: KIND.groove },
} as const;

export interface SceneOptions {
  /** The app's font. */
  readonly font: Baked;
  /**
   * Water cells along the picture's longer side. The sand has twice as many. Default 768, or 576
   * on a picture as small as a phone's.
   */
  readonly cells?: number;
}

/** A chat thread on a beach: messages are grooves in wet sand, and the sea takes them. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const small = Math.max(surface.width, surface.height) / surface.pixelRatio < 1000;
  // A square picture fills more of the square grid, so it takes a coarser one
  const aspect = surface.width / surface.height;
  const share = Math.min(1, Math.sqrt(Math.max(aspect, 1 / aspect) / 1.6));
  const { cells = Math.round((small ? 576 : 768) * share) } = options;
  // The finer the grid, the shorter the steps a wave crosses it in
  const substeps = Math.ceil(cells / 43);
  const values = {
    day: 'Tuesday' as (typeof OPENINGS)[number],
    evening: 0.5,
    sea: 1,
    drying: 5,
    sound: true,
  };

  const sim = clock.fixedStep({ step: STEP, maxSteps: 2 });
  const beach = createBeach(root);
  const bakes = createBakes(root);
  const evening = createEvening(root, bakes);
  const strokes = createStrokes(root, beach, { size: cells * 2 });
  const sea = createSea(root, beach, { size: cells, substeps });
  const sand = createSand(root, beach, { size: cells, pressed: strokes.view, water: sea.surface });
  const shore = createShore({ beach, evening, bakes, sand, sea });

  const screen = targets.create(root, surface, { hdr: HDR });
  const picture = passes.create(root, { color: screen.hdr });
  const crab = createCrab(root, beach, evening, sea.surface);
  const chrome = createChrome(root, surface, options.font, { beach, water: sea.surface });
  picture.add(shore.drawing, crab.drawing, chrome.drawing);
  const glow = bloom.create(root, {
    source: screen.hdr,
    settings: { threshold: 1.05, knee: 0.5 },
  });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    tone: tone.aces,
    settings: { exposure: 1, glowIntensity: 0.1, vignette: 0.28 },
  });
  await root.compile();

  let plan = layOut(surface, cells);
  /** Days since the first. */
  let day = 0;
  let thread = layThread(plan, day);
  let fresh = 1;
  /** Whether the light changed since the sand was last lit. */
  let stale = false;
  let hand: Hand = 'write';
  /** Seconds since the last wave set out, and how far it means to run. */
  let since = Infinity;
  let reach = 0;
  let told = true;
  let phase = 0.7;

  const audio = createAudio();
  /** How hard a finger scrapes, which fades between moves. */
  let scratch = 0;
  const errand = createErrand({
    press: (mark) => strokes.add(mark),
  });
  const teller = createTeller(() => thread, {
    press: (mark) => strokes.add(mark),
    wave(to, story) {
      told = story;
      reach = to * values.sea * thread.farther;
      since = 0;
      phase += 1.9;
      if (told) chrome.wave();
      else chrome.spare();
    },
    visit: () => chrome.visit(hand),
    scratch: () => (scratch = 0.55),
    written() {
      errand.place(thread.mine.stop);
      chrome.say('Sent');
    },
    crab: () => errand.send(plan),
    day(first) {
      errand.place(undefined);
      if (!first) {
        thread = layThread(plan, ++day);
        chrome.fit(plan, thread);
      }
      chrome.dawn(day);
    },
  });

  const begin = () => {
    plan = layOut(surface, cells);
    day = OPENINGS.indexOf(values.day);
    thread = layThread(plan, day);
    beach.uniform.write(plan.uniform);
    sea.fit(plan);
    sand.fit(plan);
    strokes.clear();
    fresh = 1;
    since = Infinity;
    reach = 0;
    teller.open();
    chrome.fit(plan, thread);
  };
  begin();

  /** Keeps the sand through a small change of shape, as when a phone's address bar folds away. */
  const refit = () => {
    if (Math.abs(Math.log(surface.width / surface.height / plan.aspect)) > 0.12) return begin();
    plan = reframe(plan, surface);
    beach.uniform.write(plan.uniform);
    chrome.fit(plan, thread);
  };

  /** The sea at the paddle: a surge that rises fast and falls away, over a small swell. */
  const swellNow = () => {
    const rise = Math.min(1, since / 0.16);
    const fall = Math.exp(-(Math.max(0, since - 0.34) ** 2) / 0.09);
    const surge = since === Infinity ? 0 : rise * fall;
    const speed = Math.sqrt(2 * GRAVITY * SLOPE * reach);
    return {
      level:
        0.004 * Math.sin(sim.time * 1.7) +
        surge * (0.018 * Math.min(1, reach / 0.35) + 0.04 * reach),
      push: surge * speed * 1.05,
      phase,
      step: STEP,
      dt: STEP / substeps,
      fresh,
    };
  };

  // Queue writes land before the whole frame, so its steps share what they read
  const advance = (frame: Frame, steps: number) => {
    const before = sim.time - steps * STEP;
    for (let i = 0; i < steps; i++) {
      teller.step(STEP);
      errand.step(STEP);
      since += STEP;
    }
    const turned = (offset: number) =>
      Math.floor(sim.time / DRIFT + offset) > Math.floor(before / DRIFT + offset) ? 0 : 1;
    sea.swell.write({ ...swellNow(), keep: d.vec2f(turned(0), turned(0.5)) });
    // Each wave that runs farther digs deeper
    sand.weather.patch({
      fresh,
      wash:
        since > 0.7 && since < SOAKED
          ? Math.min(
              0.02 + (0.66 * (reach / thread.farther) ** 3) / Math.sqrt(thread.farther),
              // A visitor's wall may hold what the sea sends against it
              told ? 1 : 0.14,
            )
          : 0.02,
    });
    strokes.record(frame);
    const pass = frame.encoder.beginComputePass();
    for (let i = 0; i < steps; i++) {
      sand.step(pass);
      sea.step(pass, sand.standing);
    }
    sand.light(pass);
    chrome.gauge(pass, sand.standing);
    pass.end();
    stale = false;
    fresh = 0;
  };

  /** Lets the sand take a visitor's marks, or a new sun, while time stands still. */
  const settle = (frame: Frame) => {
    const marked = strokes.waiting;
    if (marked) strokes.record(frame);
    const pass = frame.encoder.beginComputePass();
    if (marked) sand.step(pass);
    sand.light(pass);
    pass.end();
    stale = false;
  };

  const choose = (next: Hand) => ({
    press() {
      hand = next;
      chrome.advise(next);
    },
    chosen: () => hand === next,
  });
  let last: readonly [number, number] | undefined;
  const pointing: Pointing = {
    press(x, y) {
      // A mouse has begun its stroke by the time it turns out to be a tap
      if (last) return;
      pointing.drag!(x, y, true);
      pointing.end!();
    },
    drag(x, y, start) {
      const at = plan.groundAt(x, y);
      if (start) {
        last = undefined;
        audio.start();
      }
      const from = last ?? at;
      scratch = Math.min(1, scratch + 14 * Math.hypot(at[0] - from[0], at[1] - from[1]));
      teller.touch();
      errand.fright(at);
      strokes.add({
        a: d.vec2f(...from),
        b: d.vec2f(...at),
        level: 0,
        lean: 0,
        tail: 0,
        ...HANDS[hand],
      });
      last = at;
    },
    end() {
      last = undefined;
    },
  };

  let baked = false;
  const settings: Settings<typeof values> = {
    values,
    knobs: {
      day: { options: OPENINGS },
      evening: { min: 0, max: 1, step: 0.01 },
      sea: { min: 0.5, max: 1.5, step: 0.05 },
      drying: { min: 2, max: 40, step: 1, label: 'drying (s)' },
      sound: {},
    },
    write(key) {
      audio.on = values.sound;
      if (key === 'day') begin();
      const light = eveningAt(values.evening);
      evening.uniform.patch(light);
      stale = true;
      sand.weather.patch({ sun: light.sun, step: STEP, drying: values.drying });
    },
  };
  settings.write!();

  return {
    settings,
    pointing,
    destroy: audio.destroy,
    ui: { hand: { write: choose('write'), wall: choose('wall'), dig: choose('dig') } },
    frame(frame: Frame) {
      if (screen.fit()) refit();
      if (!baked) bakes.record(frame.encoder);
      baked = true;

      const steps = sim.update(frame.dt);
      // A fresh beach takes one step, or the next would wipe what the first pressed
      if (steps > 0 || fresh) advance(frame, fresh ? 1 : steps);
      else if (frame.dt === 0 && (stale || strokes.waiting)) settle(frame);
      // The sun runs along the words once each wave has left them full
      evening.uniform.patch({ time: sim.time, glint: -1.5 + (Math.min(since, 9) - 1.8) * 2.1 });
      scratch *= Math.exp(-frame.dt * 14);
      const run = Math.min(since, 9);
      audio.update({
        surge: Math.min(1, run / 0.5) * Math.exp(-run / 1.5) * Math.min(1, 0.5 + reach * 0.5),
        fizz: Math.min(1, run / 1.8) * Math.exp(-Math.max(0, run - 1.8) / 1.6),
        scratch,
        crab: errand.clicks,
      });

      shore.update();
      crab.state.write(errand.state);
      chrome.update(frame.dt, errand.carrier && plan.pictureAt(...errand.carrier));
      picture.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
