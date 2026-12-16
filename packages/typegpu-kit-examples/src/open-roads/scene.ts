import { cameras, environment, pipelines, type Frame, type Surface } from '@typegpu/kit';
import type { Inject } from '@typegpu/kit/inject';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Loaded } from '../assets.ts';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import type { assets } from './assets.ts';
import { createHand } from './hand.ts';
import { createHeights } from './heights.ts';
import { createGrid } from './grid.ts';
import { createLand } from './land.ts';
import { createLook } from './look.ts';
import { dusk, focus, lamplight, time } from './palette.ts';
import { GROWN } from './lay.ts';
import { createPieces } from './pieces.ts';
import { createPlanner } from './planner.ts';
import { createRelief, EASES } from './relief.ts';
import { createRoads } from './roads.ts';
import { rulesOf } from './rules.ts';
import { createDisplay } from './shown.ts';
import { sky } from './sky.ts';
import { createWaters } from './water.ts';

const SIZES = [32, 64, 96, 128, 192, 256];
/** How wide the brush goes, in cells, and how much wider with each press. */
const BRUSHES = { min: 3, max: 48 };
const WIDENS = 1.25;
/** Share of the camera's distance per cell across the map that shows most of it. */
const FRAMING = 0.62;
/** The first land's seed. */
const FIRST = 5;
/** How far over the ground the camera keeps. */
const CLEARANCE = 0.8;
/** Seconds a new land takes to rise across the map. */
const RISES = 0.9;
/** Passes of the collapse at once as a heap changes, which tell what fits there in the same frame. */
const SORTS = 8;
/** The share of the collapse's speed that a heap comes down with, which is there to be watched. */
const FALLS = 0.42;
/** How far the pointer moves until a press is a stroke, as a share of the view, or how long it rests. */
const SLIP = 0.008;
const RESTS = 0.22;
/** Seconds from day to night. */
const NIGHTFALL = 1.4;
/** Seconds the land takes into the shade around a heap, and out. */
const SHADES = 0.45;
/** Seconds after the last change until nothing but cars and water moves. */
const SETTLES = Math.max(GROWN, EASES);

/** What a stroke changes, from -1 to 1 each. At 0 it leaves the land as it is. */
const KEEP = { towns: 0, water: 0, hills: 0, warmth: 0, woods: 0, clears: false };
type Climate = typeof KEEP;
/** Climates to paint with, by name. `auto` takes each place's from a map of noise instead. */
const PAINTS = {
  auto: KEEP,
  town: { ...KEEP, towns: 1, woods: -0.5 },
  lake: { ...KEEP, water: 1 },
  mountains: { ...KEEP, hills: 0.6, towns: -1 },
  woods: { ...KEEP, woods: 1, towns: -1 },
  desert: { ...KEEP, warmth: 1 },
  snow: { ...KEEP, warmth: -1 },
  plain: { ...KEEP, towns: -1, water: -1, clears: true },
} satisfies Readonly<Record<string, Climate>>;
type Paint = keyof typeof PAINTS;
const isPaint = (name: string): name is Paint => name in PAINTS;
const OWN = 'as set below';

export const defaults = {
  /** Cells along each side of the map. */
  size: 128,
  /** What a stroke paints: one of the climates by name, or the one below. */
  paint: 'auto',
  ...PAINTS.auto,
  /** How far around the pointer a stroke paints, in cells. */
  brush: 12,
  /** Passes of the collapse shown in a 60th of a second. */
  pace: 0.28,
  /** Whether lamps, windows and headlights light the land. */
  night: false,
  /** Starts a new map this many seconds after the last change, or never at 0. */
  again: 0,
  /** How many cars drive on the roads. */
  cars: 800,
};

/** `step` nearer to `goal`. */
const towards = (from: number, goal: number, step: number) =>
  goal > from ? Math.min(from + step, goal) : Math.max(from - step, goal);

/**
 * Makes a land you can paint and drive right across. Each cell keeps the climate it was painted
 * with. Water fills the hollows and rivers run down from them, towns take the level ground, wave
 * function collapse lays their streets, and roads link them all. Drag to paint new land, or one
 * climate of your choice, and the land around adapts. Click to raise a heap of tiles that are undecided
 * again, try what fits in its middle and watch the heap follow, then take one or let it fall as it
 * will.
 */
export async function createScene(
  root: TgpuRoot,
  surface: Surface,
  options: Loaded<typeof assets> & Partial<typeof defaults>,
) {
  const { models, ...chosen } = options;
  const values = { ...defaults, ...chosen };

  const rules = rulesOf((tile) => models[tile].meshes[0]);
  const roads = createRoads(root, rules, (tile) => models[tile].meshes[0]);
  const grid = createGrid(root);
  const land = createLand(root, grid);
  const planner = createPlanner(root, grid, rules, land, roads);
  const display = createDisplay(root, grid, land, planner.wave, roads);
  const hand = createHand(root, grid, land, rules, planner.wave, display, roads);
  const relief = createRelief(root, grid, land, display, roads);
  const heights = createHeights(root, relief);

  let size = 0;
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 0, 0],
    floor: (x, z) => heights.at(size, x, z) + CLEARANCE,
    distance: values.size * FRAMING,
    yaw: 0.7,
    pitch: 0.6,
    pitchRange: [0.12, 1.5],
    distanceRange: [6, 420],
    near: 0.5,
    far: 900,
  });

  const pieces = createPieces(root, {
    models,
    grid,
    rules,
    roads,
    land,
    display,
    relief,
    camera: view,
  });
  const darkness = root.createUniform(d.f32);
  const shade = root.createUniform(d.f32);
  const fills: Inject = (cfg) =>
    grid
      .inject(cfg)
      .with(time, () => {
        'use gpu';
        return grid.now.$.time;
      })
      .with(dusk, darkness)
      .with(focus, shade)
      .with(lamplight, pieces.glow.at);
  const look = createLook(root, surface, view, fills);
  const { water, sides } = createWaters(grid, land, relief, () => values.size);
  const { prepass, scene } = look;
  const { shadow } = look.light;
  look.shapes.push(prepass.add(pieces.tiles), prepass.add(pieces.decks));
  look.shapes.push(prepass.add(water), prepass.add(sides));
  look.drawn.push(scene.add(pieces.tiles), scene.add(pieces.decks));
  look.drawn.push(scene.add(water), scene.add(sides));
  for (const drawing of pieces.solids) {
    look.shapes.push(prepass.add(drawing));
    look.drawn.push(scene.add(drawing));
  }
  const { tiles, standing } = pieces.casters;
  look.casters.push(shadow.add(tiles), shadow.add(pieces.decks), shadow.add(standing));
  look.drawn.push(scene.add(environment.background(sky)), scene.add(pieces.cards.drawing));
  await pipelines.compile([land, planner, display, hand, relief, pieces, look]);

  let now = 0;
  /** The size of the map the lamps were last lit for, or 0 by day. */
  let lampsAt = 0;
  /** How dark it is, from 0 to 1. */
  let dark = -1;
  /** How far the land has gone into the shade around a heap, from 0 to 1. */
  let shaded = 0;
  /** How many strokes and new lands there have been, each with a seed of its own. */
  let stroke = 0;
  const seedOf = () => FIRST + stroke - 1;
  /** How far from `middle` a new land has risen, or undefined once it has. */
  let reach: number | undefined;
  let middle: [number, number] = [0, 0];
  /** Whether the whole map is made new, rather than painted over. */
  let fresh = true;
  /** Whether a stroke has started that the land does not know of. */
  let begins = false;
  let changedAt = 0;
  /** Whether it is a heap that comes down, rather than painted ground. */
  let falling = false;

  /** Makes a new land, or paints all of this one. */
  const sweep = (anew: boolean) => {
    fresh = anew;
    begins = true;
    stroke++;
    reach = 0;
    hand.drop();
    middle = [size / 2, size / 2];
    planner.wave.region.patch({ seed: seedOf() });
  };
  const resize = () => {
    size = values.size;
    for (const held of [land, planner, display, hand, relief, pieces]) held.reset();
    shadow.setExtent(size * 1.5);
    view.goal.distance = size * FRAMING;
    stroke = 0;
    sweep(true);
  };

  // Where the pointer is, and whether it paints. A press is a tap until it moves or rests
  let pointed: [number, number] | undefined;
  let pressed: { x: number; y: number; at: number } | undefined;
  /** Whether it was pressed on the cards, where no stroke starts. */
  let dealing = false;
  let painting = false;
  let lifted = false;
  let gone = false;
  /** Whether the pointer has moved since the last frame with no button down. */
  let moved = false;
  const startStroke = () => {
    pressed = undefined;
    painting = true;
    begins = true;
    lifted = false;
    hand.drop();
    stroke++;
  };
  const pointing: Pointing = {
    move(x, y) {
      pointed = [x, y];
      gone = false;
      moved = true;
    },
    press(x, y) {
      pointed = [x, y];
      const on = pieces.cards.at(x, y);
      if (typeof on === 'number') hand.take(on);
      else if (on === 'deck') hand.turn();
      else if (on !== 'between' && pressed && reach === undefined) hand.raise();
      pressed = undefined;
      moved = false;
    },
    // A tap may lift and leave before a frame has seen it start
    leave: () => (gone = true),
    drag(x, y, start) {
      pointed = [x, y];
      gone = false;
      if (start) {
        const on = pieces.cards.at(x, y);
        dealing = typeof on === 'number' || on === 'deck' || on === 'between';
      }
      if (dealing || reach !== undefined || painting) return;
      if (start) pressed = { x, y, at: now };
      else if (!pressed || Math.hypot(x - pressed.x, y - pressed.y) > SLIP) startStroke();
    },
    end() {
      pressed = undefined;
      dealing = false;
      lifted = true;
    },
  };

  /** What there is to choose from, on the deck it belongs to. */
  const dealt = ({ cell, high, offers }: NonNullable<typeof hand.choice>) => {
    const x = (cell % size) + 0.5 - size / 2;
    const z = Math.floor(cell / size) + 0.5 - size / 2;
    return { foot: [x, heights.at(size, x, z), z], high, offers };
  };

  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
  /** The climate the sliders hold. */
  const held = (): Climate => {
    const { towns, water: wet, hills, warmth, woods, clears } = values;
    return { towns, water: wet, hills, warmth, woods, clears };
  };

  // Zooming in goes to what is under the pointer, and zooming out back to the middle of the map
  let zoomed = view.goal.distance;
  const follow = () => {
    const { goal } = view;
    const [x, , z] = goal.target;
    let to = [x, z];
    if (goal.distance < zoomed && pointed) {
      const met = heights.meet(size, ray);
      const share = 1 - goal.distance / zoomed;
      if (met) to = [x + (met[0] - x) * share, z + (met[2] - z) * share];
    } else if (goal.distance > zoomed) {
      const left = Math.max(size * FRAMING - zoomed, 1e-3);
      const stays = 1 - Math.min((goal.distance - zoomed) / left, 1);
      to = [x * stays, z * stays];
    }
    zoomed = goal.distance;
    goal.target = [to[0], heights.at(size, to[0], to[1]), to[1]];
  };

  const pick = (paint: Paint) => Object.assign(values, PAINTS[paint], { paint });
  const widen = (by: number) => {
    values.brush = std.clamp(Math.round(values.brush * by), BRUSHES.min, BRUSHES.max);
  };
  const press = (paint: Paint) => ({
    press: () => pick(paint),
    chosen: () => values.paint === paint,
  });

  const climate = { min: -1, max: 1, step: 0.05, folder: 'mix your own paint', live: true };
  const settings: Settings<typeof values> = {
    values,
    knobs: {
      paint: { options: [...Object.keys(PAINTS), OWN], live: true },
      brush: { label: 'brush width', ...BRUSHES, step: 1, live: true },
      pace: { label: 'collapse speed', min: 0.05, max: 4, step: 0.05 },
      night: {},
      towns: climate,
      water: climate,
      hills: climate,
      warmth: climate,
      woods: climate,
      clears: { label: 'plain first', folder: climate.folder, live: true },
      size: { label: 'cells a side', options: SIZES, folder: 'map' },
      cars: { min: 0, max: 4000, step: 50, folder: 'map' },
      again: { label: 'new land after', min: 0, max: 60, step: 1, folder: 'map' },
    },
    write(key) {
      if (key === 'paint' && isPaint(values.paint)) pick(values.paint);
      else if (key !== undefined && key in KEEP) values.paint = OWN;
      if (size !== values.size) resize();
    },
    actions: { 'new land': () => sweep(true), 'paint it all': () => sweep(false) },
    readouts: {
      planning: () => planner.stage,
      'road networks': () => planner.links.counts.latest?.networks ?? 0,
    },
  };

  return {
    view,
    settings,
    pointing,
    ui: {
      brush: () => `paint: ${values.paint}, ${values.brush} wide`,
      paints: {
        auto: press('auto'),
        town: press('town'),
        lake: press('lake'),
        mountains: press('mountains'),
        woods: press('woods'),
        desert: press('desert'),
        snow: press('snow'),
        plain: press('plain'),
        narrower: { press: () => widen(1 / WIDENS) },
        wider: { press: () => widen(WIDENS) },
      },
    },

    frame(frame: Frame) {
      const { dt } = frame;
      now = frame.time;
      grid.begin(size, now, dt);
      follow();
      view.update(dt);

      const evening = values.night ? 1 : 0;
      if (dark !== evening) {
        // At once as the scene starts, and then over a moment
        dark = dark < 0 ? evening : towards(dark, evening, dt / NIGHTFALL);
        darkness.write(dark);
        look.darken(dark);
      }

      if (pressed && now - pressed.at > RESTS) startStroke();
      // Over the cards the pointer is not on the land, and away from them the heap falls
      const on = pointed && !painting ? pieces.cards.at(...pointed) : undefined;
      const card = typeof on === 'number' ? on : undefined;
      if (on === 'far' && moved) hand.drop();
      else if (on !== 'between') hand.try(card);
      moved = false;
      const onLand = on === undefined || on === 'near' || on === 'far';
      const choosing = hand.busy;
      const { choice } = hand;
      const shades = choice ? 1 : 0;
      if (shaded !== shades) {
        shaded = towards(shaded, shades, dt / SHADES);
        shade.write(std.smoothstep(0, 1, shaded));
      }
      const rising = reach !== undefined;
      if (reach !== undefined) reach += (size * Math.SQRT1_2 * dt) / RISES + 0.01;
      const paints = rising || painting;
      land.brush.write({
        radius: values.brush,
        seed: seedOf(),
        stroke,
        fresh: rising && fresh ? 1 : 0,
        reach: reach ?? 0,
        middle,
        ring: pointed && !choosing ? 0.7 : 0,
        frame: pointed && !painting && onLand && !rising ? 1 : 0,
        varied: values.paint === 'auto' ? 1 : 0,
        climate: { ...held(), clears: values.clears ? 1 : 0 },
      });

      const compute = frame.encoder.beginComputePass();
      if (begins) {
        const levels = values.towns > 0 || values.hills < 0 || values.clears;
        land.begin(compute, levels || values.paint === 'auto');
      }
      if (pointed) {
        view.rayAt(pointed[0], pointed[1], ray);
        const { origin, direction } = ray;
        relief.aim(compute, {
          origin: [origin[0], origin[1], origin[2]],
          direction: [direction[0], direction[1], direction[2]],
          start: begins ? 1 : 0,
          strokes: painting ? 1 : 0,
        });
      }
      begins = false;
      const { changed, fell } = hand.act(compute, now);
      if (fell) planner.choose(hand.plan);
      falling = (falling || fell) && !paints;
      if (choosing) changedAt = now;
      if (paints) {
        land.paint(compute);
        display.open();
        changedAt = now;
        if (reach !== undefined && reach > size * Math.SQRT1_2) reach = undefined;
        if (reach === undefined) planner.start();
      }
      if (lifted) painting = false;
      if (gone && !painting) pointed = undefined;

      const made = planner.step(compute, size);
      if (made) {
        display.publish(compute, made);
        changedAt = now;
      }
      if (display.playing) changedAt = now;
      const stirred = now - changedAt < SETTLES;
      if (stirred) {
        const pace = falling ? values.pace * FALLS : values.pace;
        const least = changed ? SORTS : 0;
        display.change(compute, dt, pace, { waits: choosing, asked: planner.asked, least });
        relief.step(compute);
        pieces.lay(compute, size);
      }
      const aspect = surface.width / surface.height;
      pieces.cards.step(choice && dealt(choice), { now, dt, aspect, over: card, took: hand.took });
      pieces.drive(compute, dt, values.cars);
      if (dark > 0) {
        if (stirred || lampsAt !== size) pieces.glow.shine(compute, size);
        pieces.glow.beam(compute, size, values.cars);
      }
      lampsAt = dark > 0 ? size : 0;
      pieces.cull(compute);
      compute.end();
      planner.capture(frame);
      hand.capture(frame);
      if (stirred) heights.capture(frame);

      look.record(frame, stirred);

      if (values.again > 0 && now - changedAt > values.again) sweep(true);
    },

    destroy() {
      const made = [look, pieces, heights, relief, hand, display, planner, land, grid];
      for (const each of [...made, roads.buffer]) each.destroy();
    },
  };
}
