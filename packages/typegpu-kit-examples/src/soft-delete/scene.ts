import {
  bloom,
  cameras,
  clock,
  finish,
  passes,
  readback,
  targets,
  text,
  tone,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { mulberry32 } from 'math/random';
import { d } from 'typegpu';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { createBin } from './bin.ts';
import { Air, STEP, WAKE } from './canopy.ts';
import { createCards } from './cards.ts';
import { createDesk, FEW } from './desk.ts';
import { createDust } from './dust.ts';
import { COWARD, createFiles, HEAVY } from './files.ts';
import { BIN } from './ground.ts';
import { createHands, GUST, type Hands } from './hands.ts';
import { createLand } from './land.ts';
import type { ButtonName } from './layout.ts';
import { createNylon } from './nylon.ts';
import { createOverlay } from './overlay.ts';
import { createReport } from './report.ts';
import { createSeeds } from './seeds.ts';
import { createShade } from './shade.ts';
import { createSigns } from './signs.ts';
import { createSim } from './sim.ts';
import { createSky } from './sky.ts';
import { createSpill } from './spill.ts';
import { createStory } from './story.ts';
import { createTrees } from './trees.ts';
import { createWindow } from './window.ts';

const HDR = 'rgba16float';
const FOV = 0.87;
/** Seconds without a touch before the show goes on. */
const PATIENCE = 9;
/** Radians a second the hardest knock turns the view with. */
const KNOCK = 0.3;
/** What is in the heavy one. */
const LOTS = '214,908 files';
/** Seconds a lone canopy's snap is held for. */
const HOLD = 0.06;
/** Most steps in a frame; a slower device sees everything slower, and nothing out of step. */
const MOST = 4;

export interface SceneOptions {
  readonly font: Baked;
  /** Files in all, from the 24 that the window shows to 48. Default 48. */
  readonly files?: number;
}

/** A desktop whose deleted files float down into its wallpaper on parachutes of simulated nylon. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const screen = targets.create(root, surface, {
    color: { format: HDR, samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
    hdr: { format: HDR, sampled: true },
  });
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 14, 8],
    distance: 28,
    yaw: 0,
    pitch: 0.18,
    fov: FOV,
    near: 0.5,
    far: 4000,
    distanceRange: [4, 200],
  });
  const values = { wind: 0.4, air: 1, gravity: 1, sound: true };

  const entries = createFiles(options.files ?? 48);
  const sim = createSim(root, entries.length);
  const { fleet } = sim;
  const font = text.font(root, options.font);
  const sky = createSky(root);
  const shade = createShade(root);
  const nylon = createNylon(
    root,
    fleet,
    entries.map(({ dye }) => dye),
  );
  const cards = createCards(root, fleet, entries);
  const panel = createWindow(root);
  const bin = createBin(root);
  const trees = createTrees(root, fleet);
  const seeds = createSeeds(root, fleet);
  const signs = createSigns(root, font, fleet, cards, entries);
  const overlay = createOverlay(root, font, surface);
  const scene = passes
    .create(root, {
      color: screen.color,
      resolve: screen.hdr,
      depth: screen.depth,
      camera: view,
      shared: [shade.part],
    })
    .pipe(sky.fill)
    .pipe(shade.fill);
  scene.add(
    sky.drawing,
    createLand(root, fleet),
    trees.drawing,
    bin.drawing,
    panel.drawing,
    cards.drawing,
    nylon.canopies,
    nylon.cords,
    createSpill(fleet),
    createDust(fleet),
    seeds.drawing,
    ...signs.drawings,
  );

  shade.pass.add(trees.shadow, bin.shadow, cards.shadow, nylon.shadows);

  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.6 } });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    tone: tone.aces,
    glow,
    settings: { vignette: 0.2, glowIntensity: 0.14, exposure: 0.72 },
  });
  const bodies = readback.create(root, fleet.bodies, { hz: 30 });
  await root.compile();

  const random = mulberry32.create(4);
  const desk = createDesk(entries, fleet, cards, panel, () => mulberry32.sample(random));
  const steps = clock.fixedStep({ step: STEP, maxSteps: MOST });
  const air: d.Infer<typeof Air> = {
    wind: d.vec3f(),
    time: 0,
    start: d.vec3f(0, 1000, 0),
    density: 1,
    along: d.vec3f(0, 0, -1),
    reach: 4,
    gust: d.vec3f(),
    gravity: 10,
    count: 0,
  };

  const audio = root.add(createAudio());
  const seenAt = [0, 0, 0];
  /** Where a place is in the picture from left to right, -1 to 1. */
  const panOf = (at: ArrayLike<number>) => {
    view.projectAt(at, seenAt);
    return seenAt[0]! * 2 - 1;
  };
  /** How hard the picture is knocked, which dies away. */
  let jolt = 0;
  /** Seconds that time nearly stands still for, at the snap of a lone canopy. */
  let held = 0;
  const report = createReport(entries.length, {
    opened(_, at, strength) {
      audio.snap(panOf(at), strength);
      if (desk.out > 2) return;
      jolt = 1;
      held = HOLD;
    },
    landed(file, at, strength) {
      const { mass } = entries[file]!;
      const inBin = Math.hypot(at[0]! - BIN.x, at[2]! - BIN.z) < BIN.rim;
      audio.land(panOf(at), mass, strength, inBin);
      if (mass < 5) return;
      jolt = 1.8 * strength;
      overlay.say('Hard deleted', `${entries[file]!.name}, ${LOTS}`);
    },
  });

  const down = { all: 0, bin: 0 };
  let untouched = 0;
  /** Tells of a delete by the only file's name, or by how many there were. */
  const tell = (files: readonly number[]) => {
    const what = files.length === 1 ? entries[files[0]!]!.name : `${files.length} files`;
    overlay.say('Soft deleted', `${what}, deleted_at 18:42`);
  };
  const undo = () => {
    const { gone, broken } = desk;
    if (gone === 0) return;
    audio.recall();
    const heavy = entries[HEAVY]!.name;
    if (!broken) {
      desk.undo();
      overlay.say('Restored', `${gone} ${gone === 1 ? 'file' : 'files'}, deleted_at null`);
    } else if (gone > 1) {
      // What was deleted hard stays where it is, until it is asked for by itself
      desk.undo(HEAVY);
      overlay.say('Restored', `${gone - 1} ${gone === 2 ? 'file' : 'files'}, not ${heavy}`);
    } else {
      desk.undo();
      overlay.say('Reinstalled', `${heavy}, ${LOTS}`);
    }
  };
  const push = (name: ButtonName) => {
    down[name] = 0.16;
    audio.click();
    if (name === 'all') return desk.chooseAll();
    const { chosen, shy } = desk.discard();
    if (chosen.length > 0) tell(chosen);
    else if (shy) overlay.say('Not deleted', `${entries[COWARD]!.name} would rather not`);
    else if (desk.gone > 0) undo();
  };
  const hands: Hands = createHands(view, desk, fleet, {
    stir() {
      untouched = 0;
    },
    touch() {
      untouched = 0;
      story.stop();
      // Only a press may start the sound, so a page nobody has touched is silent
      audio.wake();
    },
    push,
    pick: () => audio.rustle(),
    drop(file) {
      audio.rustle(0.2);
      tell([file]);
    },
    restore: (file) => overlay.say('Restored', `${entries[file]!.name}, deleted_at null`),
  });
  const story = createStory(view, desk, hands, {
    push,
    undo() {
      down.bin = 0.16;
      undo();
    },
  });

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      wind: { min: 0, max: 3, step: 0.05 },
      air: { label: 'thickness of the air', min: 0.3, max: 3, step: 0.05 },
      gravity: { min: 0.2, max: 2.5, step: 0.05 },
      sound: {},
    },
  };
  const foot = [0, 0, 0];

  let first = true;
  return {
    settings,
    pointing: hands.pointing,

    frame(frame: Frame) {
      const passed = Math.min(frame.dt, MOST * STEP);
      held -= passed;
      const dt = held > 0 ? passed * 0.12 : passed;
      const aspect = surface.width / surface.height;
      const taken = bodies.take();
      if (taken) {
        desk.see(taken);
        report.read(taken);
      }

      // Nobody's files are called back while they fall
      untouched = hands.busy || desk.falling ? 0 : untouched + frame.dt;
      if (!story.playing && untouched > PATIENCE) story.resume();
      story.update(dt, aspect);
      if (first) view.jump();
      jolt *= Math.exp(-dt * 7);
      // The view eases after its goal, so a knock pushes the goal far for a moment
      view.goal.pitch += (KNOCK * jolt * Math.cos(air.time * 38)) / view.damping;
      view.update(dt);

      const { pressed } = desk;
      for (const name of ['all', 'bin'] as const) {
        down[name] -= dt;
        pressed[name] += ((down[name] > 0 ? 1 : 0) - pressed[name]) * (1 - Math.exp(-dt * 30));
      }
      const offered = desk.away && !desk.files.some(({ choose }) => choose);
      pressed.undo += ((offered ? 1 : 0) - pressed.undo) * (1 - Math.exp(-dt * 12));
      pressed.welcome += ((hands.carrying ? 0.35 : 0) - pressed.welcome) * (1 - Math.exp(-dt * 8));
      const blown = hands.update(passed, air);
      const { open, awake, shown } = desk.update(dt, blown > WAKE, hands.held);
      signs.show(desk.inside, offered);
      // In a crowd only the file that matters keeps its name
      const crowded = desk.out > FEW;
      signs.point(hands.held < 0 ? story.focus : hands.held, crowded, passed);

      air.time += dt;
      air.count = awake;
      air.density = 0.45 * values.air;
      air.gravity = 10 * values.gravity;
      air.wind = d.vec3f(-values.wind, 0.25, -values.wind * 0.6);
      audio.on = values.sound;
      audio.blow(blown / GUST.most);
      fleet.air.write(air);
      // The first frame draws one folded away, so that its buffers are bound before one opens
      nylon.show(first ? 1 : shown);

      sky.bake(frame.encoder);
      const compute = frame.encoder.beginComputePass();
      if (first) sim.warm(compute);
      for (let k = steps.update(dt) + (first ? 1 : 0); k > 0; k--) sim.step(compute, awake, open);
      sim.prepare(compute, awake);
      seeds.update(compute, view.goal.target, dt);
      compute.end();
      bodies.capture(frame);

      shade.pass.record(frame);
      scene.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
      story.point();
      if (!view.projectAt([BIN.x, -0.4, BIN.z + BIN.foot], foot)) foot[1] = -1;
      overlay.update(story.cursor, foot, crowded, passed);
      overlay.record(frame);
      first = false;
    },
  };
}
