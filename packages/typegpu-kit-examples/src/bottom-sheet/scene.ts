import {
  ao,
  cameras,
  clock,
  finish,
  lighting,
  passes,
  shading,
  targets,
  text,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAudio, type Sound } from './audio.ts';
import { createCloth, MOST_STEPS, STEP, type PoseInput } from './cloth.ts';
import { createDirector } from './director.ts';
import { createGhost } from './ghost.ts';
import { RAIL, stageOf, type Vec3 } from './layout.ts';
import { createLinen } from './linen.ts';
import { createPuck } from './puck.ts';
import { createStage } from './stage.ts';
import { createEmbroidery, createPage } from './stitches.ts';

export interface SceneOptions {
  /** The font of the app and of the embroidery, as `text.font` takes it. */
  readonly font: Baked;
}

/** The page is drawn once for the tallest picture, in units. */
const TALLEST = 9;
const FOV = 0.42;
/** The farthest the view turns to a side, in radians. */
const WIDEST = 0.9;
/** Runs of the most steps that settle the sheet before the first picture. */
const SETTLES = 18;
/** Seconds after the last touch for which the story sounds. */
const LISTENS = 30;
/** How much of a lamp shows through the sheet by day, and the seconds between two going on. */
const DIM = 0.12;
const BETWEEN = 0.45;
/** A bright morning from the upper left. */
const LIGHT = {
  sunDirection: [-0.5, 0.72, 0.95] as Vec3,
  sunColor: [1, 0.9, 0.76] as Vec3,
  sunIntensity: 1.12,
  skyTop: [0.6, 0.72, 1] as Vec3,
  skyBottom: [0.62, 0.42, 0.5] as Vec3,
  skyIntensity: 0.4,
  skyReflection: 0.3,
};

/**
 * The bottom sheet of a phone is a bed sheet, and there is a ghost under it. Pull the sheet past
 * where a sheet should stop.
 */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const values = { starch: 0.7, story: true, sound: true };
  let stage = stageOf(surface);

  const screen = targets.create(root, surface, {
    scene: { format: 'rgba16float', samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
    hdr: { format: 'rgba16float', sampled: true },
  });
  const early = targets.create(root, surface, {
    depth: { format: 'depth32float', scale: 0.5, sampled: true },
  });
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, stage.height / 2, 0],
    distance: 20,
    yaw: 0,
    pitch: 0.1,
    fov: FOV,
    near: 1,
    far: 200,
    pitchRange: [-0.1, 0.7],
    distanceRange: [8, 80],
  });
  const occlusion = ao.create(root, {
    camera: view,
    depth: early.depth,
    settings: { radius: 0.7, power: 1.8 },
  });
  const light = lighting.create(root, {
    settings: LIGHT,
    shading: { sunShadow: shading.softSun(0.05) },
    shadow: { size: 3072, extent: 17, reach: 34 },
  });
  const font = text.font(root, options.font);
  const embroidery = createEmbroidery(root, font);
  const page = createPage(root, font, TALLEST);
  const plan = { camera: view, label: 'scene' };
  const prepass = passes.create(root, { ...plan, depth: early.depth, label: 'prepass' });
  const scene = passes
    .create(root, {
      ...plan,
      color: screen.scene,
      depth: screen.depth,
      resolve: screen.hdr,
      shared: [occlusion, embroidery.thread, page.ink],
    })
    .pipe(light.inject());

  const cloth = createCloth(root, {
    place: { ground: stage.ground, top: stage.top },
    starch: values.starch,
  });
  const app = createStage(root, { cloth, page, tallest: TALLEST });
  const linen = createLinen(root, { cloth, embroidery });
  const puck = createPuck(root);

  scene.add(app.renderer, linen.drawing, puck.drawing);
  prepass.add(app.renderer, linen.drawing);
  light.shadow.add(app.renderer, linen.drawing);

  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    settings: { exposure: 1, vignette: 0.22 },
  });
  await root.compile();

  const audio = createAudio();
  const ghost = createGhost(
    () => stage,
    (sound) => hear(sound),
  );
  /** Plays a sound while the reader is about, and the story for a while after. */
  const hear = (sound: Sound) => {
    if (director.alone < LISTENS) audio.play(sound);
  };
  let guests = 2;
  /** How far the guest count is swollen, as it counts. */
  const pop = clock.spring({ stiffness: 260, damping: 11 });

  /** How brightly the house's windows shine through the sheet, more as a guest settles in. */
  const lamps = [0, 1].map(() => clock.spring({ value: DIM, stiffness: 60, damping: 7 }));
  /** How far the page is dimmed behind the sheet, from 0 to 1. */
  let scrim = 0;
  /** Seconds since the third guest came. */
  let lit = 0;

  /** A finger's ray waiting to take hold of the sheet. */
  let taking: { origin: number[]; direction: number[] } | undefined;
  const seen = { origin: [0, 0, 0], direction: [0, 0, 0] };
  const eyeRay = (at: Vec3) => {
    const spot = [0, 0, 0];
    view.projectAt(at, spot);
    view.rayAt(spot[0], spot[1], seen);
    return seen;
  };
  const take = (ray: typeof seen) => {
    taking = { origin: [...ray.origin], direction: [...ray.direction] };
  };

  const director = createDirector({
    ghost,
    press(at) {
      take(eyeRay(at));
      ghost.press(at);
    },
    guests(count) {
      if (count === guests) return;
      guests = count;
      pop.velocity = 9;
      lit = 0;
      hear('count');
    },
  });

  /** Where a point of the picture meets the plane the sheet hangs in. */
  const reach = (x: number, y: number): Vec3 => {
    view.rayAt(x, y, seen);
    const { origin, direction } = seen;
    const z = RAIL.z + 0.3;
    const far = (z - origin[2]) / Math.min(direction[2], -1e-3);
    return [origin[0] + direction[0] * far, origin[1] + direction[1] * far, z];
  };
  let touching = false;
  const pointing = {
    move(x, y) {
      director.hover(reach(x, y));
    },
    leave() {
      director.hover(undefined);
    },
    press(x, y) {
      audio.wake();
      director.interrupt();
      director.tap(reach(x, y));
    },
    drag(x, y, start) {
      const at = reach(x, y);
      if (start) {
        audio.wake();
        director.interrupt();
        touching = ghost.covers(at);
      }
      // A finger beside the sheet only shows itself
      if (!touching) return director.hover(at);
      if (start) {
        view.rayAt(x, y, seen);
        take(seen);
        ghost.press(at);
      }
      ghost.drag(at);
    },
    end() {
      if (touching) ghost.release();
      else director.hover(undefined);
      touching = false;
    },
  } satisfies Pointing;

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      starch: { min: 0, max: 1, step: 0.05 },
      story: { label: 'play by itself' },
      sound: {},
    },
    write(key) {
      if (key === 'starch') cloth.setStarch(values.starch);
      if (key === 'sound') audio.volume(values.sound ? 0.7 : 0);
    },
  };

  const sim = clock.fixedStep({ step: STEP, maxSteps: MOST_STEPS, steady: true });
  let last: PoseInput | undefined;
  let fitted = 0;

  /** Frames the phone for the surface's proportions. */
  const fit = () => {
    const aspect = surface.width / Math.max(surface.height, 1);
    if (aspect === fitted) return;
    fitted = aspect;
    stage = stageOf(surface);
    app.fit(stage);
    view.goal.target = [0, stage.height / 2 - 0.1, 0];
    view.goal.distance = stage.height / 2 / Math.tan(FOV / 2) + 0.6;
    view.jump();
    light.shadow.follow([0, stage.height / 2, 0]);
    light.shadow.setExtent(Math.max(17, stage.height * 1.3), 34);
  };
  fit();

  return {
    view,
    settings,
    pointing,
    destroy: audio.destroy,

    frame(frame: Frame) {
      fit();
      // However far it is turned, the phone comes back to face the reader
      view.goal.yaw = Math.min(Math.max(view.goal.yaw, -WIDEST), WIDEST);
      view.goal.yaw *= Math.exp(-frame.dt * 0.35);
      view.update(frame.dt);
      let steps = sim.update(frame.dt);
      director.update(steps * STEP, touching, values.story);

      const compute = frame.encoder.beginComputePass();
      if (!last) {
        last = ghost.pose();
        cloth.lay(compute, last);
        // Hangs a moment, so that the picture opens on a sheet at rest
        const still = Array.from({ length: MOST_STEPS + 1 }, () => last!);
        for (let i = 0; i < SETTLES; i++) cloth.step(compute, still);
        steps = 0;
      }
      if (taking) cloth.grab(compute, taking.origin, taking.direction);
      taking = undefined;
      if (steps > 0) {
        const between = [last];
        for (let i = 0; i < steps; i++) {
          ghost.advance(STEP);
          between.push(ghost.pose());
        }
        last = between[steps];
        cloth.step(compute, between);
      }
      compute.end();
      audio.move(director.alone < LISTENS ? ghost.quick : 0);

      const dt = Math.min(frame.dt, 1 / 30);
      lit += dt;
      // Rises with the sheet, and is gone at once when the ghost is out
      scrim += (ghost.pulled - scrim) * clock.ease(dt, ghost.mode === 'sheet' ? 12 : 22);
      app.write(pop.step(0, dt), scrim);
      for (const [k, lamp] of lamps.entries()) {
        lamp.step(guests > 2 && lit > k * BETWEEN ? 1 : DIM, dt);
      }
      linen.write(ghost.look, ghost.full, [lamps[0].value, lamps[1].value]);
      puck.write(director.puck.at, director.puck.shown, director.puck.pressed);
      embroidery.record(frame);
      page.record(frame, guests);

      light.shadow.record(frame);
      prepass.record(frame);
      occlusion.record(frame);
      scene.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
