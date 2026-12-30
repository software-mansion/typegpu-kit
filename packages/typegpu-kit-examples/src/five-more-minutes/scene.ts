import {
  ao,
  bloom,
  cameras,
  clock,
  finish,
  lighting,
  meshPool,
  passes,
  shading,
  targets,
  tone,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d, std } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createDuvet, STEP } from './duvet.ts';
import { createGhost } from './ghost.ts';
import { LENGTH, PATCHES, SPACING, WIDTH } from './layout.ts';
import { createNoodles } from './noodles.ts';
import { createNumerals } from './numerals.ts';
import { createPage } from './page.ts';
import { createQuilt, particleAt, vertexAt } from './quilt.ts';
import { createRoom, throughWindow } from './room.ts';
import { createSleeper } from './sleeper.ts';
import { createStory } from './story.ts';

export interface SceneOptions {
  /** The font of the words sewn on the duvet, as `text.font` takes it. */
  readonly font: Baked;
}

const SAMPLES = 4;
const HDR = 'rgba16float';
/** The vertical field of view in radians, and the metres across the view always holds. */
const FOV = 0.56;
const HOLDS = 2.75;
/** Steps the duvet takes to come to rest on the sleeper before the first frame shows. */
const SETTLING = 130;
/** Seconds without a pointer until the touch dot comes back. */
const PATIENCE = 5;
/** Seconds from a stroke's start over which the fingers close on the fabric. */
const CLOSE = 0.12;

/** The hem's middle of each hand, in metres on the fabric. */
const GRASPS = [WIDTH / 2 - 0.3, WIDTH / 2 + 0.3].map((x) => ({
  particle: particleAt(x, SPACING * 2),
  vertex: vertexAt(x, SPACING * 0.5),
}));
/** Where the sleeper's feet spread the duvet to: points on the fabric, and in the world. */
const SPREADS = [-1, 1].flatMap((side) => [
  { particle: particleAt(side < 0 ? 0 : WIDTH, LENGTH), goal: [side * 1.2, 0.05, 1.5] as const },
  {
    particle: particleAt(side < 0 ? 0 : WIDTH, LENGTH * 0.42),
    goal: [side * 1.2, 0.05, 0.25] as const,
  },
]);
const BUTTON = vertexAt(PATCHES.snooze.x, PATCHES.snooze.y);

const Dot = d.struct({
  at: d.vec2f,
  /** Height over width of the picture. */
  aspect: d.f32,
  shown: d.f32,
  press: d.f32,
});

/** How the light moves on with every snooze: the sun's height and turn, and its colour. */
const sunAt = (late: number) => {
  const high = 0.5 + late * 0.03;
  const round = -1.2 + late * 0.05;
  const warm = Math.min(1, late / 12);
  return {
    direction: [
      Math.cos(high) * Math.sin(round),
      Math.sin(high),
      Math.cos(high) * Math.cos(round),
    ] as const,
    color: [1, 0.66 + warm * 0.2, 0.36 + warm * 0.36] as const,
  };
};

type Triple = [number, number, number];

/**
 * An alarm app whose screen is a bed: pull the duvet off to stop the alarm, against a sleeper who
 * pulls back.
 */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const screen = targets.create(root, surface, {
    color: { format: HDR, samples: SAMPLES },
    depth: { format: 'depth24plus', samples: SAMPLES },
    hdr: { format: HDR, sampled: true },
  });
  const early = targets.create(root, surface, {
    depth: { format: 'depth32float', scale: 0.5, sampled: true },
  });
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 0.52, 0],
    distance: 5.3,
    yaw: 0,
    pitch: 0.48,
    fov: FOV,
    near: 0.3,
    far: 30,
    pitchRange: [0.15, 1.2],
    distanceRange: [2.5, 14],
  });
  const softened = shading.softSun(0.075, 28);
  const light = lighting.create(root, {
    shadow: { extent: 5.6, center: [0, 0.3, 0.2], size: 2048, reach: 6 },
    settings: {
      sunIntensity: 3.4,
      skyTop: [0.6, 0.56, 0.78],
      skyBottom: [0.72, 0.5, 0.44],
      skyIntensity: 0.8,
      skyReflection: 0.8,
      fogDensity: 0,
    },
    shading: {
      sunShadow: (point) => {
        'use gpu';
        const open = throughWindow(point.position);
        if (open <= 0) return d.f32(0);
        return softened(point) * open;
      },
    },
  });
  const prepass = passes.create(root, { depth: early.depth, camera: view, label: 'prepass' });
  const occlusion = ao.create(root, {
    camera: view,
    depth: early.depth,
    settings: { radius: 0.32, power: 1.6 },
  });
  const page = createPage(root, options.font);
  const scene = passes
    .create(root, {
      color: screen.color,
      resolve: screen.hdr,
      depth: screen.depth,
      camera: view,
      shared: [occlusion, page.ink],
    })
    .pipe(light.inject());

  const pool = meshPool.create(root);
  const numerals = createNumerals(root);
  const duvet = createDuvet(root);
  const quilt = createQuilt(root, duvet, page.ink);
  const sleeper = createSleeper(root, pool);
  const noodles = createNoodles(root, quilt);
  const room = createRoom(root, pool, numerals, page.ink);
  const moving = [...quilt.drawings, ...sleeper.renderers, noodles.drawing];
  scene.add(...moving, ...room.drawings);
  prepass.add(...moving, ...room.drawings);
  light.shadow.add(...moving, ...room.casters);

  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.1 } });
  const touch = root.createUniform(Dot);
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    tone: tone.neutral,
    settings: { exposure: 1, glowIntensity: 0.1, vignette: 0.22 },
    grade: (color, uv) => {
      'use gpu';
      const off = (uv - touch.$.at) * d.vec2f(1 / touch.$.aspect, 1);
      const radius = 0.036 - touch.$.press * 0.007;
      const far = std.length(off) - radius;
      const disc = std.smoothstep(0.0018, -0.0018, far) * 0.42;
      const rim = std.smoothstep(0.0022, 0.0006, std.abs(far)) * 0.9;
      return std.mix(color, d.vec3f(1), std.max(disc, rim) * touch.$.shown);
    },
  });
  await root.compile();

  const values = {
    /** How long the sleeper holds on. */
    grip: 1,
    /** Moves the morning on, in snoozes. */
    late: 0,
    sound: true,
  };
  const settings: Settings<typeof values> = {
    values,
    knobs: {
      grip: { label: 'sleeper grip', min: 0.3, max: 3, step: 0.1 },
      late: { label: 'how late', min: 0, max: 12, step: 1, live: true },
      sound: {},
    },
  };

  const sim = clock.fixedStep({ step: STEP });
  const story = createStory(() => {});
  let laid = false;
  const ghost = createGhost();
  let quiet = PATIENCE;
  /** Seconds since the pointer took hold, or undefined while it holds nothing. */
  let holding: number | undefined;
  let started = false;
  /** How far the touch dot shows, from 0 to 1. */
  let dot = 0;
  /** Where on the bed the stroke began and is now, along z. */
  let from = 0;
  let to = 0;
  /** The hour the light has reached, in snoozes. */
  let hour = 0;
  const ray = { origin: [0, 0, 0] as Triple, direction: [0, 0, -1] as Triple };
  const spot: Triple = [0, 0, 0];

  /** Where the pointer is on the picture, for the touch dot. */
  const finger = d.vec2f(0.5);
  const eye: Triple = [0, 0, 0];

  /** Points the ray at `x` and `y` on the picture and returns where it meets the bed, along z. */
  const reachOf = (x: number, y: number) => {
    finger.x = x;
    finger.y = y;
    view.rayAt(x, y, ray);
    const point = cameras.hitHeight(ray, 0.25, spot);
    return point === undefined ? to : Math.min(4, spot[2]);
  };

  const grab = () => {
    from = to;
    holding = 0;
    started = true;
  };

  /** Lets the touch dot pull while nobody else does. */
  const haunt = (dt: number) => {
    if (quiet < PATIENCE) {
      if (ghost.now.holds) {
        ghost.leave();
        holding = undefined;
      }
      return;
    }
    ghost.update(dt, story.now.ringing > 0, story.now.exposed);
    const { at, holds, starts } = ghost.now;
    if (!holds) {
      holding = undefined;
      return;
    }
    cameras.eyeOf(view.pose, eye);
    ray.origin = [...eye];
    const length = Math.hypot(at[0] - eye[0], at[1] - eye[1], at[2] - eye[2]);
    for (let k = 0; k < 3; k++) ray.direction[k] = (at[k] - eye[k]) / length;
    to = at[2];
    if (view.projectAt(at, spot)) {
      finger.x = spot[0];
      finger.y = spot[1];
    }
    if (starts) grab();
  };

  const pointing: Pointing = {
    move() {},
    drag(x, y, start) {
      quiet = 0;
      to = reachOf(x, y);
      if (start) {
        ghost.leave();
        grab();
      }
    },
    end() {
      holding = undefined;
    },
    press() {
      quiet = 0;
      story.tapStop();
    },
  };

  const settledBody = { middle: d.vec4f(), axis: d.vec4f(0, 1, 0, 0), limbs: sleeper.shape.limbs };
  const copyBody = () => ({
    middle: d.vec4f(sleeper.shape.middle),
    axis: d.vec4f(sleeper.shape.axis),
    limbs: sleeper.shape.limbs.map(({ a, b }) => ({ a: d.vec4f(a), b: d.vec4f(b) })),
  });
  let before: ReturnType<typeof copyBody> = settledBody;
  let seconds = 0;

  return {
    view,
    settings,
    pointing,

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 1 / 15);
      seconds += dt;
      quiet += dt;
      haunt(dt);
      if (holding !== undefined) holding += dt;
      const aspect = surface.width / surface.height;
      view.goal.distance = Math.max(5.3, HOLDS / 2 / Math.tan(FOV / 2) / aspect);
      view.update(dt);

      const pull = holding === undefined ? 0 : to - from;
      story.update(dt, pull, values.grip);
      const { now } = story;
      sleeper.pose(now.pose);
      sleeper.face.write({
        ...now.face,
        gaze: d.vec2f(...now.face.gaze),
        lids: d.vec2f(...now.face.lids),
        time: d.vec2f(((7 + (now.snoozes * 5) / 60) / 12) * Math.PI * 2, ((now.snoozes * 5) / 60) * Math.PI * 2),
      });
      hour += (now.snoozes + values.late - hour) * clock.ease(dt, 1.6);
      const sun = sunAt(hour);
      light.settings.patch({ sunDirection: sun.direction, sunColor: sun.color });
      light.shadow.aim(sun.direction);
      numerals.update(dt, (now.snoozes * 5) % 120, now.ringing, seconds);
      page.show(frame, now.snoozes);
      quilt.pressed.write(d.vec2f(...now.pressed));

      const grip = holding === undefined ? 0 : Math.min(1, holding / CLOSE);
      duvet.ray.write({
        origin: ray.origin,
        picks: started ? 1 : 0,
        direction: ray.direction,
        grip,
      });
      duvet.hands.write([
        { goal: [0, 0, 0], grip, particle: 0, pull: 3.4, fist: 0.22 },
        ...now.hands.map((hand, k) => ({
          goal: hand.target,
          grip: hand.on === 'hem' ? hand.grip : 0,
          particle: GRASPS[k].particle,
          pull: 6,
          fist: 0.13,
        })),
        ...SPREADS.map(({ particle, goal }) => ({
          goal,
          grip: now.spread * 0.7,
          particle,
          pull: 3,
          fist: 0.3,
        })),
      ]);
      const chest = sleeper.joints.shoulders;
      noodles.grasps.write(
        now.hands.map((hand, k) => ({
          free: [chest[k][0] * 1.25, chest[k][1] + 0.14, chest[k][2] + 0.24] as Triple,
          held: hand.held,
          along: [k === 0 ? 0.35 : -0.35, 0.8, 0.4] as Triple,
          vertex: hand.on === 'hem' ? GRASPS[k].vertex : BUTTON,
          back: [0, 0.4, -0.9] as Triple,
          curl: hand.curl,
        })),
      );
      noodles.update(
        sleeper,
        now.hands.map((hand) => hand.curl),
        seconds,
        now.hands.map((hand) => hand.slack),
      );

      const steps = laid ? sim.update(dt) : 1;
      const compute = frame.encoder.beginComputePass();
      if (!laid) {
        before = copyBody();
        duvet.bodies.write([before, before]);
        duvet.lay(compute);
      }
      if (holding !== undefined) duvet.follow(compute, started);
      started = false;
      if (steps > 0) {
        const after = copyBody();
        duvet.bodies.write([before, after]);
        before = after;
        duvet.step(compute, steps, laid ? 0 : SETTLING);
        laid = true;
      }
      quilt.skin(compute);
      noodles.settle(compute);
      compute.end();

      light.shadow.record(frame);
      prepass.record(frame);
      occlusion.record(frame);
      scene.record(frame);
      glow.record(frame);
      const pressing = holding === undefined ? 0 : 1;
      dot += (pressing - dot) * clock.ease(dt, 14);
      touch.write({
        at: finger,
        aspect: surface.height / surface.width,
        shown: dot,
        press: pressing,
      });
      final.record(frame, surface.view(frame));
    },
  };
}
