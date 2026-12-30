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
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { createDuvet } from './duvet.ts';
import { STEP } from './fabric.ts';
import { graspsOf, gripsOf } from './grips.ts';
import { WIDTH } from './layout.ts';
import { createNoodles } from './noodles.ts';
import { createNumerals } from './numerals.ts';
import { createPage } from './page.ts';
import { createPlayer } from './player.ts';
import { createQuilt } from './quilt.ts';
import { createRoom, throughWindow } from './room.ts';
import { createSense } from './sense.ts';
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
const SPANS = 2.6;
/** Metres from the camera to the bed on a wide screen. */
const NEAREST = 4.65;
/** Steps the duvet has fallen towards the sleeper when the first frame shows. */
const SETTLING = 42;
/** Snoozes until the morning starts over at seven. */
const MORNING = 24;
/** The most steps of the duvet a frame takes. */
const STEPS = 5;
/** Seconds from a stroke's start over which the fingers close on the fabric. */
const CLOSE = 0.12;
/** What the camera looks at, and on the caught face, on wide and tall screens. */
const TARGET = [0, 0.6, 0] as const;
const CLOSE_UP = {
  near: 0.36,
  tallNear: 0.3,
  wide: [0, 0.78, -0.4],
  tall: [0, 0.75, -0.2],
} as const;
/** How much farther away the camera steps from the flying duvet. */
const STEPS_BACK = 0.14;
/** The duvet before its first report. */
const COVERED = { cover: 1, wide: WIDTH, behind: 0 };

const Touch = d.struct({
  at: d.vec2f,
  /** Height over width of the picture. */
  aspect: d.f32,
  shown: d.f32,
  press: d.f32,
});

/** Snoozes over which the sun moves on; later, it would leave the bed. */
const SUNRISE = 12;

/** How the light moves on with every snooze: the sun's height and turn, and its colour. */
const sunAt = (late: number) => {
  const warm = Math.min(1, late / SUNRISE);
  const high = 0.5 + warm * 0.2;
  const round = -1.2 + warm * 0.3;
  return {
    direction: [
      Math.cos(high) * Math.sin(round),
      Math.sin(high),
      Math.cos(high) * Math.cos(round),
    ] as const,
    color: [1, 0.66 + warm * 0.2, 0.36 + warm * 0.36] as const,
  };
};

/** Metres from the camera to the bed, so that the bed fits across the screen. */
const distanceOf = ({ width, height }: { width: number; height: number }) =>
  Math.max(NEAREST, (SPANS / 2 / Math.tan(FOV / 2) / width) * height);

/** How far down it looks: a tall screen has the room to see the bed from above. */
const pitchOf = ({ width, height }: { width: number; height: number }) =>
  height > width ? 0.68 : 0.42;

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
    target: [...TARGET],
    distance: distanceOf(surface),
    yaw: 0,
    pitch: pitchOf(surface),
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
      sunIntensity: 2.7,
      skyTop: [0.6, 0.56, 0.78],
      skyBottom: [0.72, 0.5, 0.44],
      skyIntensity: 1,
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
  const room = createRoom(root, pool, numerals);
  const moving = [...quilt.drawings, ...sleeper.renderers, noodles.drawing];
  scene.add(...moving, ...room.drawings);
  prepass.add(...moving, ...room.drawings);
  light.shadow.add(...moving, ...room.casters);

  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.5 } });
  const touch = root.createUniform(Touch);
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    tone: tone.neutral,
    settings: { exposure: 1, glowIntensity: 0.1, vignette: 0.22 },
    grade: (color, uv) => {
      'use gpu';
      const off = (uv - touch.$.at) * d.vec2f(1 / touch.$.aspect, 1);
      const radius = (0.045 - touch.$.press * 0.008) * std.min(1, 1 / std.sqrt(touch.$.aspect));
      const far = std.length(off) - radius;
      const disc = std.smoothstep(0.0018, -0.0018, far) * 0.42;
      const rim = std.smoothstep(0.0022, 0.0006, std.abs(far)) * 0.9;
      return std.mix(color, d.vec3f(1), std.max(disc, rim) * touch.$.shown);
    },
  });
  const sense = createSense(root, duvet);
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

  const audio = root.add(createAudio());
  const sim = clock.fixedStep({ step: STEP, maxSteps: STEPS });
  const story = createStory((cue) => audio.cue(cue));
  const player = createPlayer({ view, story, audio, sense });
  let laid = false;
  /** The distance the story last asked for, and how far a player has zoomed from it. */
  let asked = view.goal.distance;
  let zoom = 1;
  let wasTall = surface.height > surface.width;
  /** How far the touch dot shows, from 0 to 1. */
  let dot = 0;
  /** The hour the light has reached, in snoozes. */
  let hour = 0;

  const copyBody = () => ({
    middle: d.vec4f(sleeper.shape.middle),
    axis: d.vec4f(sleeper.shape.axis),
    limbs: sleeper.shape.limbs.map(({ a, b }) => ({ a: d.vec4f(a), b: d.vec4f(b) })),
  });
  let before = copyBody();
  let seconds = 0;
  let pulled = 0;

  return {
    view,
    settings,
    pointing: player.pointing,

    frame(frame: Frame) {
      // A slow frame slows the story down with the duvet
      const dt = Math.min(frame.dt, STEP * STEPS);
      seconds += dt;
      view.update(dt);
      player.update(dt);
      const { holding, pull, ray } = player.now;
      story.update(dt, pull, values.grip, sense.latest ?? COVERED);
      const { now } = story;
      const tall = surface.height > surface.width;
      // Whoever plays may zoom, on top of where the story has the camera
      zoom *= view.goal.distance / asked;
      const close = tall ? now.closer : now.close;
      const away =
        (1 + now.back * STEPS_BACK) *
        (1 - close * (tall ? CLOSE_UP.tallNear : CLOSE_UP.near)) *
        zoom;
      const [nearest, farthest] = view.distanceRange;
      asked = Math.min(farthest, Math.max(nearest, distanceOf(surface) * away));
      view.goal.distance = asked;
      for (const [k, to] of (tall ? CLOSE_UP.tall : CLOSE_UP.wide).entries()) {
        view.goal.target[k] = TARGET[k] + (to - TARGET[k]) * close;
      }
      if (tall !== wasTall) view.goal.pitch = pitchOf(surface);
      wasTall = tall;
      sleeper.pose(now.pose);
      const morning = now.snoozes % MORNING;
      const minutes = morning * 5;
      sleeper.face.write({
        ...now.face,
        gaze: d.vec2f(...now.face.gaze),
        lids: d.vec2f(...now.face.lids),
        time: d.vec2f(((7 + minutes / 60) / 12) * Math.PI * 2, (minutes / 60) * Math.PI * 2),
      });
      hour += (morning + values.late - hour) * clock.ease(dt, 1.6);
      const sun = sunAt(hour);
      light.settings.patch({ sunDirection: sun.direction, sunColor: sun.color });
      light.shadow.aim(sun.direction);
      numerals.update(dt, minutes, now.shake, seconds);
      page.record(frame, morning);
      quilt.pressed.write(d.vec4f(...now.pressed, now.lit, 0));

      const grip = now.flying ? 1 : holding === undefined ? 0 : Math.min(1, holding / CLOSE);
      duvet.ray.write({
        origin: ray.origin,
        picks: player.now.starts ? 1 : 0,
        stroke: player.now.stroke,
        direction: ray.direction,
        flies: now.flying ? 1 : 0,
        carry: [0, now.carry[0] * dt, now.carry[1] * dt],
      });
      duvet.billow.write(d.vec4f(now.toss, now.wave, now.through, 0));
      duvet.hands.write(gripsOf(now, grip));
      noodles.grasps.write(graspsOf(now, sleeper.joints));
      noodles.update(sleeper, now, seconds, tall ? 0.72 : 1);

      const speed = dt > 0 ? Math.abs((pull ?? 0) - pulled) / dt : 0;
      pulled = pull ?? 0;
      audio.follow(
        values.sound,
        now.ringing > 0,
        now.snores > 0.5,
        now.exposed ? 0 : 1,
        now.flying ? 3 : speed,
      );

      const steps = laid ? sim.update(dt) : 1;
      const compute = frame.encoder.beginComputePass();
      if (!laid) {
        before = copyBody();
        duvet.bodies.write([before, before]);
        numerals.bake(compute);
        duvet.lay(compute);
        // Runs the kernels a stroke needs once, so that a later one creates nothing
        duvet.follow(compute, true);
      }
      if (holding !== undefined || now.flying) duvet.follow(compute, player.now.starts);
      player.picked();
      if (steps > 0) {
        const after = copyBody();
        duvet.bodies.write([before, after]);
        before = after;
        duvet.step(compute, steps, laid ? 0 : SETTLING);
        laid = true;
      }
      quilt.prepare(compute);
      noodles.prepare(compute);
      sense.prepare(compute);
      compute.end();
      sense.reader.capture(frame);

      light.shadow.record(frame);
      prepass.record(frame);
      occlusion.record(frame);
      scene.record(frame);
      glow.record(frame);
      const pressing = player.now.touches ? 1 : 0;
      dot += (pressing - dot) * clock.ease(dt, 26);
      touch.write({
        at: player.now.finger,
        aspect: surface.height / surface.width,
        shown: dot,
        press: pressing,
      });
      final.record(frame, surface.view(frame));
    },
  };
}
