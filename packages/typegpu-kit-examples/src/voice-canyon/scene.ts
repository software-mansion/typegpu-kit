import {
  bloom,
  cameras,
  clock,
  finish,
  passes,
  targets,
  text,
  tone,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d } from 'typegpu';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { createBlock, gridIndices } from './block.ts';
import { BOTTOM, createChat, pastAt, SLIDE } from './chat.ts';
import { createCloud } from './cloud.ts';
import { ANSWER, FLAT, riverAt, SPRING, xAt } from './layout.ts';
import { createDrop } from './drop.ts';
import { createHands } from './hands.ts';
import { createLight } from './light.ts';
import { createRelief } from './relief.ts';
import { createRiver } from './river.ts';
import { createRock } from './rock.ts';
import { cloudAt, createShow, shotAt, smooth, type Show } from './show.ts';
import { createSpray, TRIES } from './spray.ts';
import { createThread } from './thread.ts';
import { loudnessAt, stamp } from './voice.ts';
import { createWater, STEP } from './water.ts';

const HDR = 'rgba16float';
const DEPTH = 'depth24plus';
const SAMPLES = 4;
const RUSH = { em: 0.58, align: 'center', color: d.vec4f(1, 0.97, 0.9, 1) } as const;
/** Water steps a frame at most: a slower device tells the whole story slower. */
const STEPS = 16;
const FOV = 0.42;
/** Half the width of the chat seen straight on, at least, and half its height on a wide screen. */
const FLAT_HALF = { x: 5.35, z: 4.22 };
/** The highest fall, which holds the rainbow. */
const FALL = { x: xAt(0.765), y: riverAt(xAt(0.79)).bed, z: riverAt(xAt(0.77)).middle };

/** How fast the ground drinks: at once under a flat message, and by degrees as one folds. */
const thirstOf = ({ phase, since }: Show) =>
  phase === 'flat' ? 14 : phase === 'folding' ? 1 + 60 * Math.min(since, 1) ** 2 : 0.015;

/** `by` in front of `point`, towards the eye. */
const before = (
  [x, y, z]: readonly [number, number, number],
  { yaw, pitch }: { readonly yaw: number; readonly pitch: number },
  by: number,
): readonly [number, number, number] => [
  x + Math.sin(yaw) * Math.cos(pitch) * by,
  y + Math.sin(pitch) * by,
  z + Math.cos(yaw) * Math.cos(pitch) * by,
];

export interface SceneOptions {
  /** The font of the chat. */
  readonly font: Baked;
}

/**
 * A voice message whose waveform is a canyon. The playhead is a storm cloud, and the water it
 * rains runs through what was said, down to the one word that was asked for.
 */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const values = { speed: 1, rain: 1, sun: 33, sound: true };
  const show = createShow();
  const sim = clock.fixedStep({ step: STEP, maxSteps: STEPS });

  const screen = targets.create(root, surface, {
    color: { format: HDR, samples: SAMPLES, transient: true },
    depth: { format: DEPTH, samples: SAMPLES, transient: true },
    hdr: { format: HDR, sampled: true },
  });
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 0, 0],
    distance: 30,
    pitch: Math.PI / 2 - 1e-3,
    pitchRange: [0.1, Math.PI / 2 - 1e-3],
    fov: FOV,
    near: 1,
    far: 200,
    damping: Infinity,
  });

  const relief = createRelief(root);
  const water = createWater(root, relief);
  const light = createLight(root, relief);
  const rock = createRock(root, relief);
  const grid = gridIndices(root);
  const block = createBlock(root, { relief, rock, light, water, grid });
  const river = createRiver(root, { rock, light, water, block, grid });
  const chat = createChat(root, { light, rock });
  const thread = createThread(root, text.font(root, options.font), light);
  const cloud = createCloud(root, { light, block });

  const drop = createDrop(root);
  const puffs = clock.fixedStep({ step: 1 / 60 });
  const spray = createSpray(root, { step: puffs.step, water, light, rock });

  const scene = passes.create(root, {
    color: screen.color,
    resolve: screen.hdr,
    depth: screen.depth,
    camera: view,
  });
  scene.add(
    block.top,
    block.side,
    river.surface,
    chat.sheet,
    spray.system.drawing,
    spray.bow,
    cloud.rain,
    cloud.body,
    drop.body,
    thread.words,
  );
  const glow = bloom.create(root, {
    source: screen.hdr,
    settings: { threshold: 1.1, knee: 0.4 },
  });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    tone: tone.neutral,
    settings: { vignette: 0, glowIntensity: 0.14 },
  });
  await root.compile();

  let baked = false;
  let casting = true;
  let lit = values.sun;
  let late = false;
  let head = 0;
  let loudest = 0;
  let answered = 0;
  let next = 0;
  let lean = 0;
  let flash = 0;
  /** How much of the storm there is. */
  let grown = 0;
  let splash = 0;
  /** How much of the 2× flood runs, and a shake as it starts, and as the rock rises. */
  let hurry = 0;
  /** Seconds since the reply landed. */
  let ring = 9;
  let jolt = 0;
  let started = 0;

  const audio = createAudio();
  root.add(audio);

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      speed: { label: 'how fast she talks', min: 0.4, max: 2, step: 0.1 },
      rain: { min: 0, max: 3, step: 0.1 },
      sun: { label: 'sun height (°)', min: 14, max: 70, step: 1 },
      sound: {},
    },
    write() {
      audio.set(values.sound);
      if (values.sun !== lit) casting = true;
      lit = values.sun;
    },
  };

  const pointing = createHands({
    view,
    surface,
    show,
    audio,
    stormy: () => grown > 0.5,
    strike() {
      flash = 1;
      audio.thunder();
    },
  });

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, STEPS * STEP);
      show.update(dt, { speed: values.speed });
      const open = show.open;

      // The camera, over the flat chat or over the canyon
      const aspect = surface.width / surface.height;
      const flatHalf = Math.max(FLAT_HALF.x, FLAT_HALF.z * aspect);
      const flatTall = flatHalf / aspect;
      const shot = shotAt(show, aspect, flatHalf, BOTTOM - flatTall);
      Object.assign(view.goal, {
        yaw: shot.yaw,
        pitch: shot.pitch,
        distance: shot.halfWidth / (Math.tan(FOV / 2) * aspect),
      });
      jolt *= Math.exp(-dt * 5);
      const shake =
        jolt + (show.rising && show.phase === 'playing' ? 0.45 * open * (1 - open) * 4 : 0);
      const [tx, ty, tz] = shot.target;
      view.goal.target = [
        tx + Math.sin(frame.time * 71) * 0.045 * shake,
        ty + Math.sin(frame.time * 93 + 1) * 0.06 * shake,
        tz,
      ];
      view.update(dt);

      // Light turns from the flat white of a screen to a low sun
      const height = (values.sun * Math.PI) / 180;

      // The cloud, its weather, and the drop that is the reply
      const at = cloudAt(show.share, frame.time);
      const pace = (at[0] - head) / Math.max(dt, 1e-3);
      head = at[0];
      lean += (Math.max(Math.min(pace * 0.16, 0.55), -0.55) - lean) * (1 - Math.exp(-dt * 5));
      const loud = loudnessAt(show.share);
      flash *= Math.exp(-dt * 11);
      if (show.playing && loud > 0.84 && loudest <= 0.84) {
        flash = 1;
        audio.thunder();
      }
      loudest = loud;
      const weather = show.weather();
      const fast = show.speed > 1 && show.playing ? 1 : 0;
      if (fast > 0 && hurry < 0.02) jolt = 1;
      hurry += (fast - hurry) * (1 - Math.exp(-dt * 6));
      if (hurry < 1e-3) hurry = 0;
      grown = smooth((show.opened - 0.8) / 0.55) * (1 - smooth(show.settled / 0.43));
      cloud.storm.write({
        at: d.vec3f(at[0], at[1] * open, at[2]),
        grown,
        rain: Math.min(weather.rain * values.rain * 5, 1),
        flash,
        time: frame.time,
        lean,
      });
      const azimuth = 0.42;
      const bolt = 1 + flash * 0.7;
      light.sun.write({
        direction: d.vec3f(
          Math.cos(azimuth) * Math.cos(height),
          Math.sin(height),
          Math.sin(azimuth) * Math.cos(height),
        ),
        color: d.vec3f(1.95, 1.33, 0.8).mul(bolt),
        sky: d.vec3f(0.17, 0.2, 0.36).mul(1 + flash * 1.6),
        bounce: d.vec3f(0.2, 0.075, 0.04),
        cloud: d.vec4f(at[0], at[1] * open, at[2], 0.72 * grown),
        steps: show.rising ? 56 : 240,
        desert: smooth(open * 1.3),
      });
      if (show.landed) {
        splash = 0.05;
        ring = 0;
        audio.drop();
      }
      audio.hear({
        share: show.share,
        // A cloud held still holds her breath
        speaking: show.held ? Math.abs(pace) > 0.2 : show.playing,
        fast: show.speed > 1,
        water: Math.min((weather.spring * open) / 2, 1),
        rain: Math.min(weather.rain * values.rain * 4, 1) * grown,
        rumble: show.rising ? 1 : 0,
      });
      const spring = riverAt(SPRING.x);
      if (show.starts !== started) {
        started = show.starts;
        water.clear(frame.encoder);
        splash = 0;
        ring = 9;
      }
      water.weather.write({
        rainAt: d.vec2f(at[0] - lean * 0.4, at[2]),
        rain: weather.rain * values.rain * grown,
        springAt: d.vec2f(SPRING.x, spring.middle),
        spring: weather.spring * open,
        dropAt: d.vec2f(ANSWER.x, ANSWER.z),
        drop: splash * 110,
        gravity: 14 + 8 * hurry,
        white: weather.surge,
        thirst: thirstOf(show),
        time: frame.time,
        dt,
      });
      splash = Math.max(splash - dt, 0);
      ring += dt;

      block.look.write({
        time: frame.time,
        playing: show.playing ? 1 : 0,
        pressed: d.vec2f(show.pressed[0], show.pressed[1]),
        ring: d.vec3f(ANSWER.x, ANSWER.z, ring),
      });

      const front = (x: number) => FLAT + (riverAt(x).lip + 0.27 - FLAT) * open;
      answered += ((show.answered ? 1 : 0) - answered) * (1 - Math.exp(-dt * 12));
      next += ((show.recording ? 1 : 0) - next) * (1 - Math.exp(-dt * 12));
      // While she talks the question waits above the storm, and comes back for its answer
      const slide = SLIDE + 1.7 * (1 - show.calm);
      // Tall views look along the block, away from the question: it follows the view
      const aside = aspect < 1 ? (shot.target[0] - Math.tan(shot.yaw) * 7.4 - 2.45) * show.tilt : 0;
      chat.page.write({
        half: flatHalf,
        top: BOTTOM - 2 * flatTall,
        slide: slide * open,
        past: pastAt(BOTTOM - 2 * flatTall),
        reply: answered,
        time: frame.time,
        next: aspect < 1 ? 0.7 : -0.7,
        aside,
        recording: next,
      });
      thread.line('status', show.recording ? 'recording audio…' : 'online', {
        em: 0.23,
        color: d.vec4f(0.33, 0.17, 0.11, 1),
      });
      thread.line('rush', show.speed > 1 ? '2x' : '1x', RUSH);
      thread.line('chip', show.speed > 1 ? '2x' : '1x', {
        em: 0.25,
        align: 'center',
        color: d.vec4f(1, 0.97, 0.9, 1),
      });
      thread.line('length', stamp(1), {
        em: 0.27,
        align: 'right',
        color: d.vec4f(0.25, 0.1, 0.06, 1),
      });
      thread.line('timer', stamp(show.share), {
        em: 0.34,
        align: 'center',
        color: d.vec4f(1, 0.97, 0.9, 1),
      });
      spray.air.write({
        time: frame.time % 61,
        amount: open,
        tries: TRIES * dt,
        surge: weather.surge,
        bowAt: d.vec3f(FALL.x + 0.95, FALL.y, FALL.z + 0.1),
        bow: smooth((show.share - 0.82) / 0.12) * smooth(open * 4 - 3),
      });

      const fallen = drop.fall(show.reply);
      thread.write({
        half: flatHalf,
        top: BOTTOM - 2 * flatTall,
        open,
        end: show.risen.at(-1)!,
        share: show.share,
        next: aspect < 1 ? 0.7 : -0.7,
        recording: next,
        front,
        timer: before([at[0], at[1] * open, at[2]], shot, 1.1),
        timerShown: grown ** 4 * (1 - smooth(show.settled / 0.2)),
        tapped: show.pressed[1]!,
        slide,
        aside,
        changed: show.changed,
        arrived: show.arrived,
        reply: answered,
        drop: fallen,
      });

      const compute = frame.encoder.beginComputePass();
      if (!baked) rock.bake(compute);
      if (!baked || show.rising) {
        relief.raise(compute, show.risen);
        casting = true;
      }
      baked = true;
      water.step(compute, sim.update(dt));
      spray.record(compute);
      spray.system.spawn(compute, frame);
      for (let steps = puffs.update(dt); steps > 0; steps--) spray.system.step(compute);
      spray.system.compact(compute, puffs.ahead);
      // While the rock moves, its shadows follow on every other frame
      late = show.rising && !late;
      if (casting && !late) {
        light.cast(compute);
        casting = false;
      }
      compute.end();

      scene.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
