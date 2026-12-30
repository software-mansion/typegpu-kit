import { cameras, clock, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAim } from './aim.ts';
import { createAudio } from './audio.ts';
import { createBalls } from './balls.ts';
import { createCloth } from './cloth.ts';
import { CALLING, createDial } from './dial.ts';
import { createDisplay } from './display.ts';
import { createFabric } from './fabric.ts';
import { createFaces } from './faces.ts';
import { createFlock } from './flock.ts';
import { createGlyphs } from './glyphs.ts';
import { CALL, keyAt, KEYS, TALL, WIDE, type Layout } from './layout.ts';
import { createPlay } from './play.ts';
import type { Shot } from './shots.ts';
import { createShow } from './show.ts';
import { createSprings } from './springs.ts';
import { createStage, FOV } from './stage.ts';
import { createState, STEP } from './state.ts';
import { createToy } from './toy.ts';

/** Steps before the first frame, which push the waiting ball into its key. */
const WARM_UP = 600;
/** Quiet seconds after the last touch until the show, or its camera, begins again. */
const PATIENCE = 8;
/** The share of its strength that gravity keeps on the moon. */
const MOON = 0.22;
/** World units the whole toy needs across and up the picture, and how the camera looks at it. */
const FRAMING = {
  wide: { across: 15.4, up: 13.8, pitch: 0.9, yaw: 0, ahead: -1.4 },
  tall: { across: 9.5, up: 17.4, pitch: 1.0, yaw: 0, ahead: -0.65 },
} as const;

const layoutFor = ({ width, height }: { width: number; height: number }) =>
  width >= height * 0.95 ? WIDE : TALL;

/** A phone whose keys are trampolines: thirteen fabrics solved on the GPU, dialled by bouncing. */
export async function createScene(root: Scope, surface: Surface) {
  const state = createState(root);
  const cloth = createCloth(root, state);
  const balls = createBalls(root, state);
  const stage = createStage(root, surface);
  const glyphs = createGlyphs(root);
  const toy = createToy(root, state);
  const faces = createFaces(root, state);
  const display = createDisplay(root);
  const aiming = createAim(root);
  stage.add(
    toy.renderer,
    createFabric(root, { cloth, state, glyphs }),
    createSprings(root, { cloth, state }),
    faces.drawing,
  );
  stage.addFlat(display.drawing, aiming.drawing);
  stage.addTable();
  // Laid out before compiling, which then knows every mesh
  toy.arrange(layoutFor(surface));
  await root.compile();

  const audio = createAudio();
  const dial = createDial(audio);
  const flock = createFlock(root, state);
  const show = createShow(flock, dial);
  const play = createPlay(flock, dial);
  const { view } = stage;

  const values = {
    /** Pull of the fabric at rest, from slack to drum tight. */
    tautness: 0.35,
    /** Hops a flung ball makes before it settles. */
    hops: 6,
    /** Gravity, 1 for the toy's own. */
    gravity: 1,
    /** Speed of time. */
    speed: 1,
    sound: true,
  };
  const settings: Settings<typeof values> = {
    values,
    knobs: {
      tautness: { min: 0, max: 1, step: 0.01 },
      hops: { label: 'bounces', min: 1, max: 16, step: 1 },
      gravity: { min: 0.2, max: 1.6, step: 0.01 },
      speed: { min: 0.1, max: 1.5, step: 0.01 },
      sound: {},
    },
    write() {
      audio.enabled = values.sound;
    },
  };

  const sim = clock.fixedStep({ step: STEP });
  let layout: Layout | undefined;
  let ticks = 0;
  let time = 0;
  let playing = false;
  /** The camera's goal as last set here, which differs from the view's once somebody orbits. */
  let aimed: Shot | undefined;
  /** Seconds for which the camera is still in somebody's hands. */
  let orbited = 0;
  /** Seconds left for the camera to glide back into the show. */
  let settling = 0;

  /** The view of the whole toy that fits the picture. */
  const whole = ({ name, deck }: Layout): Shot => {
    const { across, up, pitch, yaw, ahead } = FRAMING[name];
    const reach = 2 * Math.tan(FOV / 2);
    const aspect = surface.width / surface.height;
    return {
      target: [deck.x, 0, deck.z + ahead],
      distance: Math.max(across / (reach * aspect), up / reach),
      pitch,
      yaw,
    };
  };

  const aim = (shot: Shot, dt: number, jump = false) => {
    const { goal } = view;
    const [x, y, z] = goal.target;
    const moved =
      aimed !== undefined &&
      Math.abs(goal.yaw - aimed.yaw) +
        Math.abs(goal.pitch - aimed.pitch) +
        Math.abs(goal.distance - aimed.distance) +
        Math.hypot(x - aimed.target[0], y - aimed.target[1], z - aimed.target[2]) >
        1e-3;
    if (moved) {
      // Somebody orbits, so the camera is theirs until they have left it alone for a while
      orbited = PATIENCE;
      const { yaw, pitch, distance } = goal;
      aimed = { target: [x, y, z], yaw, pitch, distance };
    }
    orbited -= dt;
    if (orbited > 0) {
      settling = 1;
      return;
    }
    const { target, yaw, pitch, distance } = shot;
    Object.assign(goal, { target: [...target], yaw, pitch, distance });
    aimed = shot;
    if (jump) view.jump();
  };

  /** Lays the keys out again when the picture turns from wide to tall or back. */
  const arrange = () => {
    const next = layoutFor(surface);
    if (next === layout) return;
    layout = next;
    cloth.lay(next);
    toy.arrange(next);
    display.arrange(next);
    balls.deck.write(d.vec4f(next.deck.x, next.deck.z, next.deck.w, next.deck.d));
    playing = false;
    play.stop();
    show.begin(next, ticks + WARM_UP, false);
    sim.reset();
    aimed = undefined;
    orbited = 0;
    aim(show.shot(next, whole(next), surface.width / surface.height, 38), 0, true);
    warming = WARM_UP;
  };
  let warming = 0;

  const ray = { origin: [0, 0, 0] as cameras.Out3, direction: [0, 0, 1] as cameras.Out3 };
  /** Where a pointer meets the keys' plane, and the viewer's eye. */
  const spot: [number, number, number] = [0, 0, 0];
  const seat: [number, number, number] = [0, 0, 0];
  const onKeys = (x: number, y: number) => {
    view.rayAt(x, y, ray);
    return cameras.hitHeight(ray, 0, spot, { grazing: 1e-3 }) !== undefined;
  };

  /** Where the finger came down in the picture, as the camera may move while it is held. */
  let began: readonly [x: number, y: number] = [0, 0];
  const touch = (x: number, y: number) => {
    audio.wake();
    began = [x, y];
    if (!layout || !onKeys(x, y) || keyAt(layout, spot[0], spot[2]) < 0) return;
    if (!playing) {
      playing = true;
      flock.clear();
      dial.clear();
    }
    play.press(layout, spot[0], spot[2], ticks);
  };

  const pointing: Pointing = {
    press(x, y) {
      // Hosts report a tap after the stroke that began it
      if (!play.holding) touch(x, y);
      play.end();
    },
    drag(x, y, start) {
      if (start) touch(x, y);
      else if (onKeys(...began)) {
        const from = [...spot] as const;
        if (onKeys(x, y)) play.move(spot[0], spot[2], from);
      }
    },
    end() {
      play.end();
    },
  };

  const pulses = new Float32Array(KEYS);
  /** What throws the fabrics this frame: the caller's voice on the call key, and everything at once. */
  const throwing = (now: Layout) => {
    pulses.fill(0);
    const { call, mouth } = dial;
    if (call === undefined) return;
    // Each ring runs through the keys as a wave from the call key
    for (const at of CALLING.rings) {
      const since = call - at;
      const { x, z } = now.keys[CALL]!;
      now.keys.forEach((key, i) => {
        const late = since - Math.hypot(key.x - x, key.z - z) / 26;
        if (i === CALL || late < 0 || late > 0.07) return;
        pulses[i] = 110;
        dial.light(i, 0.9);
      });
    }
    const word = (call - CALLING.loud) % 0.72;
    // In the show only the first word does, so that the chord lands on a quiet fabric
    if (!playing && call > CALLING.loud + 0.3) return;
    if (call > CALLING.loud && call < CALLING.end && word < 0.07) pulses[CALL] = 230;
    else if (mouth > 0) pulses[CALL] = Math.sin(time * 95) * mouth * 70;
    if (playing && play.throwing) pulses.fill(420);
  };

  return {
    view,
    settings,
    pointing,

    frame(frame: Frame) {
      arrange();
      const now = layout!;
      const dt = Math.min(frame.dt, 1 / 15) * values.speed * (playing ? 1 : show.pace);
      time += dt;

      flock.landings((landing) => {
        if (playing && play.caught(landing)) return;
        dial.hit(landing.key, Math.min(landing.speed / 14, 1));
        if (playing) play.landed(now, landing);
      });
      const gravity = 38 * values.gravity * (play.moon ? MOON : 1);
      flock.gravity = gravity;
      dial.muted = !playing && audio.waiting && values.sound;
      dial.update(dt);
      if (playing) {
        play.update(dt, frame.dt, now, ticks);
        if (play.quiet > PATIENCE && !dial.calling) {
          play.stop();
          dial.clear();
          playing = false;
          orbited = 0;
          aimed = undefined;
          show.begin(now, ticks, true);
        }
      } else {
        show.update(ticks, now, seat);
      }
      aiming.show(playing ? play.aimed(now) : undefined, dt, time, gravity);
      throwing(now);

      // The show's camera is exact, but glides in from wherever a player left it
      settling = playing ? 1 : Math.max(settling - frame.dt, 0);
      aim(
        playing ? whole(now) : show.shot(now, whole(now), surface.width / surface.height, gravity),
        frame.dt,
        settling === 0,
      );
      view.update(playing || orbited > 0 ? frame.dt : dt);
      cameras.eyeOf(view.pose, seat);

      const steps = sim.update(dt) + warming;
      warming = 0;
      state.world.write({
        viewer: d.vec4f(...seat, 1),
        gravity,
        thread: 9e5,
        bend: 8e3,
        coil: 1.2e6,
        taut: 1.02 - 0.17 * values.tautness,
        drag: 2.2,
        hops: values.hops,
      });
      state.dress(now, pulses, dial.lit);
      flock.flush();
      ticks += steps;

      faces.count = flock.count;
      faces.now.write(time);
      const { target: middle } = view.pose;
      faces.eye.write(d.vec4f(...seat, Math.atan2(seat[0] - middle[0], seat[2] - middle[2])));
      const target = (!playing && orbited <= 0 && aimed?.focus) || middle;
      const away = Math.hypot(seat[0] - target[0], seat[1] - target[1], seat[2] - target[2]);
      // Close by, a shallow focus; with the whole toy in view, all of it sharp
      stage.focus(away, Math.min((7 / away) ** 2, (away / 6) ** 1.6, 1));
      display.show(dial.bits, dial.flash);

      const pass = frame.encoder.beginComputePass();
      for (let i = 0; i < steps; i++) {
        balls.step(pass);
        cloth.step(pass);
      }
      cloth.dress(pass);
      pass.end();
      flock.capture(frame);
      stage.record(frame);
    },

    destroy() {
      audio.destroy();
    },
  };
}
