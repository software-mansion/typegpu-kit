// The order: what happens to the donut and when, on its own, until a hand takes over. Plain
// numbers for the scene to upload; it knows nothing of the GPU

import { clock } from '@typegpu/kit';
import { quatn, vec3n } from 'wgpu-matrix';
import {
  CUES,
  FLAVOURS,
  land,
  mix,
  PAGES,
  SAYS,
  smooth,
  type Flavour,
  type Page,
  type Status,
} from './cues.ts';
import { createCamera, PITCH } from './camera.ts';
import { BITES } from './donut.ts';
import { TUBE } from './icing.ts';
import { MEAL, MOUTH } from './props.ts';
import { createRide } from './ride.ts';
import type { Sprinkles } from './sprinkles.ts';
import { meet, pointAt, toOwn, toWorld, type Point, type Pose, type Turn } from './torus.ts';

/** What the scene answers: letters flying off, and sounds. */
export interface Effects {
  /** Letters break off round a point of the world. */
  crumbs(at: Point, count: number, push: number): void;
  /** Icing splashes where it lands. */
  splash(at: Point): void;
  sound(name: 'sprinkle' | 'bite' | 'shut' | 'ding'): void;
}

const { PI } = Math;
/** Where the last crumb is on the donut, and how big a piece it is. */
const CRUMB = { ring: 0.7, tube: 0.7, radius: 0.42 };
const BITE = 0.7;
/** Seconds after nightfall that the crumb becomes the next donut, behind the iris. */
const GONE = 0.3;
/** Seconds everything stops for when teeth meet. */
const CRUNCH = 0.075;
/** Seconds an iris takes to open. */
const IRIS = { quick: 0.42, calm: 0.7 };
/** Seconds a hand rests before the order goes on. */
const PATIENCE = 6;
/** The old donut's tumble, in two turns at once, facing the camera as the icing hits it. */
const tumble = (t: number, out: Turn) =>
  quatn.fromEuler(
    PI / 2 - PITCH.donut + (t - CUES.hit) * 1.05,
    0,
    (t - CUES.hit) * 0.85,
    'xyz',
    out,
  );

export function createStory(sprinkles: Sprinkles, effects: Effects) {
  let t = 0;
  let hands = false;
  let idle = 0;
  let spin = 0;
  let spinning = 0.8;
  let turning = false;
  let bites: [number, number, number, number][] = [];
  /** The part of a sprinkle still to fall. */
  let owed = 0;
  /** Seconds the bite still holds everything. */
  let held = 0;
  /** How many bites the driver has had. */
  let meals = 0;
  /** How far the donut has settled on the counter, from its tumble. */
  let laid = 0;
  let wipe = true;
  /** Whether a hand's order is on its way, not the shop's own. */
  let sent = false;
  let flavour: Flavour = 'strawberry';
  /** The hand's pour, in the world. */
  let poured: Point | undefined;
  const recoil = clock.spring({ stiffness: 260, damping: 13 });
  const hover = { x: 0, y: 0 };

  const pose: Pose = { turn: quatn.identity(), centre: [0, 0, 0], scale: 1 };
  const flat = quatn.identity();
  const loose = quatn.identity();
  const crumb = pointAt(CRUMB.ring, CRUMB.tube, 0);
  const camera = createCamera();
  const ride = createRide();
  const iris = {
    inside: PAGES.night as Page,
    outside: PAGES.night as Page,
    insideOld: true,
    outsideOld: true,
    centre: [0, 0, 0] as Point,
    /** From 0, shut, to 1, past the corners, and the seconds that takes. */
    open: 1,
    takes: IRIS.calm,
  };
  const state = {
    pose,
    box: ride.box,
    scooter: ride.scooter,
    shot: camera.now,
    iris,
    tube: 0.5,
    planet: false,
    left: [0, 0, 0, 9] as [number, number, number, number],
    shadow: 0,
    /** The stream: its ends, its radius, and thickness a second where it lands. */
    spout: [0, 3.6, 0] as Point,
    landing: [0, 3.6, 0] as Point,
    stream: 0,
    rate: 0,
    width: 0.34,
    runny: 0,
    /** Whether the icing runs at all. */
    flows: false,
    /** Loops since a hand took the donut. */
    alone: 0,
    /** Seconds into the order. */
    seconds: 0,
    /** Seconds into the driver's meal, below 0 outside it. */
    meal: -1,
    says: SAYS.waiting as Status,
    typed: 0,
  };

  const open = (page: Page, old: boolean, centre: Point, takes = IRIS.calm) => {
    iris.takes = takes;
    iris.outside = iris.inside;
    iris.outsideOld = iris.insideOld;
    iris.inside = page;
    iris.insideOld = old;
    vec3n.copy(centre, iris.centre);
    iris.open = 0;
  };

  const fresh = () => {
    bites = [];
    sprinkles.clear();
    wipe = true;
    state.left = [0, 0, 0, 9];
  };

  /** Whether bites have taken a point of the donut's space. */
  const eaten = (own: Point) => bites.some(([x, , z, r]) => Math.hypot(own[0] - x, own[2] - z) < r);

  const biteAt = (at: Point, letters = 230) => {
    const own = toOwn(pose, at);
    // The mouth closes from outside, over the middle of the tube
    const out = Math.hypot(own[0], own[2]) || 1;
    const reach = 1.5 / out;
    const mouth: Point = [own[0] * reach, 0, own[2] * reach];
    if (bites.length === BITES) return;
    bites.push([...mouth, BITE]);
    sprinkles.knock(eaten);
    recoil.velocity -= 13;
    held = CRUNCH;
    effects.crumbs(toWorld(pose, mouth), letters, 1);
    effects.sound('bite');
  };

  /** Starts over, `t` seconds in. */
  const restart = () => {
    t -= CUES.end;
    sent = false;
    state.alone++;
    spin = 0;
    spinning = 0.8;
    owed = 0;
    fresh();
    iris.outside = iris.inside = PAGES.night;
    iris.outsideOld = iris.insideOld = true;
    iris.open = 1;
  };

  /** Hands the donut over, as far along as it is, or a new one if it has gone out. */
  const take = () => {
    idle = 0;
    if (hands) return;
    hands = true;
    sent = false;
    state.alone = 0;
    spinning = 0.5;
    if (t < CUES.hit || t >= CUES.box) {
      if (t >= CUES.box) fresh();
      open(PAGES.mint, false, [0, 0, 0], IRIS.quick);
    }
  };

  /** Boxes what is on the counter. */
  const send = () => {
    hands = false;
    sent = true;
    poured = undefined;
    t = CUES.box;
    camera.ease();
  };

  /** What the pour does on its own. */
  const pourAlone = () => {
    const { spout, landing } = state;
    // The stream is already on its way when a loop ends
    const at = t > CUES.night ? t - CUES.end : t;
    if (at < CUES.spout || at > CUES.poured + 0.35) {
      state.stream = state.rate = 0;
      return;
    }
    // Once round and back to the front, where it runs down before the camera
    const angle = PI * (0.3 + smooth(CUES.hit - 0.3, CUES.front, at) * 2.2);
    const [x, z] = [Math.cos(angle) * 0.98, Math.sin(angle) * 0.98];
    const met = meet(pose, [x, 3, z], [0, -1, 0])?.[1] ?? 0.4;
    const falling = Math.min(1, ((at - CUES.spout) / (CUES.hit - CUES.spout)) ** 1.6);
    vec3n.set(x, mix(3.6, met, falling), z, landing);
    vec3n.set(x, 3.7 - 3.6 * smooth(CUES.poured, CUES.poured + 0.35, at), z, spout);
    state.stream = 0.25 * (1 - 0.7 * smooth(CUES.poured, CUES.poured + 0.35, at));
    state.rate =
      at >= CUES.hit + 0.08 && at < CUES.poured + 0.1 ? (at < CUES.front ? 1.9 : 1.5) : 0;
    state.width = 0.38;
  };

  const pourByHand = () => {
    const { spout, landing } = state;
    if (!poured) {
      state.stream = state.rate = 0;
      return;
    }
    vec3n.copy(poured, landing);
    vec3n.set(poured[0], 3.7, poured[2], spout);
    state.stream = 0.15;
    state.rate = 2.2;
    state.width = 0.34;
  };

  /** Drops sprinkles over the donut, `rate` a second. */
  const rain = (dt: number, rate: number, over: Point, wide: number) => {
    for (owed += dt * rate; owed >= 1; owed--) {
      const [angle, out] = [Math.random() * PI * 2, Math.sqrt(Math.random()) * wide];
      const x = over[0] + Math.cos(angle) * out;
      sprinkles.drop(x, over[1] + Math.random() * 0.8, over[2] + Math.sin(angle) * out, -5);
    }
  };

  /** The middle of the crumb. */
  const crumbAt = (): Point => toWorld(pose, [state.left[0], state.left[1], state.left[2]]);

  /** Runs the cues between two times. */
  const cue = (before: number) => {
    const now = (at: number) => before < at && t >= at;
    if (now(CUES.hit)) {
      open(PAGES.mint, false, state.landing, IRIS.quick);
      effects.splash(state.landing);
    }
    if (now(CUES.sprinkles)) effects.sound('sprinkle');
    for (const [at, angle, letters] of [
      [CUES.bite, 1.2, 230],
      [CUES.another, 0.5, 150],
    ] as const) {
      if (!now(at)) continue;
      const { point } = pointAt(angle, 0.5, 0);
      vec3n.transformQuat(point, flat, point);
      biteAt(point, letters);
    }
    if (now(CUES.shut)) {
      effects.sound('shut');
      recoil.velocity -= 5;
    }
    if (now(CUES.ride - 0.15)) open(PAGES.butter, false, [0, 0, 0]);
    if (now(CUES.open - 0.1)) {
      open(PAGES.rose, false, [0, 0, 0]);
      bites = [];
      sprinkles.keep(crumb.point, CRUMB.radius);
      effects.sound('ding');
    }
    if (now(CUES.eating)) meals = 0;
    if (now(CUES.night)) open(PAGES.night, true, crumbAt(), IRIS.quick);
    if (now(CUES.night + GONE)) fresh();
  };

  const says = (): Status => {
    if (hands) return bites.length === BITES ? SAYS.gone : SAYS.hands;
    if (t < CUES.hit + 0.15 || t > CUES.night) return SAYS.waiting;
    if (t < CUES.sprinkles) return SAYS.icing;
    if (t < CUES.bite) return SAYS.sprinkles;
    if (t < CUES.box + 0.2 && !sent) return SAYS.bites;
    if (t < CUES.eating) return SAYS.boxed;
    return t < CUES.open ? SAYS.eating : SAYS.open;
  };

  /** The driver takes a bite every so often, and the last one leaves nothing. */
  const eat = () => {
    state.meal = !hands && t >= CUES.eating && t < CUES.arrive ? t - CUES.eating : -1;
    if (state.meal < 0 || meals === MEAL.bites || state.meal < (meals + 1) * MEAL.each) return;
    meals++;
    const mouth = vec3n.scale(MOUTH, state.scooter.size);
    vec3n.transformQuat(mouth, state.scooter.turn, mouth);
    vec3n.add(mouth, state.scooter.at, mouth);
    effects.crumbs(mouth as Point, 26, 0.32);
    effects.sound('bite');
  };

  return {
    /** Where everything is, to upload. */
    state,
    get bites() {
      return bites;
    },
    get color(): Point {
      return FLAVOURS[flavour];
    },
    set flavour(name: Flavour) {
      flavour = name;
    },
    /** Takes the order to wipe the film, if there is one. */
    takeWipe() {
      const was = wipe;
      wipe = false;
      return was;
    },

    eaten,

    update(seconds: number) {
      const dt = held > 0 ? seconds * 0.05 : seconds;
      held -= seconds;
      const before = t;
      if (hands) {
        idle += dt;
        if (idle > (bites.length === BITES ? 0.9 : PATIENCE)) send();
      } else {
        // The clock runs through a crunch, so a loop is always as long
        t += seconds;
        cue(before);
        if (t >= CUES.end) restart();
      }

      state.seconds = t;
      const out = hands || (t >= CUES.hit && t < CUES.night + GONE);
      state.planet = !hands && t >= CUES.ride && t < CUES.open;
      const last = !hands && t >= CUES.open && out;
      recoil.step(0, dt);
      const calm = !hands && t > CUES.bite - 0.3 && t < CUES.box ? 0.12 : 0.55;
      spinning = mix(spinning, state.planet ? 1.4 : calm, clock.ease(dt, 3));
      // A hand turns it itself, and what it leaves turning goes on
      if (!turning) spin += spinning * dt;
      turning = false;

      // Flat on the counter, leaning to the hand, or tumbling as the old one did
      quatn.fromEuler(
        0.13 + hover.y * 0.35 + recoil.value * 0.35,
        0,
        -0.1 - hover.x * 0.3 + recoil.value * 0.5,
        'xyz',
        flat,
      );
      quatn.rotateY(flat, spin, pose.turn);
      tumble(t > CUES.night ? t - CUES.end : t, loose);
      laid = hands ? Math.min(1, laid + dt / 0.3) : smooth(CUES.hit - 0.05, CUES.hit + 0.7, t);
      if (!out) quatn.copy(loose, pose.turn);
      else if (laid < 1) quatn.slerp(loose, pose.turn, laid, pose.turn);
      state.tube = out ? mix(0.5, TUBE, hands ? laid : land(CUES.hit, CUES.hit + 0.7, t)) : 0.5;
      pose.scale = 1;
      vec3n.set(0, recoil.value * 0.14, 0, pose.centre);
      state.left = [0, 0, 0, 9];
      state.shadow = hands ? laid : smooth(CUES.hit, CUES.hit + 0.6, t);

      if (last) {
        // One piece is left in the middle of the box; it gets up and turns
        const up = smooth(CUES.open + 0.35, CUES.open + 1, t);
        pose.scale = 1.05;
        quatn.fromEuler(0.5 * up, spin + up * 3 * (t - CUES.open), 0.4 * up, 'xyz', pose.turn);
        state.left = [...crumb.point, CRUMB.radius] as typeof state.left;
        const from = vec3n.transformQuat(vec3n.scale(crumb.point, pose.scale), pose.turn);
        vec3n.set(-from[0]!, mix(-0.42, 0.25, up) - from[1]!, -from[2]!, pose.centre);
        state.shadow = 0;
      } else if (!hands && t >= CUES.night) {
        // It was the next donut all along
        pose.scale = mix(0.24, 1, smooth(CUES.night + GONE * 0.6, CUES.end, t));
        vec3n.set(0, 0.2 * (1 - pose.scale), 0, pose.centre);
        state.shadow = 0;
      }
      if (state.planet) {
        state.shadow = 0.8;
        pose.scale =
          mix(0.35, 1, smooth(CUES.ride, CUES.ride + 0.4, t)) *
          (1 - 0.7 * smooth(CUES.arrive + 0.05, CUES.open - 0.05, t));
      }

      const riding = ride.update(t, hands, pose, flat, recoil.value);
      camera.update(seconds, t, hands, riding);
      eat();

      if (hands) pourByHand();
      else pourAlone();
      state.runny = hands ? 60 : mix(95, 4, smooth(CUES.poured + 0.2, CUES.sprinkled, t));
      state.flows = wipe || hands || (t >= CUES.hit && t < CUES.sprinkled);
      if (!hands && t > CUES.sprinkles && t < CUES.sprinkled) rain(dt, 125, [0, 3.4, 0], 1.65);
      if (iris.open < 1) iris.open = Math.min(1, iris.open + dt / iris.takes);

      const next = says();
      if (next !== state.says) {
        state.says = next;
        state.typed = 0;
      }
      state.typed += dt;
    },

    take,
    /** The hand's part. Points are in the world, or nothing where it misses the donut. */
    lean(x: number, y: number) {
      hover.x = x;
      hover.y = y;
    },
    /** Keeps the donut in a hand that rests on it. */
    hold() {
      idle = 0;
    },
    pour(at: Point | undefined) {
      if (at) take();
      poured = at;
      idle = 0;
    },
    spin(by: number, dt: number) {
      take();
      turning = true;
      spinning = by / Math.max(dt, 1 / 240);
      spin += by;
    },
    bite(at: Point) {
      take();
      biteAt(at);
    },
    /** Lets a handful fall from over a point. */
    scatter(over: Point) {
      take();
      for (let k = 0; k < 26; k++) rain(1, 1, [over[0], 3, over[2]], 0.55);
      effects.sound('sprinkle');
    },
    /** Whether the donut on the counter is the hand's, or takes one it has not seen. */
    get away() {
      return !hands && t >= CUES.box;
    },
    /** Sends the order off as it is, once there is one on the counter. */
    send() {
      if (!hands && (t < CUES.hit || t >= CUES.box)) return;
      send();
    },
  };
}

export type Story = ReturnType<typeof createStory>;
