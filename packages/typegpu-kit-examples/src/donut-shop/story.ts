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
import { BITES, COUNTER, ROUTE } from './donut.ts';
import { TUBE } from './icing.ts';
import { RACK, type Placed } from './props.ts';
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
/** How high the camera looks from at the counter, and along the planet's road. */
const PITCH = 0.82;
const LOW = 0.34;
/** Where the last crumb is on the donut, and how big a piece it is. */
const CRUMB = { ring: 0.7, tube: 0.7, radius: 0.42 };
const BITE = 0.7;
/** Seconds after nightfall that the crumb becomes the next donut, behind the iris. */
const GONE = 0.3;
/** Seconds everything stops for when teeth meet. */
const CRUNCH = 0.075;
/** Seconds an iris takes to open. */
const IRIS = { quick: 0.42, calm: 0.7 };
/** How much larger the characters of the terminal, the close-up and the crumb are. */
const PRINT = { terminal: 1.3, lip: 2.1, crumb: 1.45 };
/** Seconds a hand rests before the order goes on. */
const PATIENCE = 6;
/** The scooter's size on the planet. */
const SCOOTER = 1.6;
/** Where on the ring the scooter rides: along the skyline, against the page. */
const RIDER = -PI / 2;

/** The old donut's tumble, in two turns at once, facing the camera as the icing hits it. */
const tumble = (t: number, out: Turn) =>
  quatn.fromEuler(PI / 2 - PITCH + (t - CUES.hit) * 1.05, 0, (t - CUES.hit) * 0.85, 'xyz', out);

export function createStory(sprinkles: Sprinkles, effects: Effects) {
  let t = 0;
  let hands = false;
  let idle = 0;
  let spin = 0;
  let spinning = 0.8;
  let bites: [number, number, number, number][] = [];
  /** Parts of a sprinkle and of a crumb still to fall. */
  let owed = 0;
  let chewed = 0;
  /** Seconds the bite still holds everything. */
  let held = 0;
  let wiped = true;
  let flavour: Flavour = 'strawberry';
  /** The hand's pour, in the world. */
  let poured: Point | undefined;
  const recoil = clock.spring({ stiffness: 260, damping: 13 });
  const hover = { x: 0, y: 0 };

  const pose: Pose = { turn: quatn.identity(), centre: [0, 0, 0], scale: 1 };
  const flat = quatn.identity();
  const loose = quatn.identity();
  const crumb = pointAt(CRUMB.ring, CRUMB.tube, 0);
  const box: Placed & { walls: number; lid: number; shown: boolean } = {
    at: [0, 0, 0],
    turn: quatn.identity(),
    size: 1,
    walls: 0,
    lid: 0,
    shown: false,
  };
  const scooter: Placed & { shown: boolean } = {
    at: [0, 0, 0],
    turn: quatn.identity(),
    size: 1,
    shown: false,
  };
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
    box,
    scooter,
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
    runny: 0,
    /** Whether the icing runs at all. */
    flows: false,
    zoom: 1,
    /** How much larger characters are printed, and how far the donut is from the screen's middle to
     * its place beside the headline. */
    print: 1,
    aside: 0,
    /** The camera's height above the counter, in radians. */
    pitch: PITCH,
    focus: [0, 0, 0] as Point,
    chew: 0,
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
    wiped = true;
    state.left = [0, 0, 0, 9];
  };

  const biteAt = (at: Point) => {
    const own = toOwn(pose, at);
    // The mouth closes from outside, over the middle of the tube
    const out = Math.hypot(own[0], own[2]) || 1;
    const reach = 1.5 / out;
    const mouth: Point = [own[0] * reach, 0, own[2] * reach];
    if (bites.length === BITES) return;
    bites.push([...mouth, BITE]);
    sprinkles.knock(mouth, BITE);
    recoil.velocity -= 13;
    held = CRUNCH;
    effects.crumbs(toWorld(pose, mouth), 230, 1);
    effects.sound('bite');
  };

  const restart = () => {
    t = spin = 0;
    spinning = 0.8;
    owed = 0;
    fresh();
    iris.outside = iris.inside = PAGES.night;
    iris.outsideOld = iris.insideOld = true;
    iris.open = 1;
  };

  /** Whether bites have taken a point of the donut's space. */
  const eaten = (own: Point) => bites.some(([x, , z, r]) => Math.hypot(own[0] - x, own[2] - z) < r);

  /** Hands the donut over, as far along as it is, or a new one if it has gone out. */
  const take = () => {
    idle = 0;
    if (hands) return;
    if (t < CUES.hit || t >= CUES.box) {
      if (t >= CUES.box) fresh();
      open(PAGES.mint, false, [0, 0, 0], IRIS.quick);
    }
    hands = true;
    spinning = 0.5;
  };

  /** What the pour does on its own. */
  const pourAlone = () => {
    const { spout, landing } = state;
    if (t < CUES.spout || t > CUES.poured + 0.35) {
      state.stream = state.rate = 0;
      return;
    }
    // Once round and back to the front, where it runs down before the camera
    const angle = PI * (0.3 + smooth(CUES.hit - 0.3, CUES.poured - 0.4, t) * 2.2);
    const [x, z] = [Math.cos(angle) * 0.98, Math.sin(angle) * 0.98];
    const met = meet(pose, [x, 3, z], [0, -1, 0])?.[1] ?? 0.4;
    const falling = Math.min(1, ((t - CUES.spout) / (CUES.hit - CUES.spout)) ** 1.6);
    vec3n.set(x, mix(3.6, met, falling), z, landing);
    vec3n.set(x, 3.7 - 3.6 * smooth(CUES.poured, CUES.poured + 0.35, t), z, spout);
    state.stream = 0.25 * (1 - 0.7 * smooth(CUES.poured, CUES.poured + 0.35, t));
    state.rate = t >= CUES.hit + 0.08 && t < CUES.poured + 0.1 ? 1.9 : 0;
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
    for (const [at, angle] of [
      [CUES.bite, 1.2],
      [CUES.another, 0.5],
    ] as const) {
      if (!now(at)) continue;
      const { point } = pointAt(angle, 0.5, 0);
      vec3n.transformQuat(point, flat, point);
      biteAt(point);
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
    if (now(CUES.night)) open(PAGES.night, true, crumbAt(), IRIS.quick);
    if (now(CUES.night + GONE)) fresh();
  };

  const says = (): Status => {
    if (hands) return bites.length === BITES ? SAYS.gone : SAYS.hands;
    if (t < CUES.hit + 0.15 || t > CUES.night) return SAYS.waiting;
    if (t < CUES.sprinkles) return SAYS.icing;
    if (t < CUES.bite) return SAYS.sprinkles;
    if (t < CUES.box + 0.2) return SAYS.bites;
    if (t < CUES.eating) return SAYS.boxed;
    return t < CUES.open ? SAYS.eating : SAYS.open;
  };

  /** The box over the donut, on the scooter, and opened on what is left. */
  const pack = () => {
    const riding = smooth(CUES.ride, CUES.ride + 0.45, t) - smooth(CUES.arrive, CUES.open, t);
    box.shown = !hands && t > CUES.box && t < CUES.night + GONE;
    scooter.shown = state.planet;
    const opened = land(CUES.open, CUES.open + 0.6, t);
    box.walls = land(CUES.box + 0.1, CUES.shut, t) * (1 - opened);
    box.lid =
      smooth(CUES.shut - 0.16, CUES.shut, t) * (1 - smooth(CUES.open - 0.1, CUES.open + 0.2, t));
    quatn.fromEuler(0, -0.42, 0, 'xyz', box.turn);
    const rise = 1 - smooth(CUES.box, CUES.box + 0.22, t);
    vec3n.set(0, -0.68 - rise * 3 + recoil.value * 0.12, 0, box.at);
    box.size = 1 - smooth(CUES.night, CUES.night + GONE, t);

    if (!state.planet) return riding;
    const { point, normal } = pointAt(RIDER, ROUTE.tube, 0);
    const ahead: Point = [-Math.sin(RIDER), 0, Math.cos(RIDER)];
    const side = vec3n.cross(ahead, normal);
    const basis = new Float32Array([...ahead, 0, ...normal, 0, ...side, 0]);
    quatn.fromMat(basis, scooter.turn);
    quatn.multiply(flat, scooter.turn, scooter.turn);
    vec3n.scale(point, pose.scale, point);
    vec3n.transformQuat(point, flat, scooter.at);
    scooter.size = SCOOTER * smooth(0.6, 1, riding);
    const rack = vec3n.transformQuat(vec3n.scale(RACK, SCOOTER), scooter.turn);
    vec3n.add(rack, scooter.at, rack);
    vec3n.lerp(box.at, rack, riding, box.at);
    quatn.slerp(box.turn, scooter.turn, riding, box.turn);
    box.size = mix(1, 0.142 * SCOOTER, riding);
    // The lid claps while the driver eats
    const clap = state.chew * (0.35 + 0.3 * Math.sin(t * 22));
    box.lid = Math.min(box.lid, 1 - clap);
    return riding;
  };

  /** Where the camera looks. */
  const shoot = (riding: number) => {
    const { focus } = state;
    vec3n.set(0, 0, 0, focus);
    state.zoom = 1;
    state.pitch = PITCH;
    state.print = 1;
    // The old donut turns in the middle of its terminal
    const old = hands
      ? 0
      : 1 - smooth(CUES.hit, CUES.hit + 0.55, t) + smooth(CUES.night + 0.1, CUES.end, t);
    state.aside = 1 - old;
    if (hands) return;
    const lip = smooth(1.3, 1.8, t) * (1 - smooth(2.35, 2.75, t));
    vec3n.set(0.12 * lip, -0.08 * lip, 1.35 * lip, focus);
    const boxed = smooth(CUES.box, CUES.shut, t) * (1 - smooth(CUES.night, CUES.end, t));
    state.zoom =
      mix(mix(1, 0.8, boxed), 2.5, lip) *
      (1 + 0.08 * smooth(2.7, 4.6, t) * (1 - smooth(4.6, CUES.shut, t)));
    state.print = 1 + (PRINT.lip - 1) * lip;
    if (state.planet) {
      vec3n.lerp(focus, [0, 1.32, -0.4], riding, focus);
      state.zoom = mix(0.8, 1, riding);
      state.pitch = mix(PITCH, LOW, riding);
    }
    const near =
      smooth(CUES.open + 0.55, CUES.open + 1.25, t) * (1 - smooth(CUES.night, CUES.end, t));
    if (near > 0) {
      vec3n.lerp(focus, [0, 0.1, 0], near, focus);
      state.zoom = mix(state.zoom, 2.1, near);
      state.print = mix(1, PRINT.crumb, near);
    }
    state.print = Math.max(state.print, mix(1, PRINT.terminal, old));
  };

  return {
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
    get hands() {
      return hands;
    },
    get seconds() {
      return t;
    },
    /** Whether the film should be wiped, once. */
    wiped() {
      const was = wiped;
      wiped = false;
      return was;
    },

    eaten,

    update(seconds: number) {
      const dt = held > 0 ? seconds * 0.05 : seconds;
      held -= seconds;
      const before = t;
      if (hands) {
        idle += dt;
        if (idle > (bites.length === BITES ? 0.9 : PATIENCE)) {
          hands = false;
          t = CUES.box;
        }
      } else {
        // The clock runs through a crunch, so a loop is always as long
        t += seconds;
        cue(before);
        if (t >= CUES.end) restart();
      }

      const out = hands || (t >= CUES.hit && t < CUES.night + GONE);
      state.planet = !hands && t >= CUES.ride && t < CUES.open;
      const last = !hands && t >= CUES.open && out;
      recoil.step(0, dt);
      const calm = !hands && t > CUES.bite - 0.3 && t < CUES.box ? 0.12 : 0.55;
      spinning = mix(spinning, state.planet ? 1.5 * (1 - state.chew) : calm, clock.ease(dt, 3));
      spin += spinning * dt;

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
      const lying = hands ? 1 : smooth(CUES.hit - 0.05, CUES.hit + 0.7, t);
      if (!out) quatn.copy(loose, pose.turn);
      else if (lying < 1) quatn.slerp(loose, pose.turn, lying, pose.turn);
      state.tube = out ? mix(0.5, TUBE, hands ? 1 : land(CUES.hit, CUES.hit + 0.7, t)) : 0.5;
      pose.scale = 1;
      vec3n.set(0, recoil.value * 0.14, 0, pose.centre);
      state.left = [0, 0, 0, 9];
      state.shadow = hands ? 1 : smooth(CUES.hit, CUES.hit + 0.6, t);

      if (last) {
        // One piece is left in the middle of the box; it gets up and turns
        const up = smooth(CUES.open + 0.55, CUES.open + 1.3, t);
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

      state.chew = hands
        ? 0
        : smooth(CUES.eating, CUES.eating + 0.2, t) *
          (1 - smooth(CUES.arrive - 0.1, CUES.arrive, t));
      const riding = pack();
      shoot(riding);

      if (hands) pourByHand();
      else pourAlone();
      state.runny = hands ? 60 : mix(95, 4, smooth(CUES.poured + 0.2, CUES.sprinkled, t));
      state.flows = wiped || hands || (t >= CUES.hit && t < CUES.sprinkled);
      if (!hands && t > CUES.sprinkles && t < CUES.sprinkled) rain(dt, 125, [0, 3.4, 0], 1.65);
      if (state.chew > 0.5) {
        for (chewed += dt * 45; chewed >= 1; chewed--) effects.crumbs(box.at, 1, 0.5);
      }
      if (iris.open < 1) iris.open = Math.min(1, iris.open + dt / iris.takes);

      const next = says();
      if (next !== state.says) {
        state.says = next;
        state.typed = 0;
      }
      state.typed += dt;
    },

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
      for (let k = 0; k < 34; k++) rain(1, 1, [over[0], 3, over[2]], 0.55);
      effects.sound('sprinkle');
    },
    /** Sends the order off as it is. */
    send() {
      if (!hands) return;
      hands = false;
      poured = undefined;
      t = CUES.box;
    },
    counter: COUNTER,
  };
}

export type Story = ReturnType<typeof createStory>;
