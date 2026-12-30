import { clock } from '@typegpu/kit';
import type { Layout } from './layout.ts';
import { WIDE } from './rain.ts';
import { FACES } from './relief.ts';

/** Seconds the scene tells its own story before it starts over, and before it takes over again. */
export const LOOP = 10;
const PATIENCE = 5;
/** World units a second of a stroke that blows the cloud away. */
const GUST = 6;
/** Seconds a face's water moves after its land came to rest. */
const SETTLES = 3;
/** Where in the loop the face turns sad, and where it cheers up. */
const SADDENS = 0.6;
const CHEERS = 4.8;
/** Where the cloud leaves, and how long it stays after a sad face cheers up. */
const CLEARS = 6.7;
const LINGERS = 2.1;
/** Where the rainbow folds away, so that the story starts over as it began. */
const FOLDS = 9.2;
/** Seconds a falling lake has the stage to itself, before the cloud comes. */
const SOLO = 1.1;
/** The fastest a face changes its mind, in moods a second: land moves slowly. */
const DRIFT = 1.5;

/** One face as the program sees it. */
export interface Person {
  x: number;
  z: number;
  size: number;
  mood: number;
  look: [number, number];
  shut: number;
  frown: number;
  /** Height off the table. */
  lift: number;
  /** How deep tears have cut its left and right cheek. */
  tears: [number, number];
  /** How wet the last seconds were, from 0 to 1. */
  soaked: number;
  /** How far its lower lip drops, which lets a lake out. */
  spill: number;
  /** Seconds its water still moves once nothing else does. */
  restless: number;
  /** What its shape was when it last moved. */
  held: number[];
}

export interface Pointer {
  /** On the table's plane. */
  x: number;
  z: number;
  over: boolean;
  held: boolean;
  /** Whether it holds the slider. */
  sliding: boolean;
  /** How far it was dragged since the last frame, even if it let go. */
  dragged: [number, number];
}

/** The hand that shows how, when nobody plays. */
export interface Hand {
  /** From 0, away, to 1, at the knob. */
  near: number;
  /** From 0, hidden, to 1. */
  shown: number;
  grip: number;
}

const ramp = (from: number, to: number, t: number) => {
  const s = Math.min(Math.max((t - from) / (to - from), 0), 1);
  return s * s * (3 - 2 * s);
};

/**
 * Directs the faces, the cloud and the sun: by the pointer while there is one, and by a loop of
 * its own when nobody plays.
 */
export function createStory(layout: () => Layout) {
  const people: Person[] = Array.from({ length: FACES }, (_, i) => ({
    ...layout().places[i]!,
    mood: [1, 0, 1][i] ?? 0,
    look: [0, 0],
    shut: 0,
    frown: 0,
    lift: 0,
    tears: [0, 0],
    soaked: 0,
    spill: 0,
    restless: SETTLES,
    held: [],
  }));
  const wanted = people.map((person) => person.mood);
  /** Which place each face has: 0 for the chosen one's. */
  const place = people.map((_, i) => i);
  const cloud = {
    x: clock.spring({ stiffness: 34, damping: 8, value: 4.4 }),
    z: clock.spring({ stiffness: 34, damping: 8, value: -1 }),
    pour: 0,
    dark: 0,
    puff: clock.spring({ stiffness: 90, damping: 9, value: 1 }),
  };
  const pointer: Pointer = {
    x: 0,
    z: 0,
    over: false,
    held: false,
    sliding: false,
    dragged: [0, 0],
  };
  const hand: Hand = { near: 0, shown: 0, grip: 0 };
  /** How fast the pointer drags. */
  const stroke = { x: 0, z: 0 };
  /** Which way the wind took the cloud. */
  let wind = [1, 0];
  let sun = 0;
  let bow = 0;
  let time = 0;
  let idle = PATIENCE;
  let telling = true;
  let chapter = 0;
  /** Seconds the cloud stays blown away. */
  let gone = 0;
  let hovered = 0;
  let grieved = 0;
  let heaving = 0;
  /** Seconds the cloud still rains on a face that cheered up. */
  let lingers = 0;

  const chosen = () => place.indexOf(0);
  const faceAt = (x: number, z: number) =>
    people.findIndex((one) => Math.hypot(x - one.x, z - one.z) < one.size);

  return {
    people,
    cloud,
    pointer,
    hand,
    chosen,
    faceAt,
    get sun() {
      return sun;
    },
    get rainbow() {
      return bow;
    },
    get time() {
      return time;
    },
    /** How hard the chosen face sobs, from 0 to 1. */
    get sob() {
      return heaving;
    },
    /** Whether the scene tells its own story. */
    get idle() {
      return idle >= PATIENCE;
    },
    /** The mood the chosen face heads for, as the slider shows it. */
    get wanted() {
      return wanted[chosen()]!;
    },
    /** Someone plays: the story waits. */
    touch() {
      idle = 0;
      telling = false;
    },
    feel(mood: number) {
      wanted[chosen()] = Math.min(Math.max(mood, -1), 1);
    },
    choose(i: number) {
      const at = place[i]!;
      place[chosen()] = at;
      place[i] = 0;
      grieved = 0;
    },
    /** The faces whose water moves. The others wait as they are. */
    awake() {
      return people.flatMap((one, i) => (one.restless > 0 ? [i] : []));
    },
    /** Moves on by `dt` seconds, in rain as heavy as `wetness`. */
    update(dt: number, wetness: number) {
      time += dt;
      idle += pointer.held || pointer.sliding ? 0 : dt;
      const [across, along] = pointer.dragged;
      if ((pointer.held || across !== 0 || along !== 0) && dt > 0) {
        const quick = clock.ease(dt, 30);
        stroke.x += (across / dt - stroke.x) * quick;
        stroke.z += (along / dt - stroke.z) * quick;
        const speed = Math.hypot(stroke.x, stroke.z);
        if (gone <= 0 && speed > GUST) {
          wind = [stroke.x / speed, stroke.z / speed];
          gone = 2.6;
          cloud.x.velocity = wind[0]! * 14;
          cloud.z.velocity = wind[1]! * 14;
          cloud.puff.velocity = 6;
        }
      } else {
        stroke.x = 0;
        stroke.z = 0;
      }
      pointer.dragged = [0, 0];
      const hero = chosen();
      const table = layout();
      let goal: [number, number] = [pointer.x, pointer.z];
      let pour = 0;
      let shine = 0;

      let showing = 0;
      let gripping = 0;
      if (idle >= PATIENCE) {
        // Goes on from the mood it was left in
        if (!telling) {
          telling = true;
          chapter = wanted[hero]! > 0 ? CHEERS : SADDENS + 1;
        }
        const t = chapter;
        chapter = (chapter + dt) % LOOP;
        const at = people[hero]!;
        wanted[hero] = t < SADDENS || t >= CHEERS ? 1 : -1;
        // The cloud drifts in, cries with the face until the smile is full, and leaves
        const away = t > CLEARS || t < SADDENS + SOLO;
        goal = away ? [at.x + 4.2, at.z - 1.2] : [at.x, at.z - 0.18 * at.size];
        pour = away || t < SADDENS + SOLO + 0.4 ? 0 : 1;
        shine = away ? 1 : 0;
        for (const pull of [SADDENS, CHEERS]) {
          showing = Math.max(
            showing,
            ramp(pull - 0.9, pull - 0.4, t) - ramp(pull + 0.8, pull + 1.3, t),
          );
          gripping = Math.max(
            gripping,
            ramp(pull - 0.25, pull, t) - ramp(pull + 0.6, pull + 0.8, t),
          );
        }
      } else if (gone > 0) {
        gone -= dt;
        goal = [people[hero]!.x + 5 * wind[0]!, people[hero]!.z + 5 * wind[1]!];
        shine = 1;
      } else if (pointer.held || (pointer.over && faceAt(pointer.x, pointer.z) >= 0)) {
        const under = faceAt(cloud.x.value, cloud.z.value);
        hovered = under >= 0 ? hovered + dt : 0;
        pour = pointer.held ? 1 : hovered > 0.35 ? 0.5 : 0;
        shine = 1 - pour;
      } else {
        // The cloud comes to whoever is made sad, stays until the tears are a lake, and leaves
        const at = people[hero]!;
        const sad = wanted[hero]! < -0.2 && at.mood < -0.1;
        lingers = sad ? LINGERS : Math.max(lingers - dt, 0);
        const rains = sad || (lingers > 0 && wanted[hero]! > 0.2);
        goal = rains ? [at.x, at.z - 0.18 * at.size] : [at.x + 3.6, at.z - 1.2];
        pour = rains && Math.abs(cloud.x.value - at.x) < 0.8 ? 1 : 0;
        shine = rains ? 0 : 1;
      }

      hand.shown += (showing - hand.shown) * clock.ease(dt, 14);
      hand.near = showing;
      hand.grip = gripping;

      cloud.x.step(goal[0], dt);
      cloud.z.step(goal[1], dt);
      cloud.puff.step(1 - pour * 0.06, dt);
      cloud.pour += (pour - cloud.pour) * clock.ease(dt, 6);
      cloud.dark += (pour - cloud.dark) * clock.ease(dt, 3);
      sun += (shine - sun) * clock.ease(dt, 1.5);

      const star = people[hero]!;
      const worry = star.mood < 0 ? star.soaked : 0;
      const cheer = bow > 0.5 ? 1 : 0;
      for (const [i, one] of people.entries()) {
        // Those who wait feel with the chosen one, as far as it empties no lake
        const waits = i !== hero;
        const swing = waits && Math.abs(wanted[i]!) < 0.4 ? cheer * 0.4 - worry * 0.45 : 0;
        const mind = wanted[i]! + swing;
        const seat = table.places[place[i]!]!;
        const ease = clock.ease(dt, 5);
        one.x += (seat.x - one.x) * ease;
        one.z += (seat.z - one.z) * ease;
        one.size += (seat.size - one.size) * ease;
        // The smaller one hops over the other on its way
        const left = Math.hypot(seat.x - one.x, seat.z - one.z);
        const skip =
          waits && cheer ? Math.abs(Math.sin(time * 7 + i)) * 0.09 * (1 - ramp(0.99, 1, bow)) : 0;
        const hop = left > 0.03 ? Math.min(left, 0.9) * (waits ? 0.35 : 1) : skip;
        one.lift += (hop - one.lift) * clock.ease(dt, hop > one.lift ? 14 : 9);
        // A lip that drops goes ahead of the mouth, so that the lake leaves over the chin
        const full = one.mood > 0.15 || (one.spill > 0.3 && one.mood > -0.3);
        const lake = !waits || Math.abs(wanted[i]!) >= 0.4;
        const spills = lake && full && mind < one.mood - 0.12 && wanted[i]! < 0.6 ? 1 : 0;
        one.spill += (spills - one.spill) * clock.ease(dt, spills ? 9 : 2.5);
        const most = DRIFT * dt * (spills ? 0.35 + 0.65 * ramp(0.75, 0.2, one.mood) : 1);
        one.mood += Math.min(Math.max((mind - one.mood) * dt * 5, -most), most);

        const dx = (cloud.x.value - one.x) / one.size;
        const dz = (cloud.z.value - one.z) / one.size;
        const far = Math.hypot(dx, dz);
        const rained = far * one.size < one.size + WIDE ? cloud.pour * Math.min(wetness, 1) : 0;
        one.soaked += (rained - one.soaked) * clock.ease(dt, 1.2);
        for (const [k, side] of [-1, 1].entries()) {
          const cut = one.tears[k]!;
          const wet = one.soaked > 0.25 && dx * side > -0.24;
          const cries = wet && (one.mood < 0 || cut > 0.5) ? 1 : 0;
          one.tears[k] = cut + (cries - cut) * clock.ease(dt, cries ? 1.8 : 0.5);
        }
        const gaze = Math.min(1 / Math.max(far, 0.4), 1) * 0.8;
        const turn = clock.ease(dt, 6);
        one.look[0] += (dx * gaze - one.look[0]) * turn;
        one.look[1] += (Math.min(dz * gaze, 0.4) - one.look[1]) * turn;

        // Everyone blinks. Who cries squeezes both eyes, which pushes a surge of tears out
        const blink =
          ramp(0.93, 0.96, (time * 0.23 + i * 0.37) % 1) -
          ramp(0.97, 1, (time * 0.23 + i * 0.37) % 1);
        const beat = (time * 0.62) % 1;
        const sob =
          one.soaked * ramp(-0.3, -0.8, one.mood) * (ramp(0.4, 0.66, beat) - ramp(0.7, 1, beat));
        if (!waits) heaving = sob;
        const shut = Math.max(blink * (1 - one.soaked), sob * 0.18);
        one.shut += (shut - one.shut) * clock.ease(dt, 24);
        one.frown +=
          (one.soaked * 0.5 + sob * 0.7 + (waits ? worry * -1.1 : 0) - one.frown) *
          clock.ease(dt, 8);

        const shape = [one.mood, one.frown, one.spill, ...one.look, ...one.tears];
        const stirred = shape.some((value, k) => Math.abs(value - (one.held[k] ?? 9)) > 0.006);
        if (stirred) one.held = shape;
        const busy = stirred || rained > 0.02 || one.soaked > 0.01 || left > 0.01 || !waits;
        one.restless = busy ? SETTLES : Math.max(one.restless - dt, one.shut > 0.01 ? 0.4 : 0);
      }

      // A rainbow for the one that was sad
      const now = people[hero]!;
      if (now.mood < -0.4 && now.soaked > 0.3) grieved = 9;
      grieved = Math.max(grieved - dt, 0);
      const folds = telling && (chapter > FOLDS || chapter < CHEERS);
      const show = grieved > 0 && now.mood > 0.4 && sun > 0.2 && !folds ? 1 : 0;
      bow += Math.min(Math.max(show - bow, -dt * 1.6), dt * 0.9);
    },
  };
}

export type Story = ReturnType<typeof createStory>;
