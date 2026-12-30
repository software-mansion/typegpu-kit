import { clock } from '@typegpu/kit';
import type { Layout } from './layout.ts';
import { FACES } from './relief.ts';

/** Seconds the scene tells its own story before it starts over, and before it takes over again. */
export const LOOP = 15;
const PATIENCE = 5;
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
  /** How deep tears have cut its cheeks. */
  tears: number;
  /** How wet the last seconds were, from 0 to 1. */
  soaked: number;
}

export interface Pointer {
  /** On the table's plane. */
  x: number;
  z: number;
  over: boolean;
  held: boolean;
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
    tears: 0,
    soaked: 0,
  }));
  const wanted = people.map((person) => person.mood);
  /** Which place each face has: 0 for the chosen one's. */
  const place = people.map((_, i) => i);
  const cloud = {
    x: clock.spring({ stiffness: 34, damping: 8, value: -2.6 }),
    z: clock.spring({ stiffness: 34, damping: 8, value: -0.7 }),
    pour: 0,
    dark: 0,
    puff: clock.spring({ stiffness: 90, damping: 9, value: 1 }),
  };
  const pointer: Pointer = { x: 0, z: 0, over: false, held: false };
  let sun = 0;
  let bow = 0;
  let time = 0;
  let idle = PATIENCE;
  let chapter = 0;
  /** Seconds the cloud stays blown away. */
  let gone = 0;
  let hovered = 0;
  let grieved = 0;

  const chosen = () => place.indexOf(0);
  const faceAt = (x: number, z: number) =>
    people.findIndex((one) => Math.hypot(x - one.x, z - one.z) < one.size);

  return {
    people,
    cloud,
    pointer,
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
      chapter = 0;
    },
    feel(mood: number) {
      wanted[chosen()] = Math.min(Math.max(mood, -1), 1);
    },
    choose(i: number) {
      const at = place[i]!;
      place[chosen()] = at;
      place[i] = 0;
    },
    /** Blows the cloud off the table. */
    blow(way: number) {
      gone = 2.6;
      cloud.x.velocity = way * 14;
      cloud.puff.velocity = 6;
    },
    update(dt: number) {
      time += dt;
      idle += pointer.held ? 0 : dt;
      const hero = chosen();
      const table = layout();
      let goal: [number, number] = [pointer.x, pointer.z];
      let pour = 0;
      let shine = 0;

      if (idle >= PATIENCE) {
        const t = chapter;
        chapter = (chapter + dt) % LOOP;
        const at = people[hero]!;
        wanted[hero] = t < 0.9 || t > 6.4 ? 1 : -1;
        // The cloud drifts in, cries with the face until the smile is full, and leaves
        const away = t > 11;
        goal = away ? [at.x + 4.2, at.z - 1.2] : [at.x, at.z - 0.3];
        pour = away || t < 1.6 ? 0 : 1;
        shine = away ? 1 : 0;
      } else if (gone > 0) {
        gone -= dt;
        goal = [people[hero]!.x + 5 * Math.sign(cloud.x.value || 1), -1];
        shine = 1;
      } else if (pointer.over || pointer.held) {
        const under = faceAt(cloud.x.value, cloud.z.value);
        hovered = under >= 0 ? hovered + dt : 0;
        pour = pointer.held ? 1 : hovered > 0.35 ? 0.5 : 0;
      } else {
        goal = [cloud.x.value, cloud.z.value];
        shine = 0.6;
      }

      cloud.x.step(goal[0], dt);
      cloud.z.step(goal[1], dt);
      cloud.puff.step(1 - pour * 0.06, dt);
      cloud.pour += (pour - cloud.pour) * clock.ease(dt, 6);
      cloud.dark += (pour - cloud.dark) * clock.ease(dt, 3);
      sun += (shine - sun) * clock.ease(dt, 1.5);

      for (const [i, one] of people.entries()) {
        const seat = table.places[place[i]!]!;
        const ease = clock.ease(dt, 5);
        one.x += (seat.x - one.x) * ease;
        one.z += (seat.z - one.z) * ease;
        one.size += (seat.size - one.size) * ease;
        // The smaller one hops over the other on its way
        const left = Math.hypot(seat.x - one.x, seat.z - one.z);
        const hop = place[i] === 0 && left > 0.03 ? Math.min(left, 0.9) : 0;
        one.lift += (hop - one.lift) * clock.ease(dt, hop > one.lift ? 14 : 9);
        const most = DRIFT * dt;
        one.mood += Math.min(Math.max((wanted[i]! - one.mood) * dt * 5, -most), most);

        const dx = (cloud.x.value - one.x) / one.size;
        const dz = (cloud.z.value - one.z) / one.size;
        const far = Math.hypot(dx, dz);
        const rained = far < 1.2 ? cloud.pour : 0;
        one.soaked += (rained - one.soaked) * clock.ease(dt, 1.2);
        const sorrow = one.soaked > 0.25 && (one.mood < 0 || one.tears > 0.5) ? 1 : 0;
        one.tears += (sorrow - one.tears) * clock.ease(dt, sorrow ? 1.5 : 0.5);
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
        const shut = Math.max(blink * (1 - one.soaked), sob * 0.45);
        one.shut += (shut - one.shut) * clock.ease(dt, 24);
        one.frown += (one.soaked * 0.5 + sob * 0.7 - one.frown) * clock.ease(dt, 8);
      }

      // A rainbow for the one that was sad
      const now = people[hero]!;
      if (now.mood < -0.4 && now.soaked > 0.3) grieved = 9;
      grieved = Math.max(grieved - dt, 0);
      const show = grieved > 0 && now.mood > 0.4 && sun > 0.3 ? 1 : 0;
      bow += Math.min(Math.max(show - bow, -dt * 1.6), dt * 0.9);
    },
  };
}

export type Story = ReturnType<typeof createStory>;
