// What happens to the week and when: the cloud's visit, the lake after it and the week that follows

import { clock } from '@typegpu/kit';
import { std } from 'typegpu';
import type { Mood } from './print.ts';

/** Where the cloud waits, and where it goes to rain: beside Thursday's meeting, not before it. */
const CORNER = [4.15, -1.35] as const;
const THURSDAY = [0.6, -0.85] as const;
/** Its way along the back once the week floats, to wash it over the front: seconds and places. */
const SWEEP = [
  [3.4, -2.4, -1.9],
  [4.9, -0.4, -2],
  [6.1, 2.6, -1.8],
  [7.4, 0.4, -1.4],
] as const;

/** Seconds into the visit at which things happen when nobody touches it. */
const VISIT = {
  /** The cloud sets out, and it begins to rain. */
  leaves: 0.05,
  rains: 0.25,
  /** The flood is up, and the shower goes on lighter. */
  eases: 7.6,
  /** The rain stops. */
  clears: 8.6,
  /** The stand-up goes under, and comes back a duck. */
  dives: 9.6,
  quacks: 10.7,
  /** The sync pops out of the spout, the lip sinks and the lake runs out, then the page dries. */
  pops: 13.6,
  drains: 14.4,
  dries: 15.7,
  books: 16.3,
  ends: 18.9,
} as const;

/** Seconds before the end at which the cloud sets out again, while the last meetings land. */
const EARLY = 0.55;
/** When the camera leans in on the first meetings to lift. */
const LOOK = { from: 0.15, until: 3.2 } as const;

/** Seconds without a touch until the story goes on by itself. */
const PATIENCE = 2.5;
const FLOOD = 3.5;
/** Once the week floats, enough to wash it over the lip. */
const TORRENT = 3.6;
const SHOWER = 1.25;
/** The wind until the rain stops: when it rises, and its push in day columns a second squared. */
const GALE = { from: 4.8, full: 7, force: 4.2 } as const;

/** What the CPU hears of the meetings. */
export interface Told {
  readonly afloat: number;
  /** Whether the sync is still in the week. */
  readonly synced: boolean;
  /** Whether rain falls on the page. */
  readonly wet: boolean;
}

/** Tells the week's story, and lets a hand on the cloud interrupt it. */
export function createStory() {
  const place = clock.spring({
    value: [...CORNER] as [number, number],
    stiffness: 42,
    damping: 9.5,
  });
  const now = {
    /** Seconds into the visit. */
    at: 0,
    rain: 0,
    /** Sunshine, from 0 under the cloud to 1. */
    sun: 1,
    open: 0,
    drying: 0,
    /** The wind that clears the lake, but for the sync and the duck. */
    gale: 0,
    /** How far the lake has come to rest, from 0 to 1. */
    still: 0,
    mood: 'booked' as Mood,
    /** Weeks booked since the first. */
    week: 0,
    /**
     * 1 in the frame next week is booked, 3 as the stand-up dives, 2 as it comes back a duck and 4
     * as the sync pops out.
     */
    cue: 0,
    /** Where the cloud is, in x and z. */
    cloud: place.value,
    /** How much of its water the cloud still has, which shows as its size and darkness. */
    full: 1,
    /** How close the camera looks at the first meetings that lift, from 0 to 1. */
    close: 0,
    /** How fast it goes to the right. */
    drift: 0,
  };
  let hand: readonly [number, number] | undefined;
  /** Whether a hand holds a meeting or stirs the water, which halts the visit. */
  let carrying = false;
  let idle = Infinity;
  /** Whether a hand has made it rain since the week was booked. */
  let handled = false;

  const book = () => {
    now.cue = 1;
    now.week++;
  };
  const passed = (moment: number, before: number) => before < moment && now.at >= moment;

  return {
    now,
    /** Holds the cloud at a place, or lets go of it. */
    hold(at: readonly [number, number] | undefined) {
      if (hand && !at) idle = 0;
      hand = at;
      if (at) handled = true;
    },
    /** Notes any other touch, and whether it goes on, so that the story waits. */
    touch(holding = false) {
      idle = 0;
      carrying = holding;
    },
    update(dt: number, told: Told) {
      // Without a tick nobody would hear a cue
      if (dt <= 0) return;
      const flooded = told.afloat > 2;
      idle += dt;
      now.cue = 0;
      const before = now.at;

      if (hand) {
        // The hand rains; the visit stands still at its flood
        now.at = Math.min(Math.max(now.at, VISIT.rains), VISIT.eases);
        if (before > VISIT.pops) now.at = VISIT.rains;
        // What has already left comes back for the hand to rain on
        if (before > VISIT.pops && before < VISIT.books) book();
      } else if (handled && before < VISIT.clears) {
        // Let go: the sun comes out over what it left, or the week goes on as if nothing happened
        if (idle > 0.35) now.at = flooded ? VISIT.clears : idle > PATIENCE ? 0 : now.at;
        if (now.at === 0) handled = false;
      } else if (!carrying && (idle > PATIENCE || before < VISIT.quacks)) {
        now.at += dt;
      }

      if (passed(VISIT.dives, before)) now.cue = 3;
      if (passed(VISIT.quacks, before)) now.cue = 2;
      if (passed(VISIT.pops, before)) now.cue = 4;
      if (passed(VISIT.books, before)) {
        book();
      }
      if (now.at >= VISIT.ends) {
        now.at = 0;
        handled = false;
      }

      const looks = !hand && !handled && now.at > LOOK.from && now.at < LOOK.until;
      now.close += ((looks ? 1 : 0) - now.close) * clock.ease(dt, looks ? 1.6 : 1.3);

      const visiting = now.at < VISIT.clears;
      const visits = visiting && !handled;
      const raining = hand !== undefined || (visits && now.at > VISIT.rains);
      const away =
        hand !== undefined || (visits && now.at > VISIT.leaves) || now.at > VISIT.ends - EARLY;
      const heavy = !hand && now.at > VISIT.eases ? SHOWER : now.at > SWEEP[0][0] ? TORRENT : FLOOD;
      now.rain += ((raining ? heavy : 0) - now.rain) * clock.ease(dt, raining ? 5 : 7);
      let over: readonly [number, number] = THURSDAY;
      for (const [from, x, z] of SWEEP) {
        if (now.at >= from) over = [x, z];
      }
      const target = hand ?? (away ? over : CORNER);
      place.step(target, dt);
      now.drift = place.velocity[0] ?? 0;
      now.full += ((visiting || now.at > VISIT.drains ? 1 : 0.55) - now.full) * clock.ease(dt, 1.4);
      const shining = !away;
      now.sun += ((shining ? 1 : 0) - now.sun) * clock.ease(dt, shining ? 1.6 : 9);

      const resting = !raining && now.at < VISIT.drains && now.at >= VISIT.clears;
      const draining = now.at >= VISIT.drains && now.at < VISIT.ends - 0.2;
      // Risen a little, the lip holds the lake once the storm is over
      now.open +=
        ((draining ? 1 : resting ? -0.5 : 0) - now.open) * clock.ease(dt, draining ? 7 : 6);
      now.still += ((resting ? 1 : 0) - now.still) * clock.ease(dt, resting ? 1.2 : 8);
      now.gale = visits ? std.smoothstep(GALE.from, GALE.full, now.at) * GALE.force : 0;
      now.drying = draining && now.at > VISIT.dries ? 0.09 : 0.0012;

      if (now.at >= VISIT.books) now.mood = 'back';
      else if (now.at >= VISIT.pops && !told.synced) now.mood = 'cancelled';
      else if (now.at >= VISIT.clears) now.mood = 'check';
      else if (told.afloat > 2) now.mood = 'afloat';
      else now.mood = told.wet ? 'damp' : 'booked';
    },
  };
}

export type Story = ReturnType<typeof createStory>;
