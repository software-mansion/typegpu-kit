// How everyone on the call behaves: who has the floor, what they say, where they look, and how
// well they are connected. No GPU here.

import { clock } from '@typegpu/kit';
import { BO, CAST, FERN, GERDA, GRUMBLE, MUTTER, OLIVE, SOL, YOU } from './cast.ts';

/** How far out a whole body has formed, in tile heights. */
const WHOLE = 2.6;
/** How far a line's front runs over the body in a second. */
const SPREAD = 1.5;
/** Cell sizes a bad connection steps through, against a good one's. */
const LEVELS = [1, 1.45, 2.2, 3.4, 5.2];

export interface Person {
  /** The head's turn, tip and tilt, in radians, and its bob. */
  yaw: number;
  pitch: number;
  roll: number;
  bob: number;
  gaze: [number, number];
  open: number;
  blink: number;
  temper: number;
  act: number;
  extra: number;
  /** What is being said, and what was said before it. */
  line: string;
  before: string;
  /** Seconds into the line, or -1 when quiet. */
  since: number;
  /** Words of it said so far. */
  words: number;
  muted: boolean;
  wasMuted: boolean;
  /** How far the line has spread and the body has formed, in tile heights. */
  reach: number;
  formed: number;
  forming: number;
  /** Seconds since it was blown away, or -1. */
  blown: number;
  loud: number;
  slide: number;
  /** How bad the connection is, 0 to 1, and what it drifts back to. */
  lag: number;
  lagged: number;
  replied: number;
  readonly seen: { x: number; y: number; at: number }[];
  nextBlink: number;
}

export interface Events {
  /** A word was said, `of` words in all. */
  word?(who: number, word: string, index: number): void;
  /** A member switched its mic. */
  mute?(who: number, on: boolean): void;
}

export function createCall(events: Events, random: () => number) {
  const people: Person[] = CAST.map((member, i) => ({
    yaw: member.rest,
    pitch: 0,
    roll: 0,
    bob: 0,
    gaze: [0, 0],
    open: 0,
    blink: 0,
    temper: i === GERDA ? 0.6 : 0,
    act: i === OLIVE ? 1 : 0,
    extra: 0,
    line: i === BO ? MUTTER : i === GERDA ? 'BO, YOU ARE ON MUTE' : member.replies[0]!,
    before: MUTTER,
    since: -1,
    words: 0,
    muted: i === BO,
    wasMuted: i === BO,
    reach: 9,
    formed: WHOLE,
    forming: 1.05,
    blown: -1,
    loud: 0,
    slide: 0,
    lag: 0,
    lagged: 0,
    replied: 0,
    seen: [],
    nextBlink: 1 + i * 0.7,
  }));

  const state = {
    people,
    /** Whoever has the floor, or -1 for a grid of equals. */
    hero: GERDA,
    /** What the captions read, and whose it is. */
    speaker: GERDA,
    time: 0,
    /** How hard the page shakes. */
    shake: 0,
    /** How far the page has leaned aside for a shared screen, and where that is headed. */
    sharing: 0,
    shared: false,
    /** Where a roar came from on the page, in pixels. */
    blast: [0, 0] as [number, number],
    /** Seconds since you left, or -1 while you are here. */
    left: -1,
  };

  const say = (who: number, line: string) => {
    const person = people[who]!;
    person.before = person.line;
    person.wasMuted = person.muted;
    person.line = person.muted ? GRUMBLE : line;
    person.since = 0;
    person.words = 0;
    person.reach = 0;
    state.speaker = who;
  };

  const hush = (who: number) => {
    people[who]!.since = -1;
  };

  const mute = (who: number, on: boolean) => {
    const person = people[who]!;
    if (person.muted === on) return;
    person.wasMuted = person.muted;
    person.before = person.line;
    person.muted = on;
    person.since = -1;
    person.line = on ? MUTTER : CAST[who]!.replies[0]!;
    person.reach = 0;
    events.mute?.(who, on);
  };

  return Object.assign(state, {
    say,
    hush,
    mute,

    /** Leaves nothing of a body but its beak or face, then lets it form again from its mouth. */
    form(who: number, pace = 1.05) {
      const person = people[who]!;
      person.formed = 0;
      person.forming = pace;
      person.blown = -1;
    },
    /** Blows a body's letters away from whoever roared. */
    blow(who: number, from: readonly [number, number]) {
      state.blast = [...from];
      people[who]!.blown = 0;
    },
    /** Sets how bad a connection is until it recovers, 0 to 1. */
    connect(who: number, lag: number) {
      people[who]!.lagged = lag;
    },
    /** Shakes the page, `hard` from 0 to 1. */
    jolt(hard: number) {
      state.shake = hard;
    },

    /** Puts everybody back together, whatever became of them. */
    gather() {
      for (const person of people) {
        person.blown = -1;
        if (person.forming === 0) person.forming = 1.05;
        person.lagged = 0;
      }
    },
    /** Comes back after leaving, to a call that has to form again. */
    rejoin() {
      state.left = -1;
      for (const person of people) {
        person.blown = -1;
        person.formed = 0;
        person.forming = 1.05;
      }
    },

    /** The next line a member says when asked. */
    reply(who: number) {
      const person = people[who]!;
      const { replies } = CAST[who]!;
      const line = replies[person.replied % replies.length]!;
      if (!person.muted) person.replied++;
      say(who, line);
      if (who === FERN) person.extra = 1.4;
      if (who === OLIVE) person.act = person.replied % 3 === 0 ? 0 : 1;
      return line;
    },

    /** The size of a member's cells, against a good connection's. */
    coarseness(who: number) {
      const level = Math.round(people[who]!.lag * (LEVELS.length - 1));
      return LEVELS[level]!;
    },

    /**
     * Moves everyone on by `dt`. `watch` gives where a member would look, as a slope across and
     * down from its tile, with 0, 0 for the viewer.
     */
    update(dt: number, watch: (who: number) => readonly [number, number]) {
      state.time += dt;
      const { time } = state;
      state.shake *= Math.exp(-3.2 * dt);
      state.sharing =
        clock.ease(dt, 4.5) * ((state.shared ? 1 : 0) - state.sharing) + state.sharing;

      people.forEach((person, who) => {
        const member = CAST[who]!;
        const speaking = person.since >= 0;
        if (speaking) {
          person.since += dt;
          const words = person.line.trim().split(' ');
          const said = Math.min(Math.floor(person.since * member.pace) + 1, words.length);
          if (said > person.words) {
            person.words = said;
            events.word?.(who, words[said - 1]!, said - 1);
          }
          if (person.since * member.pace > words.length + 0.4) person.since = -1;
        }
        // The mouth opens with each word, and wider on a loud one
        const beat = speaking ? Math.abs(Math.sin(person.since * member.pace * Math.PI * 1.02)) : 0;
        const wide = speaking ? 0.28 + 0.72 * beat : 0;
        person.open += (wide - person.open) * clock.ease(dt, 26);
        person.loud += ((speaking ? 1 : 0) - person.loud) * clock.ease(dt, 7);
        person.reach += dt * SPREAD * (0.35 + person.reach);
        // Letters gather pace on their way out, so the mouth is there well before the feet
        person.formed += dt * person.forming * (0.32 + person.formed * 0.85);
        if (person.blown >= 0) person.blown += dt;
        person.slide += dt * (speaking ? 2.4 : who === FERN ? 0 : 0.12);

        // Whoever is late sees where the pointer was
        const [x, y] = watch(who);
        person.seen.push({ x, y, at: time });
        while (person.seen.length > 1 && person.seen[1]!.at <= time - member.late) {
          person.seen.shift();
        }
        const target = person.seen[0]!;
        // A goose shows her profile, on the side of whatever she watches
        const profile = who === GERDA;
        const away = Math.hypot(target.x, target.y) > 0;
        const turn = member.rest * (profile && target.x < -0.15 ? -1 : 1);
        const pull = !away ? 1 : profile ? 0.8 : 0.35;
        const yaw = turn * pull + Math.atan(target.x) * member.turns * (profile ? 0.2 : 1);
        const pitch = Math.atan(target.y) * member.turns * 0.7;
        const ease = clock.ease(dt, 6);
        const nod = speaking ? Math.sin(person.since * member.pace * Math.PI * 2) * 0.05 : 0;
        const drift = who === FERN ? 0 : Math.sin(time * 0.9 + who * 2) * 0.035;
        person.yaw += (yaw + drift - person.yaw) * ease;
        person.pitch += (pitch + nod - person.pitch) * clock.ease(dt, 9);
        person.roll +=
          (Math.sin(time * 0.7 + who) * (who === FERN ? 0 : 0.04) - person.roll) * ease;
        person.bob = who === FERN ? 0 : Math.sin(time * 1.5 + who * 1.3) * 0.02 + nod * 0.6;
        const quick = clock.ease(dt, 18);
        person.gaze[0] += (target.x * 0.9 - person.gaze[0]) * quick;
        person.gaze[1] += (target.y * 0.9 - person.gaze[1]) * quick;

        if (who !== FERN && time > person.nextBlink) {
          person.nextBlink = time + 1.6 + random() * 3.4;
          person.blink = 1;
        }
        person.blink = Math.max(person.blink - dt * 7, 0);

        const angry = who === GERDA ? 0.55 + 0.45 * person.loud : who === BO ? person.loud : 0;
        person.temper += (angry - person.temper) * ease;
        const act =
          who === BO ? person.loud : who === OLIVE ? person.act : who === FERN ? person.extra : 0;
        person.act += (act - person.act) * ease;
        person.extra = Math.max(person.extra - dt * 0.35, 0);
        person.lag +=
          (person.lagged - person.lag) * clock.ease(dt, person.lagged > person.lag ? 9 : 5);
      });
    },
    LEVELS,
    late: SOL,
    you: YOU,
  });
}
export type Call = ReturnType<typeof createCall>;
