// How everyone on the call behaves: who has the floor, what they say, where they look, and how
// well they are connected. No GPU here.

import { clock } from '@typegpu/kit';
import { BACK, BO, CAST, FERN, GERDA, GRUMBLE, MUTTER, OLIVE, OPENING } from './cast.ts';

/** How far out a whole body has formed, in tile heights. */
const WHOLE = 2.6;
/** How far a line's front runs over the body in a second. */
const SPREAD = 1.5;
/** Cell sizes a bad connection steps through, against a good one's. */
const LEVELS = [1, 1.4, 1.9, 2.6, 3.6];
/** Seconds after which a body that was blown away forms again. */
const EMPTY = 1.5;
/** Tile heights past which nothing of a tile is left to reach. */
const FAR = 9;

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
  /** Its words, and how many are said so far. */
  words: readonly string[];
  said: number;
  muted: boolean;
  wasMuted: boolean;
  /** How far the line has spread and the body has formed, in tile heights. */
  reach: number;
  formed: number;
  forming: number;
  /** Seconds since it was blown away, or -1. */
  blown: number;
  loud: number;
  /** How close the camera is to the mouth, 0 to 1, and where it is headed. */
  close: number;
  closer: number;
  slide: number;
  /** How bad the connection is, 0 to 1, and what it drifts back to. */
  lag: number;
  lagged: number;
  replied: number;
  /** Whether Olive's hands are up, and seconds until a blast reaches someone late, or -1. */
  raised: boolean;
  due: number;
  readonly seen: { x: number; y: number; at: number }[];
  nextBlink: number;
}

export interface Events {
  /** A word was said. */
  word?(who: number, word: string): void;
  /** A point under a member's tile, on the page in pixels. */
  under?(who: number): [number, number];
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
    open: i === GERDA ? 0.6 : 0,
    blink: 0,
    temper: i === GERDA ? 0.6 : 0,
    act: i === OLIVE ? 1 : 0,
    extra: 0,
    line: i === BO ? MUTTER : i === GERDA ? OPENING : member.replies[0]!,
    before: MUTTER,
    since: -1,
    words: [],
    said: 9,
    muted: i === BO,
    wasMuted: i === BO,
    reach: FAR,
    formed: WHOLE,
    forming: 1.05,
    blown: -1,
    loud: 0,
    close: i === GERDA ? 1 : 0,
    closer: 0,
    slide: 0,
    lag: 0,
    lagged: 0,
    replied: 0,
    raised: true,
    due: -1,
    seen: [],
    nextBlink: 1 + i * 0.7,
  }));

  const state = {
    people,
    /** Whoever has the floor, or -1 for a grid of equals. */
    hero: GERDA,
    /** Whose words the captions read, or -1 for nobody's. */
    speaker: GERDA,
    time: 0,
    /** Whose tile shows the picture under its glyphs, and for how long already. */
    bare: { who: -1, since: 0 },
    /** How hard the page shakes. */
    shake: 0,
    /** How far the page has leaned aside for a shared screen, and where that is headed. */
    sharing: 0,
    shared: false,
    /** Whether any of a shared screen shows. */
    get sharable() {
      return state.sharing > 0.01;
    },
    /** Where a roar came from on the page, in pixels. */
    blast: [0, 0] as [number, number],
    /** Whose mic to show large, for how long already, and whether it is stuck. */
    mic: { who: -1, since: 0, stuck: false },
    /** Seconds since you left, or -1 while you are here. */
    left: -1,
  };

  const say = (who: number, line: string) => {
    const person = people[who]!;
    // A mic that was just switched has the line before it still on the body
    if (person.reach > 0) {
      person.before = person.line;
      person.wasMuted = person.muted;
    }
    person.line = person.muted ? GRUMBLE : line;
    person.words = person.line.trim().split(' ');
    person.since = 0;
    person.said = 0;
    person.reach = 0;
    state.speaker = who;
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
    state.mic = { who, since: 0, stuck: false };
    events.mute?.(who, on);
  };

  return Object.assign(state, {
    say,
    mute,

    /** Leaves nothing of a body but its beak or face, then lets it form again from its mouth. */
    form(who: number, pace = 1.05) {
      const person = people[who]!;
      Object.assign(person, { formed: 0, forming: pace, blown: -1, closer: 0 });
    },
    /** Shows nothing but a mouth, close up, with `line` ready on it. */
    cue(who: number, line: string) {
      const person = people[who]!;
      Object.assign(person, { line, formed: 0, forming: 0, blown: -1, since: -1, reach: FAR });
      person.said = 0;
      person.close = person.closer = 1;
      state.hero = who;
      state.speaker = who;
    },
    /** Has a member fight a mic that will not come on. */
    fumble(who: number) {
      state.mic = { who, since: 0, stuck: true };
    },
    /** Blows a body's letters away from whoever roared. */
    blow(who: number, from: readonly [number, number]) {
      state.blast = [...from];
      people[who]!.due = CAST[who]!.late;
    },
    /** Lets a body's letters rise off it, for the next to begin. */
    crumble(who: number) {
      state.blast = events.under?.(who) ?? [0, 0];
      people[who]!.blown = 0;
    },
    /** Has a member shut its eyes for a moment. */
    blink(who: number) {
      const person = people[who]!;
      Object.assign(person, { blink: 1, nextBlink: state.time + 2 });
    },
    /** Sets how bad a connection is until it recovers, 0 to 1. */
    connect(who: number, lag: number) {
      people[who]!.lagged = lag;
    },
    /** Wipes a member's glyphs aside and back, to show what they are matched to. */
    uncover(who: number) {
      state.bare = { who, since: 0 };
    },
    /** Shakes the page, `hard` from 0 to 1. */
    jolt(hard: number) {
      state.shake = hard;
    },

    /** Puts everybody back together, whatever became of them. */
    gather() {
      for (const person of people) {
        person.blown = person.due = -1;
        if (person.forming === 0) person.forming = 1.05;
        person.lagged = 0;
        person.closer = 0;
      }
    },
    /** Comes back after leaving, to a call that has to form again. */
    rejoin() {
      state.left = -1;
      people.forEach((person, who) => {
        if (who !== FERN) Object.assign(person, { blown: -1, formed: 0, forming: 1.05 });
      });
      say(GERDA, BACK);
    },

    /** The next line a member says when asked. */
    reply(who: number) {
      const person = people[who]!;
      const { replies } = CAST[who]!;
      const line = replies[person.replied % replies.length]!;
      if (!person.muted) person.replied++;
      say(who, line);
      if (who === FERN) person.extra = 1.4;
      if (who === OLIVE) person.raised = person.replied % 3 !== 0;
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
      state.mic.since += dt;
      state.bare.since += dt;
      const { time } = state;
      state.shake *= Math.exp(-3.2 * dt);
      state.sharing =
        clock.ease(dt, 4.5) * ((state.shared ? 1 : 0) - state.sharing) + state.sharing;

      people.forEach((person, who) => {
        const member = CAST[who]!;
        const speaking = person.since >= 0;
        if (speaking) {
          person.since += dt;
          const { words } = person;
          const said = Math.min(Math.floor(person.since * member.pace) + 1, words.length);
          if (said > person.said) {
            person.said = said;
            events.word?.(who, words[said - 1]!);
          }
          if (person.since * member.pace > words.length + 0.4) person.since = -1;
        }
        // The mouth opens with each word, and wider on a loud one
        const beat = speaking ? Math.abs(Math.sin(person.since * member.pace * Math.PI * 1.02)) : 0;
        const wide = speaking ? 0.28 + 0.72 * beat : person.closer * 0.6;
        person.open += (wide - person.open) * clock.ease(dt, 26);
        person.loud += ((speaking ? 1 : 0) - person.loud) * clock.ease(dt, 7);
        person.reach = Math.min(person.reach + dt * SPREAD * (0.35 + person.reach), FAR);
        // Letters gather pace on their way out, so the mouth is there well before the feet
        const forming = person.forming * (0.32 + person.formed * 0.85);
        person.formed = Math.min(person.formed + dt * forming, FAR);
        person.close += (person.closer - person.close) * clock.ease(dt, 2.6);
        if (person.due >= 0) {
          person.due -= dt;
          if (person.due < 0) person.blown = 0;
        }
        if (person.blown >= 0) person.blown += dt;
        if (person.blown > EMPTY && state.left < 0) {
          Object.assign(person, { blown: -1, formed: 0, forming: 1.6 });
        }
        person.slide += dt * (speaking ? 2.4 : who === FERN ? 0 : 0.12);

        // Whoever is late sees where the pointer was
        const [x, y] = who === FERN ? [0, 0] : watch(who);
        person.seen.push({ x, y, at: time });
        while (person.seen.length > 1 && person.seen[1]!.at <= time - member.late) {
          person.seen.shift();
        }
        // Nobody tips their head so far that their eyes are lost
        const { x: right, y: below } = person.seen[0]!;
        const target = { x: right, y: Math.min(Math.max(below, -0.4), 0.8) };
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
          who === BO
            ? person.loud
            : who === OLIVE
              ? Number(person.raised)
              : who === FERN
                ? person.extra
                : 0;
        person.act += (act - person.act) * ease;
        person.extra = Math.max(person.extra - dt * 0.35, 0);
        person.lag +=
          (person.lagged - person.lag) * clock.ease(dt, person.lagged > person.lag ? 9 : 5);
      });
    },
  });
}
export type Call = ReturnType<typeof createCall>;
