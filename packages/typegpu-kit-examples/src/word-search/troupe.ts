// The figures that are up, two at most, with what they do to the paper, the pen and the ears

import { HOLD, type Act, type Body, type Push, type Stagehands } from './acting.ts';
import { ACTS } from './acts.ts';
import { WORDS, type Page, type Word } from './layout.ts';
import { PUSHES } from './sheet.ts';
import type { Stage } from './stage.ts';

/** Steps of the sheet a kick lasts. */
const KICK = 6;
/** Seconds of its act a figure has left once another is called. */
const LEAVE = 1.1;

interface Playing {
  readonly hands: Stagehands;
  /** Its word, as a place in the list, and what it plays there. */
  readonly word: number;
  readonly play: Act['play'];
  readonly film?: Act['film'];
  readonly long: number;
  readonly done: number;
  /** Whether it only joins another's act. */
  readonly guest: boolean;
  t: number;
  /** Cues before this are let go: its act was cut short. */
  from: number;
}

const rest = (): Body => ({
  origin: [0, 0, -9],
  roll: 0,
  scale: 1,
  time: 0,
  reach: 0,
  heart: [0, 0],
  a: [0, 0, 0, 0],
  b: [0, 0, 0, 0],
  aim: [0, 0],
  look: [0, 0],
  walked: 0,
  gaze: 0,
});

const held = (at: [number, number], radius: number, height: number): Push => ({
  at,
  radius,
  height,
  kick: 0,
  left: 0,
});

export function createTroupe({
  stage,
  toss,
  sound,
  pen,
}: Pick<Stagehands, 'toss' | 'sound' | 'pen'> & { readonly stage: Stage }) {
  const bodies = [rest(), rest()];
  const onstage: (Playing | undefined)[] = [undefined, undefined];
  const kicks: Push[] = [];
  const swells: Push[] = [];
  let step = 0;

  const kick = (x: number, y: number, radius: number, strength: number) =>
    void kicks.push({ at: [x, y], radius, height: 0, kick: strength, left: KICK });

  /** What an act may do, with a memory of what it has done. */
  const handsFor = (now: Pick<Playing, 't' | 'from'>): Stagehands => {
    const past = new Set<number>();
    const once = (at: number, does: () => void) => {
      if (now.t < at || at < now.from || past.has(at)) return;
      past.add(at);
      does();
    };
    return {
      swell: (x, y, radius, height) => void swells.push(held([x, y], radius, height)),
      kick,
      once,
      each(from, gap, count, does) {
        for (let i = 0; i < count; i++) once(from + i * gap, () => does(i));
      },
      toss,
      knock: (by) => stage.knock(by),
      sound,
      pen,
      get dt() {
        return step;
      },
    };
  };
  const enter = (slot: number, part: Omit<Playing, 'hands' | 't' | 'from'>, t = -HOLD) => {
    const clock = { t, from: t };
    onstage[slot] = Object.assign(clock, part, { hands: handsFor(clock) });
  };

  return {
    bodies,
    kick,

    /** What each slot shows, by its word. */
    get shown(): (Word | undefined)[] {
      return onstage.map((each) => each && WORDS[each.word]);
    },
    get busy() {
      return onstage.some(Boolean);
    },
    /** Whether everything up has less than `seconds` to go. */
    ending: (seconds: number) => onstage.every((each) => !each || each.t > each.long - seconds),
    /** Whether a word's own figure still has something to show before it is crossed off. */
    performing: (word: number) =>
      onstage.some((each) => each?.word === word && !each.guest && each.t < each.done),
    bodyOf: (word: number) => bodies[onstage.findIndex((each) => each?.word === word)],
    /** The act to look at, the last that began, and its figure. */
    get lead() {
      let slot = -1;
      onstage.forEach((each, i) => {
        if (each && !each.guest && !(each.t > (onstage[slot]?.t ?? Infinity))) slot = i;
      });
      const now = onstage[slot];
      return now && { t: now.t, done: now.done, film: now.film, body: bodies[slot]! };
    },

    /** Calls a word's figure up at `heart`, with its friend if that word has been found. */
    call(word: number, heart: readonly [number, number], found: readonly boolean[]) {
      const act = ACTS[WORDS[word]!];
      // A guest makes room first, then whoever has been up longest
      let slot = onstage.findIndex((each) => !each);
      if (slot < 0) slot = onstage.findIndex((each) => each!.guest);
      if (slot < 0) slot = onstage[0]!.t > onstage[1]!.t ? 0 : 1;
      const body = Object.assign(bodies[slot]!, rest(), { heart: [...heart] });
      enter(slot, { ...act, word, guest: false });

      const { friend, join } = act;
      const other = 1 - slot;
      const before = onstage[other];
      const index = friend ? WORDS.indexOf(friend) : -1;
      const joins = join && found[index] && (!before || before.word === index);
      if (!joins) {
        // Whoever is up already makes way
        if (before && before.t < before.long - LEAVE) {
          before.t = before.from = before.long - LEAVE;
        }
        return;
      }
      if (!before) Object.assign(bodies[other]!, rest(), { heart: [...heart] });
      const guest = {
        word: index,
        play: (own: Body, t: number, on: Page, hands: Stagehands) => join(own, t, on, hands, body),
        film: act.film,
        long: act.long,
        done: Infinity,
        guest: true,
      };
      // One that is up already goes straight to its new part
      enter(other, guest, before ? 0 : -HOLD);
    },

    update(dt: number, page: Page) {
      step = dt;
      swells.length = 0;
      // Guests last, for what they do to the figure they join
      const order = onstage[0]?.guest ? [1, 0] : [0, 1];
      for (const slot of order) {
        const now = onstage[slot];
        if (!now) continue;
        const body = bodies[slot]!;
        now.t += dt;
        if (now.t < 0) continue;
        const { t, long } = now;
        body.time = t;
        // The word's own letters first, then all round it
        const reach = t < 0.2 ? 0.5 : 2.4 + (t - 0.2) * 6.5;
        body.reach = t < long ? reach : 0;
        now.play(body, t, page, now.hands);
        if (t < long + 0.05) continue;
        onstage[slot] = undefined;
        body.reach = 0;
        sound('home');
      }
    },

    /** Sends everyone away at once. */
    clear() {
      onstage.fill(undefined);
      for (const body of bodies) body.reach = 0;
    },

    /** What pushes on the paper now: figures, kicks and the pen's own point. */
    pushes(): Push[] {
      const all = [...swells, ...kicks];
      if (pen[2] < 0.03) all.push(held([pen[0], pen[1]], 0.35, -0.16));
      while (all.length < PUSHES) all.push(held([0, 99], 1, 0));
      return all.slice(0, PUSHES);
    },
    /** Tells how many steps the sheet took with them. */
    pushed(steps: number) {
      const felt = PUSHES - swells.length;
      kicks.forEach((each, i) => {
        if (i < felt) each.left -= steps;
      });
      for (let i = kicks.length - 1; i >= 0; i--) if (kicks[i]!.left <= 0) kicks.splice(i, 1);
    },
  };
}
