// The figures that are up, two at most, with what they do to the paper, the pen and the ears

import type { Act, Body, Push, Stagehands } from './acting.ts';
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
  const handsFor = (now: { readonly t: number }): Stagehands => {
    const past = new Set<number>();
    const once = (at: number, does: () => void) => {
      if (now.t < at || past.has(at)) return;
      past.add(at);
      does();
    };
    return {
      swell: (x, y, radius, height) => void swells.push(held([x, y], radius, height)),
      kick,
      once,
      each(from, gap, count, does) {
        for (let i = 0; i < count && now.t >= from + i * gap; i++) {
          const at = from + i * gap;
          if (past.has(at)) continue;
          past.add(at);
          does(i);
        }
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
  const enter = (slot: number, part: Omit<Playing, 'hands' | 't'>) => {
    const clock = { t: 0 };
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
      // Whoever is up already makes way
      const before = onstage[other];
      if (before) before.t = Math.max(before.t, before.long - LEAVE);
      const index = friend ? WORDS.indexOf(friend) : -1;
      if (!join || index < 0 || !found[index] || onstage[other]) return;
      Object.assign(bodies[other]!, rest(), { heart: [...heart] });
      enter(other, {
        word: index,
        play: (guest, t, on, hands) => join(guest, t, on, hands, body),
        film: act.film,
        long: act.long,
        done: Infinity,
        guest: true,
      });
    },

    update(dt: number, page: Page) {
      step = dt;
      swells.length = 0;
      onstage.forEach((now, slot) => {
        if (!now) return;
        const body = bodies[slot]!;
        now.t += dt;
        const { t, long } = now;
        body.time = t;
        // The word's own letters first, then all round it
        const reach = t < 0.2 ? 0.5 : 2.4 + (t - 0.2) * 6.5;
        body.reach = t < long ? reach : 0;
        now.play(body, t, page, now.hands);
        if (t < long + 0.05) return;
        onstage[slot] = undefined;
        body.reach = 0;
        sound('home');
      });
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
