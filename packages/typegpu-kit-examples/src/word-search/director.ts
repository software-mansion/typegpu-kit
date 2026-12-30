// Runs the page: who holds the pen, which words are found, and which figures are up

import { ACTS, type Act, type Body, type Push } from './acts.ts';
import type { Sound } from './audio.ts';
import { createHand } from './hand.ts';
import { loopRound, resampled, strikeThrough, type Ink, type Path } from './ink.ts';
import { WORDS, type Page, type Word } from './layout.ts';
import { PUSHES } from './sheet.ts';
import type { Stage } from './stage.ts';

/** Marks on the page: a loop and a line for each word, and the line being drawn. */
export const MARKS = WORDS.length * 2 + 1;
const LIVE = WORDS.length * 2;
/** Seconds the hand waits after a visitor's last touch. */
const PATIENCE = 4;
/** Seconds to draw a loop, to cross a word off, and between a word and the next. */
const PACE = { loop: 0.85, strike: 0.28, reach: 0.55, rest: 0.5 };

const rest = (): Body => ({
  origin: [0, 0, -9],
  roll: 0,
  scale: 1,
  time: 0,
  reach: 0,
  heart: [0, 0],
  a: [0, 0, 0, 0],
  b: [0, 0, 0, 0],
});

interface Playing {
  /** Its word, as a place in the list, and what it plays there. */
  readonly word: number;
  readonly play: Act['play'];
  readonly long: number;
  readonly done: number;
  /** Whether it only joins another's act. */
  readonly guest: boolean;
  t: number;
  readonly past: Set<number>;
  crossed: boolean;
}

const ease = (t: number) => t * t * (3 - 2 * t);

const along = (path: Path, t: number): [number, number] => {
  const at = Math.min(Math.max(t, 0), 1) * (path.length - 1);
  const i = Math.min(Math.floor(at), path.length - 2);
  const [[ax, ay], [bx, by]] = [path[i]!, path[i + 1]!];
  return [ax + (bx - ax) * (at - i), ay + (by - ay) * (at - i)];
};

const push = (at: [number, number], radius: number, height: number, kick: number): Push => ({
  at,
  radius,
  height,
  kick,
});

const fresh = () => ({ t: 0, past: new Set<number>(), crossed: false });

export function createDirector(options: {
  readonly stage: Stage;
  readonly ink: Ink;
  /** Lays the page out again with new places for the same letters, and returns it. */
  readonly shuffle: () => Page;
  /** Tells the letters which words have been found. */
  readonly release: (found: readonly boolean[]) => void;
  readonly sound: (name: Sound) => void;
}) {
  const { stage, ink, shuffle, release, sound } = options;
  const hand = createHand();
  const bodies = [rest(), rest()];
  const playing: (Playing | undefined)[] = [undefined, undefined];
  const found = WORDS.map(() => false);
  const loops: Path[] = [];
  const strikes: Path[] = [];
  const drawn = WORDS.map(() => ({ loop: 0, strike: 0, alpha: 1 }));
  const kicks: { push: Push; left: number }[] = [];
  const swells: Push[] = [];
  let page: Page;
  /** The word the hand is on, and what it does with it. */
  let task: { word: number; does: 'reach' | 'loop' | 'watch' | 'strike' | 'rest'; t: number } = {
    word: 0,
    does: 'loop',
    t: 0,
  };
  let idle = 0;
  let live: { path: Path; from: [number, number]; fading: number } | undefined;
  let hover: [number, number] | undefined;
  let finale = 0;

  const lay = (next: Page) => {
    page = next;
    page.words.forEach((_, i) => {
      loops[i] = loopOf(i);
      ink.trace(i, loops[i]!, i + 1);
      strikes[i] = strikeThrough(page.list[i]!, i + 2);
      ink.trace(WORDS.length + i, strikes[i]!, i + 3);
    });
  };
  const endsOf = (word: number) => {
    const { column, row, dx, dy, length } = page.words[word]!;
    return [
      page.middleOf(column, row),
      page.middleOf(column + dx * (length - 1), row + dy * (length - 1)),
    ] as const;
  };
  const loopOf = (word: number) => {
    const [from, to] = endsOf(word);
    // Drawn the right way up, whichever way the word reads
    const flip = to[0] < from[0] - 0.01;
    return loopRound(flip ? to : from, flip ? from : to, page.grid.pitch * 0.72, word + 1);
  };
  /** The page answers: the word's figure comes up from its loop. */
  const answer = (word: number) => {
    found[word] = true;
    release(found);
    const [from, to] = endsOf(word);
    const act = ACTS[WORDS[word]!];
    // A guest makes room first, then whoever has been up longest
    let slot = playing.findIndex((each) => !each);
    if (slot < 0) slot = playing.findIndex((each) => each!.guest);
    if (slot < 0) slot = playing[0]!.t > playing[1]!.t ? 0 : 1;
    const body = Object.assign(bodies[slot]!, rest());
    const heart: [number, number] = [(from[0] + to[0]) / 2, (from[1] + to[1]) / 2];
    body.heart = heart;
    playing[slot] = {
      ...fresh(),
      word,
      play: act.play,
      long: act.long,
      done: act.done,
      guest: false,
    };

    const { friend, join } = act;
    const other = 1 - slot;
    const index = friend ? WORDS.indexOf(friend) : -1;
    if (!join || index < 0 || !found[index] || playing[other]) return;
    Object.assign(bodies[other]!, rest(), { heart: [...heart] });
    playing[other] = {
      ...fresh(),
      word: index,
      play: (guest, t, on, hands) => join(guest, t, on, hands, body),
      long: act.long,
      done: Infinity,
      guest: true,
    };
  };

  const act = (slot: number, dt: number) => {
    const now = playing[slot];
    const body = bodies[slot]!;
    if (!now) return;
    now.t += dt;
    const { t } = now;
    const { long, done, play } = now;
    body.time = t;
    body.reach = t < long ? 1.8 + t * 5 : 0;
    play(body, t, page, {
      swell: (x, y, radius, height) => void swells.push(push([x, y], radius, height, 0)),
      kick: (x, y, radius, strength) =>
        void kicks.push({ push: push([x, y], radius, 0, strength), left: 0.05 }),
      once(at, does) {
        if (t < at || now.past.has(at)) return;
        now.past.add(at);
        does();
      },
      toss: (velocity, turns) => {
        if (!hover && !live) hand.toss(velocity, turns);
      },
      knock: (by) => stage.knock(by),
      sound,
      pen: hand.tip,
      dt,
    });
    if (t > done && !now.crossed) {
      now.crossed = true;
      if (idle < PATIENCE || task.word !== now.word) drawn[now.word]!.strike ||= 0.001;
    }
    if (t >= long + 0.05) {
      playing[slot] = undefined;
      body.reach = 0;
      sound('home');
    }
  };

  const go = (word: number, does: typeof task.does) => {
    task = { word, does, t: 0 };
  };

  /** Solves the next word by itself. */
  const solve = (dt: number) => {
    task.t += dt;
    const { word, does, t } = task;
    const lines = drawn[word]!;
    if (does === 'reach') {
      const [x, y] = loops[word]![0]!;
      hand.goal[0] = x;
      hand.goal[1] = y;
      hand.goal[2] = Math.max(0, 0.7 - t * 1.6);
      if (hand.loose) task.t = 0;
      else if (t > PACE.reach) go(word, 'loop');
      return 0;
    }
    if (does === 'loop') {
      if (t === dt || lines.loop === 0) sound('pen');
      lines.loop = Math.min(ease(Math.min(t / PACE.loop, 1)), 1);
      const [x, y] = along(loops[word]!, lines.loop);
      hand.put(x, y, 0);
      if (t >= PACE.loop) {
        answer(word);
        go(word, 'watch');
      }
      return 1;
    }
    if (does === 'watch') {
      const up = playing.findIndex((each) => each?.word === word);
      if (up >= 0) {
        const wait = ACTS[WORDS[word]!].pen(t, bodies[up]!, page);
        for (let i = 0; i < 3; i++) hand.goal[i] = wait[i]!;
      }
      if (t > ACTS[WORDS[word]!].done && !hand.loose) go(word, 'strike');
      return 0;
    }
    if (does === 'strike') {
      const [x, y] = strikes[word]![0]!;
      const start = 0.42;
      if (t < start) {
        hand.goal[0] = x;
        hand.goal[1] = y;
        hand.goal[2] = Math.max(0, 0.6 - t * 1.8);
        return 0.12;
      }
      if (lines.strike === 0) sound('strike');
      lines.strike = Math.min((t - start) / PACE.strike, 1);
      const at = along(strikes[word]!, lines.strike);
      hand.put(at[0], at[1], 0);
      if (lines.strike >= 1) go(word, 'rest');
      return 1;
    }
    hand.goal[2] = 0.7;
    // Whatever is up has the page to itself until it is nearly done
    if (t > PACE.rest * 0.4 && playing.every((each) => !each || each.t > each.long - 1)) {
      const next = found.findIndex((each) => !each);
      if (next >= 0) go(next, 'reach');
    }
    return 0;
  };

  /** Clears the marks and sets the same letters into a new puzzle once every word is out. */
  const renew = (dt: number) => {
    if (found.some((each) => !each) || playing.some(Boolean)) return;
    finale += dt;
    for (const lines of drawn) lines.alpha = Math.max(1 - Math.max(finale - 0.7, 0) * 1.6, 0);
    if (finale < 1.5) return;
    finale = 0;
    found.fill(false);
    for (const lines of drawn) Object.assign(lines, { loop: 0, strike: 0, alpha: 1 });
    lay(shuffle());
    release(found);
    kicks.push({ push: push([0, 0], 3, 0, 260), left: 0.05 });
    go(0, 'reach');
  };

  /** Loops a word a visitor found, from as much of it as they drew. */
  const claim = (word: number, from = 0) => {
    if (found[word]) return false;
    drawn[word]!.loop = Math.max(drawn[word]!.loop, from, 0.001);
    answer(word);
    return true;
  };

  return {
    bodies,
    hand,
    lay,
    get found() {
      return found;
    },
    /** What each slot shows, by its word. */
    get shown(): (Word | undefined)[] {
      return playing.map((each) => each && WORDS[each.word]);
    },

    hover(x: number, y: number) {
      hover = [x, y];
      idle = 0;
    },
    leave() {
      hover = undefined;
      idle = Math.max(idle, PATIENCE - 1);
    },

    /** Draws with the visitor's pen. */
    draw(x: number, y: number, start: boolean) {
      idle = 0;
      hover = [x, y];
      if (start || !live) {
        live = { path: [[x, y]], from: [x, y], fading: 0 };
        sound('pen');
      }
      const [lastX, lastY] = live.path.at(-1)!;
      if (Math.hypot(x - lastX, y - lastY) > 0.05) live.path.push([x, y]);
      ink.trace(LIVE, resample(live.path), 1);
    },

    /** Ends the line. Returns whether it found a word. */
    lift() {
      if (!live) return false;
      const { path, from } = live;
      const to = path.at(-1)!;
      let word = page.found(page.cellAt(...from), page.cellAt(...to));
      if (word < 0 && path.length > 8) word = page.inside(path);
      if (word >= 0 && claim(word)) {
        live = undefined;
        return true;
      }
      live.fading = 0.001;
      return false;
    },

    /** A tap: on a word of the list the pen finds it, elsewhere the paper gives. */
    tap(x: number, y: number) {
      idle = 0;
      const listed = page.list.findIndex(
        (each) => Math.abs(x - each.x) < each.half + 0.15 && Math.abs(y - each.y) < each.em * 0.85,
      );
      if (listed >= 0 && claim(listed)) return;
      kicks.push({ push: push([x, y], 0.55, 0, -640), left: 0.05 });
      sound('tick');
    },

    /** Solves the next word now. */
    next() {
      const word = found.findIndex((each) => !each);
      if (word >= 0) claim(word);
    },

    update(dt: number) {
      swells.length = 0;
      idle += dt;
      let firm = 0;
      const visiting = idle < PATIENCE;
      if (visiting && hover) {
        hand.goal[0] = hover[0];
        hand.goal[1] = hover[1];
        hand.goal[2] = live && live.fading === 0 ? 0 : 0.32;
        firm = live && live.fading === 0 ? 1 : 0.3;
        // The hand picks the puzzle up where the visitor leaves it
        const next = found.findIndex((each) => !each);
        go(Math.max(next, 0), next < 0 ? 'rest' : 'reach');
      } else if (!visiting || !hover) firm = solve(dt);

      playing.forEach((_, slot) => act(slot, dt));
      drawn.forEach((lines, i) => {
        // Marks the hand is not drawing finish by themselves
        if (found[i] && lines.loop < 1) lines.loop = Math.min(lines.loop + dt / 0.34, 1);
        if (lines.strike > 0 && lines.strike < 1 && !(task.word === i && task.does === 'strike')) {
          lines.strike = Math.min(lines.strike + dt / PACE.strike, 1);
        }
        ink.show(i, lines.loop, lines.alpha);
        ink.show(WORDS.length + i, lines.strike, lines.alpha);
      });
      if (live && live.fading > 0) {
        live.fading += dt * 2.4;
        if (live.fading >= 1) live = undefined;
      }
      ink.show(LIVE, live ? 1 : 0, live ? 1 - live.fading : 0);
      ink.write();
      renew(dt);
      return hand.update(dt, firm);
    },

    /** What pushes on the paper now: figures, kicks and the pen's own point. */
    pushes(dt: number): Push[] {
      const all = [...swells];
      for (const kick of kicks) {
        all.push(kick.push);
        kick.left -= dt;
      }
      for (let i = kicks.length - 1; i >= 0; i--) if (kicks[i]!.left <= 0) kicks.splice(i, 1);
      if (hand.tip[2] < 0.03) all.push(push([hand.tip[0], hand.tip[1]], 0.35, -0.16, 0));
      while (all.length < PUSHES) all.push(push([0, 99], 1, 0, 0));
      return all.slice(0, PUSHES);
    },

    /** Starts with a loop nearly closed. */
    begin() {
      go(0, 'loop');
      task.t = PACE.loop * 0.62;
      drawn[0]!.loop = 0.3;
    },
  };
}

function resample(path: Path): Path {
  return path.length > 1 ? resampled(path) : [path[0]!, path[0]!];
}

export type Director = ReturnType<typeof createDirector>;
