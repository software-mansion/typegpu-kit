// Runs the puzzle: who holds the pen, what it draws, and which words are found

import { HOLD } from './acting.ts';
import { ACTS } from './acts.ts';
import type { Sound } from './audio.ts';
import { createHand } from './hand.ts';
import { loopRound, resampled, strikeThrough, type Ink, type Path } from './ink.ts';
import { WORDS, type Page } from './layout.ts';
import type { Stage } from './stage.ts';
import { createTroupe } from './troupe.ts';

/** Marks on the page: a loop and a line for each word, and the line being drawn. */
export const MARKS = WORDS.length * 2 + 1;
const LIVE = WORDS.length * 2;
/** Seconds the hand waits after a visitor's last touch, and how many more after one finds a word. */
const PATIENCE = 4;
const PRAISE = 5;
/** Seconds to reach a word, to draw its loop, to get back to the list and to cross it off there. */
const PACE = { reach: 0.42, loop: 0.75, back: 0.3, strike: 0.28 };
/** How much nearer the view comes for a loop, as a share of the way to the page. */
const CLOSE = 0.42;

const ease = (t: number) => t * t * (3 - 2 * t);

const along = (path: Path, t: number): [number, number] => {
  const at = Math.min(Math.max(t, 0), 1) * (path.length - 1);
  const i = Math.min(Math.floor(at), path.length - 2);
  const [[ax, ay], [bx, by]] = [path[i]!, path[i + 1]!];
  return [ax + (bx - ax) * (at - i), ay + (by - ay) * (at - i)];
};

export function createDirector(options: {
  readonly stage: Stage;
  readonly ink: Ink;
  /** Lays the page out again with new places for the same letters, and returns it. */
  readonly shuffle: () => Page;
  /** Tells the letters which words have been found. */
  readonly release: (found: readonly boolean[], latest?: number) => void;
  /** Sends a ring through the print from a point of the page. */
  readonly ring: (x: number, y: number) => void;
  /** Blows every letter off the page from a point of it. */
  readonly burst: (x: number, y: number) => void;
  readonly sound: (name: Sound) => void;
}) {
  const { stage, ink, shuffle, release, ring, burst, sound } = options;
  const hand = createHand();
  const found = WORDS.map(() => false);
  const loops: Path[] = [];
  const strikes: Path[] = [];
  const drawn = WORDS.map(() => ({ loop: 0, strike: 0, alpha: 1, shown: 1 }));
  let page: Page;
  /** The word the hand is on, and what it does with it. */
  let task: { word: number; does: 'reach' | 'loop' | 'watch' | 'strike' | 'rest'; t: number } = {
    word: 0,
    does: 'loop',
    t: 0,
  };
  let idle = PATIENCE;
  let live: { path: Path; from: [number, number]; fading: number } | undefined;
  let hover: [number, number] | undefined;
  /** The word found last. */
  let latest = 0;
  /** Seconds since every word was out, the page about to start again. */
  let closing = 0;

  /** Whether a visitor has the pen: a pointer left lying on the page does not. */
  const visited = () => idle < PATIENCE && (hover !== undefined || live !== undefined);
  const troupe = createTroupe({
    stage,
    sound,
    pen: hand.tip,
    toss(velocity, turns) {
      if (!visited()) hand.toss(velocity, turns);
    },
  });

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
    latest = word;
    closing = 0;
    for (const lines of drawn) lines.alpha = 1;
    release(found, word);
    const [from, to] = endsOf(word);
    const [x, y] = [(from[0] + to[0]) / 2, (from[1] + to[1]) / 2];
    ring(x, y);
    troupe.call(word, [x, y], found);
  };

  const go = (word: number, does: typeof task.does) => {
    task = { word, does, t: 0 };
  };

  /** Waits with the pen where a word's act wants it. */
  const wait = (word: number) => {
    const body = troupe.bodyOf(word);
    const { lead } = troupe;
    if (!body || !lead) return;
    // Out of the way first, for the word to be read
    const aside = [Math.min(body.heart[0] + 2.4, page.half[0] - 1), body.heart[1] - 1.3, 0.9];
    const at = lead.t > 0 ? ACTS[WORDS[word]!].pen(lead.t, body, page) : aside;
    for (let i = 0; i < 3; i++) hand.goal[i] = at[i]!;
  };

  /** Solves the next word by itself. Returns how firmly the hand holds the pen, 1 while it writes. */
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
      if (lines.loop === 0) sound('pen');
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
      wait(word);
      if (t > ACTS[WORDS[word]!].done + HOLD && !hand.loose) go(word, 'strike');
      return 0;
    }
    if (does === 'strike') {
      const [x, y] = strikes[word]![0]!;
      if (t < PACE.back) {
        hand.goal[0] = x;
        hand.goal[1] = y;
        hand.goal[2] = Math.max(0, 0.6 - t * 1.8);
        return 0.12;
      }
      if (lines.strike === 0) sound('strike');
      lines.strike = Math.min((t - PACE.back) / PACE.strike, 1);
      const at = along(strikes[word]!, lines.strike);
      hand.put(at[0], at[1], 0);
      if (lines.strike >= 1) go(word, 'rest');
      return 1;
    }
    hand.goal[2] = 0.7;
    // Whatever is up has the page to itself until it is nearly done
    if (troupe.ending(1.2)) {
      const next = found.findIndex((each) => !each);
      if (next >= 0) go(next, 'reach');
    }
    return 0;
  };

  /**
   * Once every word is out and crossed off, blows the whole page into the air, where the same
   * letters fall into a new puzzle.
   */
  const renew = (dt: number) => {
    const out = found.every(Boolean) && drawn.every((lines) => lines.strike >= 1);
    if (!out || !troupe.ending(1.3)) return;
    if (closing === 0) sound('rumble');
    closing += dt;
    stage.knock(closing);
    for (const lines of drawn) lines.alpha = Math.max(1 - closing * 2.6, 0);
    if (closing < 0.5) return;
    closing = 0;
    const [x, y] = troupe.lead?.body.heart ?? [0, 0];
    burst(x, y);
    troupe.kick(x, y, 2.6, 520);
    stage.knock(2);
    sound('breach');
    troupe.clear();
    found.fill(false);
    for (const lines of drawn) Object.assign(lines, { loop: 0, strike: 0, alpha: 1 });
    lay(shuffle());
    release(found);
    if (!visited()) hand.toss([-1.2, 1.6, 8.4], 3);
    go(0, 'reach');
  };

  /**
   * Films the hand's own show: close on the loop as it is drawn, back to let the figure out, and
   * the whole page for its word to be crossed off. A visitor gets all of the page, which stays put to be drawn on.
   */
  const film = () => {
    const { goal } = stage;
    const { lead } = troupe;
    let near = 0;
    let [x, y] = [0, 0];
    let orbit = 0;
    const alone = !visited();
    const called = lead && lead.t < 0;
    if (alone && (called || task.does === 'loop' || task.does === 'reach')) {
      near = CLOSE;
      const [from, to] = endsOf(called ? latest : task.word);
      [x, y] = [(from[0] + to[0]) / 2, (from[1] + to[1]) / 2];
    } else if (alone && lead && lead.t < lead.done) {
      const shot = lead.film?.(lead.t);
      // An upright page has its headline across it, which a nearer view would cut
      near = page.upright ? 0 : (shot?.near ?? 0);
      x = lead.body.origin[0];
      y = lead.body.origin[1] + (shot?.up ?? 0) * lead.body.scale;
      orbit = 1;
    }
    // Hardly past the edge of the page
    const [halfX, halfY] = page.half;
    const within = (at: number, half: number) => {
      const most = (half + 2.4) * near;
      return Math.min(Math.max(at, -most), most);
    };
    goal.near = near;
    goal.atX = within(x, halfX);
    goal.atY = within(y, halfY);
    const k = lead ? Math.min(lead.t / lead.done, 1) : 0.5;
    goal.x = (k - 0.5) * 8 * orbit;
    goal.y = Math.sin(k * Math.PI) * -1.6 * orbit;
  };

  /** Loops a word a visitor found. */
  const claim = (word: number) => {
    if (found[word]) return false;
    drawn[word]!.loop = Math.max(drawn[word]!.loop, 0.001);
    answer(word);
    idle = -PRAISE;
    return true;
  };

  return {
    troupe,
    hand,
    lay,
    get found() {
      return found;
    },
    hover(x: number, y: number) {
      hover = [x, y];
      idle = Math.min(idle, 0);
    },
    leave() {
      hover = undefined;
    },

    /** Draws with the visitor's pen. */
    draw(x: number, y: number, start: boolean) {
      idle = Math.min(idle, 0);
      hover = [x, y];
      if (start || !live) {
        live = { path: [[x, y]], from: [x, y], fading: 0 };
        hand.grasp();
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
      let word = page.found(from, to);
      if (word < 0 && path.length > 8) word = page.inside(path);
      if (word >= 0 && claim(word)) {
        live = undefined;
        return true;
      }
      live.fading = 0.001;
      return false;
    },

    /** A tap: on a word of the list calls its figure, found or not, elsewhere the paper gives. */
    tap(x: number, y: number) {
      idle = Math.min(idle, 0);
      const listed = page.list.findIndex(
        (each) => Math.abs(x - each.x) < each.half + 0.15 && Math.abs(y - each.y) < each.em * 0.85,
      );
      if (listed >= 0) {
        if (claim(listed) || troupe.bodyOf(listed)) return;
        // One that is crossed off comes back for more
        answer(listed);
        idle = -PRAISE;
        return;
      }
      troupe.kick(x, y, 0.55, -640);
      sound('tick');
    },

    /** Solves the next word now. */
    next() {
      const word = found.findIndex((each) => !each);
      if (word >= 0) claim(word);
    },

    update(dt: number) {
      const writing = live !== undefined && live.fading === 0;
      // A stroke held still is still a stroke
      if (!writing) idle += dt;
      let firm = 0;
      const visiting = idle < PATIENCE;
      if (visiting) {
        if (hover) [hand.goal[0], hand.goal[1]] = hover;
        hand.goal[2] = writing ? 0 : hover ? 0.32 : 0.9;
        firm = writing ? 1 : 0.3;
        // Let go of, the pen is the page's again
        if (!hover && !live) wait(latest);
        // The hand picks the puzzle up where the visitor leaves it
        const next = found.findIndex((each) => !each);
        go(Math.max(next, 0), 'rest');
      } else firm = solve(dt);

      troupe.update(dt, page);
      drawn.forEach((lines, i) => {
        // Marks the hand is not drawing finish by themselves
        const busy = task.word === i && task.does !== 'rest' && task.does !== 'reach';
        if (!found[i] && visiting) lines.loop = Math.max(lines.loop - dt / 0.2, 0);
        if (found[i] && lines.loop < 1) lines.loop = Math.min(lines.loop + dt / 0.34, 1);
        if (found[i] && !busy && !troupe.performing(i)) {
          if (lines.strike === 0) sound('strike');
          lines.strike = Math.min(lines.strike + dt / PACE.strike, 1);
        }
        // Loops step back while something is up, the last one once its figure is out
        const dim = troupe.busy && (i !== latest || (troupe.lead?.t ?? 0) > 0.9) ? 0.2 : 1;
        lines.shown += (dim - lines.shown) * (1 - Math.exp(-dt * 5));
        ink.show(i, lines.loop, lines.alpha * lines.shown);
        ink.show(WORDS.length + i, lines.strike, lines.alpha);
      });
      if (live && live.fading > 0) {
        live.fading += dt * 2.4;
        if (live.fading >= 1) live = undefined;
      }
      ink.show(LIVE, live ? 1 : 0, live ? 1 - live.fading : 0);
      ink.flush();
      renew(dt);
      film();
      return hand.update(dt, firm);
    },

    /** Starts with a loop nearly closed. */
    begin() {
      go(0, 'loop');
      task.t = PACE.loop * 0.4;
      film();
      stage.cut();
    },
  };
}

function resample(path: Path): Path {
  return path.length > 1 ? resampled(path) : [path[0]!, path[0]!];
}

export type Director = ReturnType<typeof createDirector>;
