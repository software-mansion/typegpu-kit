import { CLOSE, NOISY, pages } from './pages.ts';
import { CELLS, depth, KLEIN_X, KLEIN_Y, type Point } from './plane.ts';
import { cell, neighbours, same, type Place, type Travel } from './travel.ts';

/** Seconds of each beat. */
const BEATS = { dwell: 0.95, close: 0.3, peace: 0.6, second: 0.28, open: 1.6 };
/** How far neighbours close in, as a hyperbolic distance: most of the way, with room to read them. */
const PULL = 0.5;
/** Seconds without a touch before the story goes on by itself. */
const PATIENCE = 4;
/** Turns between one music page's direction and the next: across, and never the same twice. */
const TURNS = 0.5 + 0.117;
/** How far out in the disk the music starts: nearer the first time, then almost at the rim. */
const FIRST_OUT = 0.955;
const FAR_OUT = 0.978;
/** What the headline says once two more tabs are open, a line a round. */
const REMARKS = ['I closed ONE.', 'Again?!', 'Who keeps opening these?', 'This is fine.'];
/** How far away the music is lost, as a hyperbolic distance. */
const LOST = 12;
const REST: Point = [0, 0];

/** 0 to 1 with a wobble past it. */
const spring = (t: number) => 1 - Math.exp(-8.5 * t) * Math.cos(13 * t);

type Phase = 'seek' | 'dwell' | 'close' | 'peace' | 'open' | 'rest';

/** Where the close button is in the page's own frame of the disk, with `gap` round each page. */
export function closeAt(gap: number): Point {
  const [x, y] = [(CLOSE.x * 2 - 1) * (KLEIN_X - gap), (1 - CLOSE.y * 2) * (KLEIN_Y - gap)];
  const half = 1 + Math.sqrt(1 - x * x - y * y);
  return [x / half, y / half];
}

/** Which page plays the music, which one is closing, and what happens when nobody touches. */
export function createStory(
  travel: Travel,
  options: { speed: () => number; gap: () => number; onPop: (open: boolean) => void },
) {
  // A small congruential generator, so the same pages open on every run
  let seed = 20;
  const any = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return Math.floor((seed / 2 ** 32) * pages.length);
  };
  const cells = Uint32Array.from({ length: CELLS }, any);
  let phase: Phase = 'seek';
  let since = 0;
  let idle = PATIENCE;
  let bearing = 0.09;
  let closed = 0;
  let extra = 0;
  let loud = 1;
  let dirty = true;
  /** Whether the page being closed is the one that plays. */
  let caught = false;
  /** Seconds since the count changed, and whether a second tab has still to open. */
  let still = 9;
  let owed = false;
  let played = 0;

  const enter = (next: Phase) => {
    phase = next;
    since = 0;
  };
  /** Shows another page in a place's cell. */
  const deal = (place: Place) => {
    const near = neighbours(place);
    const taken = new Set(
      [place, ...near, ...near.flatMap(neighbours)].map((at) => cells[cell(at)]),
    );
    let next = any();
    while (taken.size < pages.length && taken.has(next)) next = (next + 1) % pages.length;
    cells[cell(place)] = next;
    dirty = true;
  };
  /** Shows no page twice near a place, but leaves the pages in plain sight as they are. */
  const vary = (place: Place, sight: number) => {
    const near = neighbours(place);
    // Two steps out and back is the page itself, so each cell counts once
    const spots = new Map(
      [place, ...near, ...near.flatMap(neighbours)].map((at) => [cell(at), at] as const),
    );
    const seen = new Set<number>();
    for (const [at, spot] of spots) {
      const page = cells[at]!;
      if (seen.has(page) && depth(travel.at(spot)) > sight) {
        const free = pages.findIndex((_, i) => !seen.has((i + page) % pages.length));
        cells[at] = (free + page) % pages.length;
        dirty = true;
      }
      seen.add(cells[at]!);
    }
  };
  vary(travel.pageAt(REST), 0);
  const playElsewhere = () => {
    bearing += TURNS;
    const angle = bearing * 2 * Math.PI;
    const out = played === 0 ? FIRST_OUT : FAR_OUT;
    const place = travel.pageAt([Math.cos(angle) * out, Math.sin(angle) * out]);
    travel.mark('music', place);
    cells[cell(place)] = NOISY[played % NOISY.length]!;
    played += 1;
    dirty = true;
    vary(place, 2.6);
  };
  playElsewhere();

  const count = (by: number) => {
    extra += by;
    still = 0;
  };
  /** Opens a page in a place's cell. */
  const open = (name: string, place: Place) => {
    travel.mark(name, place);
    deal(place);
    count(1);
    options.onPop(true);
  };
  /** The second new tab takes the cell below the first. */
  const openSecond = () => {
    if (!owed) return;
    owed = false;
    open('second', neighbours(travel.marked('hole')!)[3]!);
    if (caught) playElsewhere();
  };
  /** Ends the opening, however far it got. */
  const settle = () => {
    openSecond();
    travel.forget('hole');
    travel.forget('second');
  };

  const close = (place: Place) => {
    caught = same(place, travel.marked('music'));
    travel.mark('hole', place);
    closed += 1;
    count(-1);
    options.onPop(false);
    enter('close');
  };

  return {
    cells,
    /** Whether `cells` changed since the last call. */
    takeDirty() {
      const was = dirty;
      dirty = false;
      return was;
    },
    get open() {
      return 2 ** 32 + extra;
    },
    get closed() {
      return closed;
    },
    /** 1 as the count changes, then falling to 0. */
    get flash() {
      return still < 2 ? Math.exp(-still * 3.2) : 0;
    },
    get loud() {
      return loud;
    },
    /** What the headline says about the music. */
    get line() {
      if (caught && (phase === 'close' || phase === 'peace' || owed)) return 'Ah. Silence.';
      if (caught && phase === 'open') return REMARKS[(played - 2) % REMARKS.length]!;
      if (depth(travel.where('music')) < 0.35) return 'Found it!';
      return 'Which one is playing music?';
    },
    /** Tabs opened by closing others. */
    get opened() {
      return extra + closed;
    },
    /** Someone touched it. */
    touch() {
      idle = 0;
      if (phase === 'seek' || phase === 'dwell') enter('rest');
    },
    /** A tap: closes the page in the middle or by its button, or brings a page to the middle. */
    tap(point: Point) {
      if (phase === 'close' || phase === 'peace') return;
      if (phase === 'open') settle();
      const { local, ...place } = travel.pageAt(point);
      travel.mark('goal', place);
      const [x, y] = closeAt(options.gap());
      const near = Math.hypot(local[0] - x, local[1] - y) < 0.07;
      const middle = depth(travel.where('goal'));
      if (middle < 0.45 || (near && middle < 2)) close(place);
      else enter('seek');
    },
    /** A tap on the pin: brings the page that plays to the middle. */
    tapMusic() {
      if (phase === 'close' || phase === 'peace') return;
      if (phase === 'open') settle();
      travel.mark('goal', travel.marked('music')!);
      enter('seek');
    },
    /** Moves on by `dt`. */
    update(dt: number) {
      idle += dt;
      since += dt;
      still += dt;
      const goal = idle < PATIENCE ? 'goal' : 'music';
      if (phase === 'rest' && idle >= PATIENCE) enter('seek');
      if (phase === 'seek' && travel.marked(goal)) {
        const at = travel.where(goal);
        const far = depth(at);
        const start = Math.min(1, since / 0.7);
        const speed = Math.min(2.5, far * 3.2) * options.speed() * start * start;
        if (far > 1e-4) travel.pull(at, REST, Math.min(1, (speed * dt) / far));
        if (far < 0.03) enter(goal === 'music' ? 'dwell' : 'rest');
      }
      // Someone who flings far from the music finds it on the rim again, before rounding loses it
      if (depth(travel.where('music')) > LOST) playElsewhere();
      const music = travel.marked('music')!;
      if (phase === 'dwell' && since > BEATS.dwell) close(music);
      if (phase === 'close' && since > BEATS.close) enter('peace');
      if (phase === 'peace' && since > BEATS.peace) {
        open('hole', travel.marked('hole')!);
        owed = true;
        enter('open');
      }
      if (phase === 'open' && since > BEATS.second) openSecond();
      if (phase === 'open' && since > BEATS.open) {
        settle();
        enter(idle < PATIENCE ? 'rest' : 'seek');
      }
      const quiet = caught && (phase === 'close' || phase === 'peace' || owed);
      loud += ((quiet ? 0 : 1) - loud) * Math.min(1, dt * (quiet ? 14 : 7));
    },
    /** The pages opening and closing now: how far neighbours close in, and the pages' sizes. */
    holes() {
      const shut = Math.min(1, since / BEATS.close) ** 2;
      if (phase === 'close') return { pull: PULL * shut, grow: 1 - shut, second: 1 };
      if (phase === 'peace') return { pull: PULL, grow: 0, second: 1 };
      if (phase === 'open') {
        const fade = Math.max(0, 1 - since / BEATS.open);
        const up = 1 + (spring(since) - 1) * Math.min(1, fade * 3);
        const after = since - BEATS.second;
        const later = owed ? 1 : 1 + (spring(Math.max(0, after)) - 1) * Math.min(1, fade * 3);
        return { pull: PULL * (1 - up), grow: up, second: later };
      }
      return { pull: 0, grow: 1, second: 1 };
    },
    /** The idle cursor over the disk: 0 as it sets out to 1 on the close button, and its press. */
    cursor() {
      if (idle < PATIENCE) return { shown: 0, travel: 0, press: 0 };
      if (phase === 'dwell') {
        const t = Math.min(1, since / (BEATS.dwell - 0.2));
        return {
          shown: Math.min(1, t * 4),
          travel: 1 - (1 - t) ** 3,
          press: since > BEATS.dwell - 0.12 ? 1 : 0,
        };
      }
      if (phase === 'close') return { shown: 1, travel: 1, press: 1 - since / BEATS.close };
      if (phase === 'peace') return { shown: 1, travel: 1, press: 0 };
      if (phase === 'open') return { shown: Math.max(0, 1 - since * 3), travel: 1, press: 0 };
      return { shown: 0, travel: 0, press: 0 };
    },
  };
}
