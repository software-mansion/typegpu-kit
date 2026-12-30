import type { Noise } from './audio.ts';
import type { Market } from './market.ts';
import { LANDS, STAMPED } from './fish.ts';
import { AWAY, type StageView } from './stage.ts';
import type { Pouring } from './water.ts';

/** Seconds after the last touch until the show goes on by itself. */
const ALONE = 7;
const SUPPORT = 2.3;
/** Seconds a purchase pours, which lets in about 700 000 litres. */
const POUR = 1.1;
/** Seconds between sales that still count as a run on the pool. */
const STREAK = 4;
/** Seconds after the crash that the dam gives way. */
export const BREAKS = 0.42;
/** Seconds after the crash that the whale shuts its eyes, and how long it does. */
const BLINKS = 1.75;
const BLINK = 0.42;
/** Seconds after the crash that it says so. */
const HOLDS = 3;
/** Least height of the whale's middle, on the bed of the drained lake. */
const STRANDED = 0.7;
/** Litres that a whale needs. */
const ENOUGH = 1_000_000;
/** Seconds of a round of the show. */
const ROUND = 15.6;

/** Where the ridge at the back gives way over the valleys. */
const RIDGE: readonly Pouring[] = [
  { x: -3.1, z: 4.9, radius: 0.8, rate: 7 },
  { x: 2.4, z: 5.2, radius: 0.75, rate: 6 },
  { x: -3.6, z: 7, radius: 0.6, rate: 4 },
];
/** Where a purchase comes in. */
const ORDERED: readonly Pouring[] = [
  { x: 2.6, z: 6.6, radius: 0.7, rate: 13 },
  { x: -2.9, z: 6.6, radius: 0.6, rate: 9 },
];

interface Lake {
  readonly litres: number;
  /** Height of the water where the whale lies. */
  readonly level: number;
}

interface Cue {
  /** Seconds into the round. */
  readonly at: number;
  readonly run: () => void;
}

/** What is heard after a crash, as the fish lands and is stamped. */
const AFTER = [
  [LANDS, 'splash'],
  [STAMPED, 'stamp'],
] as const;
/** Seconds after the crash that the app confirms the order. */
const FILLED = STAMPED + 0.45;

const ease = (value: number, to: number, dt: number, rate: number) =>
  to + (value - to) * Math.exp(-dt * rate);
const smooth = (t: number) => {
  const s = Math.min(Math.max(t, 0), 1);
  return s * s * (3 - 2 * s);
};

/**
 * What happens on the market and to the landscape: the show it plays by itself, and what whoever
 * touches it does. Both go through the same orders.
 */
export function createPlay(
  stage: StageView,
  market: Market,
  dive: (x: number, z: number) => void,
  play: (noise: Noise) => void,
) {
  const { state } = stage;
  /** Seconds since someone touched it, or `Infinity` while the show runs. */
  let alone = Infinity;
  let t = 0;
  let cue = 0;
  let lifted = 0;
  let liftFrom = 0;
  let sinceLift = 0;
  let supportAim = SUPPORT;
  let flood = 0;
  let whale = 0;
  let sinceWhale = 0;
  let crashed = false;
  let sinceCrash = 0;
  let draining = false;
  /** Whether a crash waits for the picture to have tilted. */
  let doomed = false;
  /** Whether the whale is on its way. */
  let called = false;
  let litres = 0;
  let banner = { line: '', alarm: 0, left: 0 };
  const pressed: [number, number] = [0, 0];
  const cursor = { x: 0.62, y: 1.2, down: 0, shown: 0 };
  let way: { x: number; y: number } = { x: 0.6, y: 1.2 };
  let held = false;
  let swimming = false;
  /** Whether someone is to jump in, once there is something to jump into. */
  let ready = false;
  let bought = 0;
  let buys = 0;
  let sinceBuy = Infinity;
  let sales = 0;
  let sinceSale = Infinity;
  const poured: Pouring = { x: 0, z: 1, radius: 0.46, rate: 11 };
  let pouring = false;
  const springs: Pouring[] = [];
  const ridge = RIDGE.map((spring) => ({ ...spring }));

  const announce = (line: string, alarm = 0, seconds = 1.7) => {
    banner = { line, alarm, left: seconds };
  };
  const tilt = (up: boolean) => {
    if (lifted === (up ? 1 : 0)) return;
    lifted = up ? 1 : 0;
    if (!up) {
      whale = 0;
      called = false;
      supportAim = SUPPORT;
    }
    liftFrom = state.lift;
    sinceLift = 0;
  };
  /** Lets the market fall, as soon as there is a landscape for it to take along. */
  const crash = () => {
    if (!crashed) doomed = true;
  };
  const plunge = () => {
    doomed = false;
    crashed = true;
    called = false;
    sinceCrash = 0;
    market.plunge();
    announce('SUPPORT BROKEN', 1, 2.4);
    play('crash');
  };
  const recover = () => {
    if (crashed) whale = 0;
    crashed = false;
    doomed = false;
    sinceCrash = 0;
    sales = 0;
    supportAim = SUPPORT;
  };
  const buy = () => {
    pressed[0] = 1;
    if (crashed && sinceCrash > 2) {
      recover();
      jump();
      announce('BUY THE DIP', 0, 1.6);
    }
    play('key');
    play('bell');
    market.trade(0.42);
    sales = 0;
    buys = sinceBuy < STREAK ? buys + 1 : 1;
    sinceBuy = 0;
    // Enough of that brings in the big money
    if (buys > 2) surfaceWhale();
    bought = Math.min(bought + POUR, POUR * 3);
    tilt(true);
  };
  const sell = () => {
    pressed[1] = 1;
    play('key');
    tilt(true);
    buys = 0;
    if (crashed) return;
    market.trade(-0.6);
    // Each sale lowers the dam, and the third in a row is too much for it
    sales = sinceSale < STREAK ? sales + 1 : 1;
    sinceSale = 0;
    supportAim = Math.max(supportAim - 0.3, 0.6);
    if (sales > 2 || market.sunk) crash();
  };
  /** Calls the whale, which comes as soon as there is a lake for it. */
  const surfaceWhale = () => {
    if (whale > 0 || crashed) return;
    called = true;
    if (litres < ENOUGH) bought = Math.max(bought, POUR * 2);
  };
  const breach = () => {
    called = false;
    whale = 1;
    sinceWhale = 0;
    announce('WHALE ALERT', 0, 2.2);
    play('whale');
  };

  const at = (box: readonly [number, number, number, number], px = 0.5, py = 0.55) => ({
    x: (box[0] + box[2] * px) / stage.layout.width,
    y: (box[1] + box[3] * py) / stage.layout.height,
  });
  const onSupport = (support: number) => ({
    x: (30 * stage.layout.unit) / stage.layout.width,
    y: (stage.layout.origin[1] - support / stage.layout.scale) / stage.layout.height,
  });

  const jump = () => {
    swimming = true;
    ready = false;
    dive(stage.layout.tall ? 3.5 : 2.5, 1.3);
  };

  /** The show, second by second. */
  const cues: readonly Cue[] = [
    {
      at: 0,
      run() {
        market.reset();
        recover();
        state.support = SUPPORT;
        draining = false;
        dive(0, 0);
        swimming = false;
        cursor.shown = stage.layout.tall ? 0 : 1;
        cursor.x = 0.56;
        cursor.y = 0.66;
        way = at(stage.layout.buy, 0.62);
      },
    },
    // A purchase that breaks out
    { at: 0.2, run: () => market.trade(0.75) },
    {
      at: 0.55,
      run() {
        pressed[0] = 1;
        play('key');
        announce('LIQUIDITY ADDED', 0, 1.3);
        tilt(true);
      },
    },
    {
      at: 0.75,
      run() {
        flood = 1;
        way = { x: 0.3, y: 1.2 };
      },
    },
    { at: 1.85, run: jump },
    {
      at: 3,
      run() {
        way = onSupport(SUPPORT);
      },
    },
    {
      at: 3.6,
      run() {
        held = true;
        supportAim = 3.05;
      },
    },
    { at: 4, run: () => (flood = 0.3) },
    {
      at: 4.9,
      run() {
        flood = 0;
        held = false;
        way = { x: 0.5, y: 0.78 };
      },
    },
    { at: 5.1, run: surfaceWhale },
    { at: 6.7, run: () => (way = at(stage.layout.sell, 0.42)) },
    {
      at: 7.35,
      run() {
        pressed[1] = 1;
        play('key');
        crash();
      },
    },
    { at: 8, run: () => (way = { x: 0.86, y: 1.2 }) },
    {
      at: 13.5,
      run() {
        draining = true;
        tilt(false);
      },
    },
  ];

  return {
    /** Whether someone pours or buys, from 0 to 1. */
    get pouring() {
      return pouring ? 1 : Math.min(bought, 1);
    },
    /** Where someone pours, along the grid. */
    get poured() {
      return pouring ? poured : undefined;
    },
    cursor,
    pressed,
    get banner() {
      return banner;
    },
    /** Seconds since the crash, or -1 on a calm market. */
    get sinceCrash() {
      return crashed ? sinceCrash : -1;
    },
    get idle() {
      return alone === Infinity;
    },
    get whaleSince() {
      return whale > 0 ? sinceWhale : -1;
    },
    /** What the swimmer has to say. */
    get says() {
      if (crashed && sinceCrash > 0.3) return 'exit liquidity';
      return whale > 0 && !crashed ? 'uh oh' : 'buying the dip';
    },
    /** What the whale has to say, once it is stranded. */
    get holds() {
      return crashed && whale > 0 && sinceCrash > HOLDS ? 'still holding' : '';
    },
    /** Someone took over. */
    touch() {
      if (alone === Infinity) {
        held = false;
        cursor.shown = 0;
        draining = false;
        // Whoever comes early finds water too
        if (flood > 0 || lifted === 0) bought = POUR * 1.5;
      }
      alone = 0;
      tilt(true);
      flood = 0;
      ready ||= !swimming;
    },
    buy,
    sell,
    crash,
    surfaceWhale,
    /** Drags the support line to a height. */
    support(height: number) {
      if (crashed) {
        recover();
        jump();
      }
      supportAim = Math.min(Math.max(height, 0.25), 4.4);
      state.support = supportAim;
      held = true;
    },
    release() {
      if (alone !== Infinity) alone = 0;
      held = false;
      pouring = false;
    },
    /** Pours at a point of the grid until released. */
    pour(x: number, z: number) {
      poured.x = x;
      poured.z = z;
      pouring = true;
    },
    /** Moves everything on by `dt`, over the `lake` as last measured, and says where water comes in. */
    update(dt: number, pace: number, lake: Lake): { springs: readonly Pouring[]; keep: number } {
      state.time += dt;
      alone += dt;
      if (alone > ALONE && alone !== Infinity && !held && !pouring) {
        alone = Infinity;
        draining = true;
        tilt(false);
        // Folds flat, then starts over
        t = ROUND - 1.6;
        cue = cues.length;
      }
      if (alone === Infinity) {
        t += dt;
        if (t >= ROUND) {
          t -= ROUND;
          cue = 0;
        }
        while (cue < cues.length && t >= cues[cue]!.at) cues[cue++]!.run();
      }

      sinceLift += dt;
      const seconds = lifted ? 2.3 : 1.25;
      state.lift = liftFrom + (lifted - liftFrom) * smooth(sinceLift / seconds);
      if (ready && state.lift > 0.6) jump();
      litres = lake.litres;
      if (doomed && state.lift === 1) plunge();
      if (called && state.lift === 1 && litres > ENOUGH) breach();
      state.gone = smooth((state.lift - 0.05) * 1.6);
      const before = sinceCrash;
      sinceCrash += dt;
      if (crashed) {
        for (const [when, noise] of AFTER) {
          if (before < when && sinceCrash >= when) play(noise);
        }
        if (before < FILLED && sinceCrash >= FILLED) {
          announce('ORDER FILLED: 1 FISH', 0, 2.4);
        }
      }
      sinceWhale += dt;
      sinceSale += dt;
      sinceBuy += dt;
      const falling = crashed && lifted ? 1 : 0;
      state.crash = falling ? smooth((sinceCrash - 0.3) / 0.9) : ease(state.crash, 0, dt, 2.5);
      state.broken = falling ? smooth((sinceCrash - BREAKS) / 0.16) : ease(state.broken, 0, dt, 5);
      state.stranded = ease(state.stranded, state.broken > 0.9 ? 1 : 0, dt, 2);
      state.whaleUp = ease(
        state.whaleUp,
        whale
          ? Math.max(lake.level + 0.12 - state.stranded * 0.35, crashed ? STRANDED : 0)
          : AWAY - 0.1,
        dt,
        whale ? (crashed ? 5 : 2.4) : 2.2,
      );
      // One slow blink once stranded, and quick ones before
      const slow = crashed
        ? Math.sin(Math.min(Math.max((sinceCrash - BLINKS) / BLINK, 0), 1) * Math.PI)
        : 0;
      const quick = crashed ? 0 : Math.max(1 - Math.abs((sinceWhale % 2.7) - 1.3) * 11, 0);
      state.blink = Math.max(slow, quick);
      state.scared = ease(state.scared, whale > 0 || crashed ? 1 : 0, dt, 6);
      if (whale === 0 && state.whaleUp < AWAY) state.whaleUp = AWAY;
      if (whale > 0 && alone !== Infinity && !crashed && sinceWhale > 9) whale = 0;
      state.support = ease(state.support, supportAim, dt, held && alone !== Infinity ? 40 : 3.2);
      const alarm = crashed && sinceCrash < 0.5 ? 1 : 0;
      state.hot = ease(state.hot, held ? 1 : alarm, dt, 10);
      pressed[0] = ease(pressed[0], 0, dt, 7);
      pressed[1] = ease(pressed[1], 0, dt, 7);
      banner.left -= dt;

      if (held && alone === Infinity) way = onSupport(state.support);
      cursor.x = ease(cursor.x, way.x, dt, held ? 30 : 5.5);
      cursor.y = ease(cursor.y, way.y, dt, held ? 30 : 5.5);
      cursor.down = ease(
        cursor.down,
        held || Math.max(pressed[0], pressed[1]) > 0.3 ? 1 : 0,
        dt,
        20,
      );

      market.update(dt, state.time, 3.6 / pace, crashed ? 7 : 4);

      springs.length = 0;
      if (pouring) springs.push(poured);
      bought = Math.max(bought - dt, 0);
      for (const [i, spring] of ridge.entries()) spring.rate = RIDGE[i]!.rate * flood;
      if (flood > 0) springs.push(...ridge);
      if (bought > 0) springs.push(...ORDERED);
      return { springs, keep: draining ? 0.955 : 1 };
    },
  };
}

export type Play = ReturnType<typeof createPlay>;
