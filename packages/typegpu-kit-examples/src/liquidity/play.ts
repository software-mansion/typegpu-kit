import type { Noise } from './audio.ts';
import type { Market } from './market.ts';
import { LANDS, STAMPED } from './fish.ts';
import type { StageView } from './stage.ts';
import type { Pouring } from './water.ts';

/** Seconds after the last touch until the show goes on by itself. */
const ALONE = 7;
const SUPPORT = 2.3;
/** Seconds of a round of the show. */
const ROUND = 15;

/** What is heard after a crash, as the fish lands and is stamped. */
const AFTER = [
  [LANDS, 'splash'],
  [STAMPED, 'stamp'],
] as const;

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
  let banner = { line: '', alarm: 0, left: 0 };
  const pressed: [number, number] = [0, 0];
  const cursor = { x: 0.62, y: 1.2, down: 0, shown: 0 };
  let way: { x: number; y: number } = { x: 0.6, y: 1.2 };
  let held = false;
  let bought = 0;
  let sales = 0;
  let sinceSale = Infinity;
  const poured: Pouring = { x: 0, z: 1, radius: 0.34, rate: 0 };
  let pouring = false;

  const announce = (line: string, alarm = 0, seconds = 1.7) => {
    banner = { line, alarm, left: seconds };
  };
  const tilt = (up: boolean) => {
    if (lifted === (up ? 1 : 0)) return;
    lifted = up ? 1 : 0;
    liftFrom = state.lift;
    sinceLift = 0;
  };
  const crash = () => {
    if (crashed) return;
    crashed = true;
    sinceCrash = 0;
    market.plunge();
    whale = 0;
    announce('SUPPORT BROKEN', 1, 2.4);
    play('crash');
  };
  const recover = () => {
    crashed = false;
    sinceCrash = 0;
    supportAim = SUPPORT;
  };
  const buy = () => {
    pressed[0] = 1;
    if (crashed && sinceCrash > 2) {
      recover();
      announce('BUY THE DIP', 0, 1.6);
    }
    play('key');
    play('bell');
    market.trade(0.42);
    bought = 1.1;
    tilt(true);
  };
  const sell = () => {
    pressed[1] = 1;
    play('key');
    tilt(true);
    if (crashed) return;
    market.trade(-0.6);
    // Each sale lowers the dam, and the third in a row is too much for it
    sales = sinceSale < 3 ? sales + 1 : 1;
    sinceSale = 0;
    supportAim = Math.max(supportAim - 0.3, 0.6);
    if (sales > 2 || market.sunk) crash();
  };
  const surfaceWhale = () => {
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
    x: (118 * stage.layout.unit) / stage.layout.width,
    y: (stage.layout.origin[1] - support / stage.layout.scale) / stage.layout.height,
  });

  /** The show, second by second. */
  const cues: readonly (readonly [number, () => void])[] = [
    [
      0,
      () => {
        market.reset();
        recover();
        state.support = SUPPORT;
        draining = false;
        dive(0, 0);
      },
    ],
    [
      0.55,
      () => {
        announce('BREAKOUT', 0, 1.8);
        tilt(true);
      },
    ],
    [
      0.75,
      () => {
        flood = 1;
      },
    ],
    [2.75, () => dive(2.9, 1.5)],
    [
      3.0,
      () => {
        cursor.shown = 1;
        way = onSupport(SUPPORT);
      },
    ],
    [
      3.6,
      () => {
        held = true;
        supportAim = 2.95;
      },
    ],
    [
      4.3,
      () => {
        flood = 0.45;
      },
    ],
    [
      4.9,
      () => {
        held = false;
        way = { x: 0.5, y: 0.78 };
      },
    ],
    [5.1, surfaceWhale],
    [
      6.2,
      () => {
        flood = 0;
      },
    ],
    [
      6.7,
      () => {
        way = at(stage.layout.sell, 0.42);
      },
    ],
    [
      7.35,
      () => {
        pressed[1] = 1;
        crash();
      },
    ],
    [
      8.0,
      () => {
        way = { x: 0.86, y: 1.2 };
      },
    ],
    [
      12.6,
      () => {
        draining = true;
        tilt(false);
      },
    ],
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
    /** Someone took over. */
    touch() {
      if (alone === Infinity) {
        held = false;
        cursor.shown = 0;
        draining = false;
      }
      alone = 0;
      tilt(true);
      flood = Math.max(flood, 0);
    },
    buy,
    sell,
    crash,
    surfaceWhale,
    /** Drags the support line to a height. */
    support(height: number) {
      if (crashed) recover();
      supportAim = Math.min(Math.max(height, 0.25), 4.4);
      state.support = supportAim;
      held = true;
    },
    release() {
      held = false;
      pouring = false;
    },
    /** Pours at a point of the grid until released. */
    pour(x: number, z: number) {
      poured.x = x;
      poured.z = z;
      pouring = true;
    },
    /** Moves everything on by `dt`, and says where water comes in. */
    update(dt: number, pace: number): { springs: Pouring[]; keep: number } {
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
        while (cue < cues.length && t >= cues[cue]![0]) cues[cue++]![1]();
      }

      sinceLift += dt;
      const seconds = lifted ? 2.3 : 1.25;
      state.lift = liftFrom + (lifted - liftFrom) * smooth(sinceLift / seconds);
      state.gone = smooth((state.lift - 0.05) * 1.6);
      const before = sinceCrash;
      sinceCrash += dt;
      if (crashed) {
        for (const [when, noise] of AFTER) {
          if (before < when && sinceCrash >= when) play(noise);
        }
      }
      sinceWhale += dt;
      sinceSale += dt;
      const falling = crashed && lifted ? 1 : 0;
      state.crash = falling ? smooth((sinceCrash - 0.3) / 0.9) : ease(state.crash, 0, dt, 2.5);
      state.broken = falling ? smooth((sinceCrash - 0.42) / 0.16) : ease(state.broken, 0, dt, 5);
      state.whaleUp = ease(state.whaleUp, whale * (state.support + 0.12), dt, whale ? 1.5 : 3);
      if (whale === 0 && state.whaleUp < 0.1) state.whaleUp = 0;
      if (whale > 0 && alone !== Infinity && sinceWhale > 7) whale = 0;
      state.support = ease(state.support, supportAim, dt, held && alone !== Infinity ? 40 : 3.2);
      const alarm = crashed && sinceCrash < 0.5 ? 1 : 0;
      state.hot = ease(state.hot, held ? 1 : alarm, dt, 10);
      pressed[0] = ease(pressed[0], 0, dt, 7);
      pressed[1] = ease(pressed[1], 0, dt, 7);
      banner.left -= dt;

      if (held && alone === Infinity) way = onSupport(state.support);
      cursor.x = ease(cursor.x, way.x, dt, held ? 30 : 5.5);
      cursor.y = ease(cursor.y, way.y, dt, held ? 30 : 5.5);
      cursor.down = ease(cursor.down, held || pressed[1] > 0.3 ? 1 : 0, dt, 20);

      market.update(dt, state.time, 2.4 / pace, crashed ? 7 : 4);

      const springs: Pouring[] = [];
      if (flood > 0) {
        // The ridge at the back gives way over the valleys
        springs.push({ x: -3.1, z: 4.9, radius: 0.8, rate: 7 * flood });
        springs.push({ x: 2.4, z: 5.2, radius: 0.75, rate: 6 * flood });
        springs.push({ x: -3.6, z: 7, radius: 0.6, rate: 4 * flood });
      }
      bought = Math.max(bought - dt, 0);
      if (bought > 0) {
        springs.push({ x: 2.6, z: 6.6, radius: 0.7, rate: 13 });
        springs.push({ x: -2.9, z: 6.6, radius: 0.6, rate: 9 });
      }
      if (pouring) springs.push({ ...poured, rate: 17 });
      return { springs: springs.slice(0, 5), keep: draining ? 0.955 : 1 };
    },
  };
}

export type Play = ReturnType<typeof createPlay>;
