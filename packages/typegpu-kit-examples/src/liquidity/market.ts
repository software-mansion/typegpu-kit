import { WIDTH } from './stage.ts';

/** Candles across the chart. */
export const SLOTS = 24;
export const SLOT = WIDTH / SLOTS;

export interface Candle {
  open: number;
  close: number;
  high: number;
  low: number;
  volume: number;
  /** How far it has risen, 0 to 1. */
  grown: number;
  /** Whether it is the one that crashed. */
  fell: boolean;
}

/** Prices the session opens on, in world units: a peak, two dips with a saddle between, a climb. */
const OPENING = [
  2.7, 3.1, 3.75, 4.3, 3.7, 2.85, 1.95, 1.2, 0.85, 1.3, 1.75, 2.05, 1.75, 1.4, 1.0, 0.72, 0.55, 0.8,
  1.3, 2.05, 2.7, 3.25,
];
/** Prices of the candles that come in as the show goes on. */
const NEXT = [3.2, 3.55, 3.95];
/** Seconds after a crash until the next candle. */
const PAUSE = 5;
const HIGHEST = 4.5;
const LOWEST = 0.42;
/** What a world unit of height is worth in DRIP. */
const PRICE = 0.0137;

/** A small repeatable random sequence, so each round of the show looks alike. */
function sequence(seed: number) {
  let state = seed;
  return () => {
    state = (state * 16807) % 2147483647;
    return state / 2147483647;
  };
}

export const quote = (height: number) => ((height + 1.2) * PRICE).toFixed(5);

/** The candles of the invented token PUDL, moved by whoever trades it. */
export function createMarket() {
  const candles: Candle[] = [];
  let random = sequence(7);
  /** Seconds the live candle has run. */
  let age = 0;
  let scroll = 0;
  let aim = 0;
  let push = 0;

  const make = (open: number, close: number, grown = 1): Candle => {
    const spread = 0.12 + random() * 0.24;
    return {
      open,
      close,
      high: Math.max(open, close) + spread * (0.3 + random()),
      low: Math.min(open, close) - spread * (0.3 + random()),
      volume: Math.min(0.24 + Math.abs(close - open) * 0.62 + random() * 0.22, 1),
      grown,
      fell: false,
    };
  };

  const reset = () => {
    random = sequence(7);
    candles.length = 0;
    for (let i = 1; i < OPENING.length; i++) candles.push(make(OPENING[i - 1]!, OPENING[i]!));
    age = 0;
    scroll = 0;
    push = 0;
    aim = candles.at(-1)!.close;
  };
  reset();

  const next = (to: number) => {
    // No more than the chart has room for, even while it still moves up
    if (candles.length > SLOTS) {
      candles.shift();
      scroll = 0;
    }
    const { close } = candles.at(-1)!;
    candles.push(make(close, close, 0));
    candles.at(-1)!.high = close;
    candles.at(-1)!.low = close;
    aim = Math.min(Math.max(to, LOWEST), HIGHEST);
    age = 0;
  };

  return {
    candles: candles as readonly Candle[],
    reset,
    /** Slots the chart has moved left, below 1. */
    get scroll() {
      return scroll;
    },
    get price() {
      return candles.at(-1)!.close;
    },
    /** Moves the price by `by`, as an order does. */
    trade(by: number) {
      push += by;
      aim = Math.min(Math.max(aim + by, LOWEST), HIGHEST);
    },
    /** Whether the last orders sold more than the price can bear. */
    get sunk() {
      return aim <= LOWEST + 0.35 && push < 0;
    },
    /** One candle falls through the floor. */
    plunge() {
      const { open } = candles.at(-1)!;
      if (candles.at(-1)!.grown > 0.9 && open < 2.4) next(LOWEST);
      aim = LOWEST;
      // It has the chart to itself for a while
      age = -PAUSE;
      for (const candle of candles) candle.fell = false;
      const live = candles.at(-1)!;
      live.volume = 1;
      live.fell = true;
    },
    /** `period` is how many seconds a candle lasts. */
    update(dt: number, seconds: number, period: number, fast: number) {
      age += dt;
      push *= Math.exp(-dt * 0.6);
      const live = candles.at(-1)!;
      live.grown = Math.min(live.grown + dt * 1.8, 1);
      const jitter = Math.sin(seconds * 5.1) * 0.05 + Math.sin(seconds * 12.7 + 2) * 0.03;
      live.close += (aim + jitter - live.close) * (1 - Math.exp(-dt * fast));
      live.high = Math.max(live.high, live.close, live.open);
      live.low = Math.min(live.low, live.close, live.open);
      if (age > period) {
        const step = candles.length - OPENING.length + 1;
        const wander = live.close + (random() - 0.5 + push * 0.3) * 1.5;
        next(NEXT[step] ?? wander);
      }
      if (candles.length > SLOTS) {
        scroll += dt / 0.7;
        if (scroll >= 1) {
          scroll = 0;
          candles.shift();
        }
      }
    },
  };
}

export type Market = ReturnType<typeof createMarket>;
