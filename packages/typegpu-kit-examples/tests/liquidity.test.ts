import { expect, it } from 'vitest';
import { createMarket } from '../src/liquidity/market.ts';
import { createPlay } from '../src/liquidity/play.ts';
import { layoutFor, type StageView } from '../src/liquidity/stage.ts';

const DT = 1 / 60;

/** The show without its picture. */
function show() {
  const state = {
    time: 0,
    gone: 0,
    lift: 0,
    support: 2.3,
    broken: 0,
    crash: 0,
    whaleX: 2.5,
    whaleUp: -0.8,
    stranded: 0,
    blink: 0,
    scared: 0,
    hot: 0,
    moon: [0, 0, 1] as [number, number, number],
  };
  const stage = { state, layout: layoutFor(1280, 800) } as StageView;
  let dives = 0;
  const market = createMarket();
  const play = createPlay(
    stage,
    market,
    (_x, z) => {
      if (z > 0) dives++;
    },
    () => {},
  );
  return {
    play,
    state,
    market,
    dives: () => dives,
    /** Runs for some seconds, and says how much water came in. */
    run(seconds: number, litres = 2_000_000) {
      let poured = 0;
      for (let i = 0; i < seconds / DT; i++) {
        for (const { rate } of play.update(DT, 1, { litres, level: 2.3 }).springs)
          poured += rate * DT;
      }
      return poured;
    },
    /** Presses a key as a hand does. */
    press(order: () => void) {
      play.touch();
      order();
    },
  };
}

it('brings up the whale on the third purchase in a row, and again once it has gone', () => {
  const { play, run, press } = show();
  run(0.1);
  for (let i = 0; i < 2; i++) press(play.buy);
  run(3);
  expect(play.whaleSince).toBe(-1);
  press(play.buy);
  run(0.1);
  expect(play.whaleSince).toBeGreaterThanOrEqual(0);
  for (let i = 0; i < 11; i++) {
    run(0.9);
    press(play.buy);
  }
  expect(play.whaleSince).toBeGreaterThanOrEqual(0);
  expect(play.whaleSince).toBeLessThan(3);
});

it('keeps the whale away until there is a lake for it', () => {
  const { play, run, press } = show();
  run(0.1);
  press(play.surfaceWhale);
  expect(run(5, 0)).toBeGreaterThan(20);
  expect(play.whaleSince).toBe(-1);
  run(0.1);
  expect(play.whaleSince).toBeGreaterThanOrEqual(0);
});

it('counts purchases anew after a sale', () => {
  const { play, run, press } = show();
  run(0.1);
  for (const order of [play.buy, play.buy, play.sell, play.buy]) press(order);
  run(3);
  expect(play.whaleSince).toBe(-1);
});

it('has water for whoever touches it before the show pours any', () => {
  const { play, run } = show();
  run(0.1);
  play.touch();
  expect(run(3)).toBeGreaterThan(20);
});

it('crashes on the third sale in a row, once the picture has tilted', () => {
  const { play, state, run, press } = show();
  run(0.1);
  for (let i = 0; i < 3; i++) press(play.sell);
  run(1);
  expect(state.lift).toBeLessThan(1);
  expect(play.sinceCrash).toBe(-1);
  run(1.6);
  expect(state.lift).toBe(1);
  expect(play.sinceCrash).toBeGreaterThan(0);
  run(1);
  expect(state.broken).toBe(1);
});

it('lets the swimmer back in with the next purchase after a crash', () => {
  const { play, state, dives, run, press } = show();
  run(0.1);
  press(play.crash);
  run(6);
  const before = dives();
  press(play.buy);
  run(3);
  expect(dives()).toBe(before + 1);
  expect(play.sinceCrash).toBe(-1);
  expect(state.broken).toBeLessThan(0.01);
});

it('leaves one giant candle on the chart, however often the market falls', () => {
  const { play, market, run, press } = show();
  run(0.1);
  for (let i = 0; i < 3; i++) {
    press(play.crash);
    run(5);
    press(play.buy);
    run(4);
  }
  press(play.crash);
  run(1);
  expect(market.candles.filter(({ fell }) => fell)).toHaveLength(1);
});
