import { frames, gltf, pipelines } from '@typegpu/kit';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d } from 'typegpu';
import { afterEach, expect, it } from 'vitest';
import { DECIDED, riversOf, roadsOf } from '../src/open-roads/collapse.ts';
import { createGrid } from '../src/open-roads/grid.ts';
import { countOf, createHand, REACH } from '../src/open-roads/hand.ts';
import {
  Brush,
  CHOICE,
  createLand,
  PINNED,
  RENEW,
  STEEP,
  TOWN,
  WET,
} from '../src/open-roads/land.ts';
import { Piece } from '../src/open-roads/piece.ts';
import { createPlanner, type Made } from '../src/open-roads/planner.ts';
import { createRelief } from '../src/open-roads/relief.ts';
import { createRoads } from '../src/open-roads/roads.ts';
import { rulesOf, SIDES } from '../src/open-roads/rules.ts';
import { createDisplay } from '../src/open-roads/shown.ts';
import { MODELS } from '../src/open-roads/tiles.ts';
import { createTraffic, MOST_CARS } from '../src/open-roads/traffic.ts';
import { readFromDisk } from './utils/examples.ts';

const { parts } = gltf.read(await readFromDisk('open-roads/models/kit.glb'), { parts: MODELS });
const rules = rulesOf((name) => parts[name].meshes[0]);
const roads = roadsOf(rules);
const rivers = riversOf(rules);
const SIZE = Number(process.env.ROADS_SIZE ?? 64);
/** The index of the cell beside another, towards each side, off the rim. */
const BESIDE = [-SIZE, 1, SIZE, -1];
const CARS = 150;
const KEEP = { towns: 0, water: 0, hills: 0, warmth: 0, woods: 0, clears: 0 };

type TestMap = Awaited<ReturnType<typeof createMap>>;
type Plan = Awaited<ReturnType<TestMap['plan']>>;
type BrushInput = d.InferInput<typeof Brush>;
type Settled = Awaited<ReturnType<TestMap['settle']>>;

/** The cell beside one, or undefined off the map. */
const beside = (i: number, side: number) => {
  const x = i % SIZE;
  if ((side === 1 && x === SIZE - 1) || (side === 3 && x === 0)) return undefined;
  const j = i + BESIDE[side];
  return j >= 0 && j < SIZE * SIZE ? j : undefined;
};

/** Edges that differ between neighbours. */
function faults({ held }: Plan) {
  let found = 0;
  held.forEach((variant, i) => {
    for (const side of [1, 2]) {
      const j = beside(i, side);
      if (j === undefined) continue;
      const { accepts } = rules.variants[held[j]];
      if (rules.variants[variant].sockets[side] !== accepts[(side + 2) % SIDES]) found++;
    }
  });
  return found;
}

/** How many separate networks the cells' roads make, found by walking each one. */
function networks({ held }: Plan) {
  const seen = new Set<number>();
  let found = 0;
  held.forEach((variant, start) => {
    if (roads[variant] === 0 || seen.has(start)) return;
    found++;
    const todo = [start];
    seen.add(start);
    for (let i = todo.pop(); i !== undefined; i = todo.pop()) {
      for (let side = 0; side < SIDES; side++) {
        const j = beside(i, side);
        if (j === undefined || !(roads[held[i]] & (1 << side)) || seen.has(j)) continue;
        seen.add(j);
        todo.push(j);
      }
    }
  });
  return found;
}

/** Follows the river down from each of its cells, and returns how many fail to get away. */
function stuckRivers({ held, sites }: Plan) {
  let stuck = 0;
  held.forEach((variant, start) => {
    if (rivers[variant] === 0) return;
    let i = start;
    for (let steps = 0; steps < SIZE * SIZE; steps++) {
      const sides = [0, 1, 2, 3].filter((side) => rivers[held[i]] & (1 << side));
      const next = sides
        .map((side) => beside(i, side))
        .reduce<number | undefined>(
          (low, j) => (j !== undefined && sites[j].level < sites[low ?? i].level ? j : low),
          undefined,
        );
      // Into a lake, or off the map
      if (sites[i].kind & WET || sides.some((side) => beside(i, side) === undefined)) return;
      if (next === undefined) break;
      i = next;
    }
    stuck++;
  });
  return stuck;
}

const made: { destroy(): void }[] = [];
afterEach(() => {
  for (const each of made.splice(0).toReversed()) each.destroy();
});

async function createMap() {
  const root = await gpuRoot();
  const grid = createGrid(root);
  const land = createLand(root, grid);
  const table = createRoads(root, rules, (tile) => parts[tile].meshes[0]);
  const planner = createPlanner(root, grid, rules, land, table);
  const display = createDisplay(root, grid, land, planner.wave, table);
  const hand = createHand(root, grid, land, rules, planner.wave, display, table);
  const relief = createRelief(root, grid, land, display, table);
  const rows = root.createBuffer(d.arrayOf(Piece, MOST_CARS)).$usage('storage');
  const traffic = createTraffic(root, {
    grid,
    display,
    relief,
    roads: table,
    rows,
    model: 0,
    kinds: 1,
  });
  await pipelines.compile([land, planner, display, hand, relief, traffic]);

  let work: 'paint' | 'plan' | 'show' | 'drive' | 'play' = 'paint';
  const state: { made: Made | undefined } = { made: undefined };
  let published = false;
  /** A stroke that has yet to start, and whether it levels the land. */
  let begins: { levels: boolean } | undefined;
  /** Where the pointer is while a stroke follows it, in cells. */
  let pointed: [number, number] | undefined;
  let now = 0;
  const loop = frames.create(root, (frame) => {
    const dt = 1 / 60;
    grid.begin(SIZE, now, dt);
    const pass = frame.encoder.beginComputePass();
    if (work === 'paint') {
      if (begins) land.begin(pass, begins.levels);
      if (pointed) {
        const [x, z] = pointed.map((at) => at - SIZE / 2);
        const start = begins ? 1 : 0;
        relief.aim(pass, { origin: [x, 60, z], direction: [0, -1, 0], start, strokes: 1 });
      }
      begins = undefined;
      land.paint(pass);
    } else if (work === 'plan') state.made = planner.step(pass, SIZE);
    else if (work === 'show') {
      if (!published) display.publish(pass, 'land');
      published = true;
      display.change(pass, dt, 4, { waits: false, asked: false, least: 0 });
      relief.step(pass);
    } else if (work === 'play') {
      const { changed, fell } = hand.act(pass, now);
      if (fell) planner.choose(hand.plan);
      const map = planner.step(pass, SIZE);
      if (map) display.publish(pass, map);
      const { asked } = planner;
      display.change(pass, dt, 1, { waits: hand.busy, asked, least: changed ? 8 : 0 });
    } else traffic.step(pass, dt, CARS);
    pass.end();
    planner.capture(frame);
    hand.capture(frame);
  });
  const run = async () => {
    loop.run((now += 1 / 60));
    await root.device.queue.onSubmittedWorkDone();
    await new Promise((resolve) => setTimeout(resolve, 0));
  };
  let strokes = 0;
  const stroke = async (brush: Partial<BrushInput>, points: [number, number][] = []) => {
    const climate = { ...KEEP, ...brush.climate };
    strokes++;
    const none = {
      radius: 1,
      seed: 0,
      fresh: 0,
      reach: 0,
      middle: [0, 0] as const,
      ring: 0,
      frame: 0,
      varied: 0,
    };
    land.brush.write({ ...none, ...brush, stroke: strokes, climate });
    work = 'paint';
    const levels = climate.towns > 0 || climate.hills < 0 || climate.clears > 0;
    begins = { levels: levels || brush.varied === 1 };
    for (pointed of points.length > 0 ? points : [undefined]) await run();
  };
  made.push(root, grid, land, planner, table.buffer, display, hand, relief, rows, traffic, loop);

  const read = async () => {
    const cells = (await planner.wave.buffer.read()).slice(0, SIZE * SIZE);
    const held = cells.map(({ options: { x, y } }) =>
      x === 0 ? 63 - Math.clz32(y) : 31 - Math.clz32(x),
    );
    return { held, sites: (await land.sitesBuffer.read()).slice(0, SIZE * SIZE) };
  };

  return {
    root,
    /** Makes a new land, and then paints all of it. */
    async make(seed: number, climate: Partial<typeof KEEP> = {}) {
      planner.wave.region.patch({ seed });
      await stroke({ seed, reach: 1e3, fresh: 1 });
      await stroke({ seed, reach: 1e3, climate: { ...KEEP, ...climate } });
      planner.start();
      work = 'plan';
    },
    /** Paints a stroke that is in one of `points` each frame. */
    async paint(climate: Partial<typeof KEEP>, radius: number, points: [number, number][]) {
      await stroke({ seed: strokes, radius, climate: { ...KEEP, ...climate } }, points);
      planner.start();
      work = 'plan';
    },
    /** The same with the brush that picks a climate for each cell. */
    async paintAuto(radius: number, points: [number, number][]) {
      await stroke({ seed: strokes, radius, varied: 1 }, points);
      planner.start();
      work = 'plan';
    },
    /** Asks for a tile at a cell, and for the ground around it to be planned anew. */
    async pin(i: number, variant: number) {
      const asked = await land.plan.read();
      for (let k = 0; k < 49; k++) {
        const j = i + (k % 7) - 3 + (Math.floor(k / 7) - 3) * SIZE;
        if (j >= 0 && j < SIZE * SIZE) asked[j] = RENEW;
      }
      asked[i] = ((variant + 1) << CHOICE) | PINNED | RENEW | roads[variant];
      land.plan.write(asked);
      planner.choose(() => {});
      work = 'plan';
    },
    /** Plans the map to the end, and returns what each cell holds. */
    async plan() {
      let count = 0;
      for (state.made = undefined; !state.made; count++) {
        if (count > 3000) throw new Error(`The map is stuck: ${planner.stage}.`);
        await run();
      }
      return { ...(await read()), rounds: planner.rounds };
    },
    /** Shows the planned map, until every road is open. */
    async show() {
      work = 'show';
      published = false;
      for (let frame = 0; frame < 30 || display.playing; frame++) await run();
      // The last cards land
      for (let frame = 0; frame < 60; frame++) await run();
    },
    /** Shows the planned map frame by frame, until the last card has landed. */
    async *watch() {
      work = 'show';
      published = false;
      let flying = true;
      for (let frame = 0; frame < 400 && (display.playing || flying); frame++) {
        await run();
        const cells = (await display.buffer.read()).slice(0, SIZE * SIZE);
        const open = (await display.replay.buffer.read())
          .slice(0, SIZE * SIZE)
          .filter(({ entropy }) => entropy !== DECIDED).length;
        flying = cells.some(({ at }) => at === -1);
        yield { cells, open, playing: display.playing };
      }
    },
    /** Raises a heap around a cell, and goes on until what there is to choose from is known. */
    async raise(x: number, y: number) {
      land.aim.write({
        before: [x + 0.5, y + 0.5],
        now: [x + 0.5, y + 0.5],
        on: 1,
        rim: 0,
        low: 0,
      });
      work = 'play';
      hand.raise();
      for (let frame = 0; frame < 10; frame++) await run();
    },
    async run(count: number) {
      for (let frame = 0; frame < count; frame++) await run();
    },
    /** What the cells in the air show, by their index. */
    async open() {
      const cells = (await display.buffer.read()).slice(0, SIZE * SIZE);
      return new Map(cells.flatMap((cell, i) => (cell.at === -1 ? [[i, cell] as const] : [])));
    },
    /** The options each cell has left. */
    async left() {
      const cells = (await display.replay.buffer.read()).slice(0, SIZE * SIZE);
      return cells.map(({ options: { x, y } }) => ({ x, y }));
    },
    offers: () => hand.choice?.offers ?? [],
    async trial(variant?: number) {
      hand.try(variant);
      for (let frame = 0; frame < 10; frame++) await run();
    },
    take: (variant: number) => hand.take(variant),
    drop: () => hand.drop(),
    busy: () => hand.busy,
    /** Goes on until all has settled, and returns what the cells show and hold. */
    async settle() {
      for (let frame = 0; frame < 20 || planner.stage !== 'rest'; frame++) await run();
      while (display.playing) await run();
      for (let frame = 0; frame < 90; frame++) await run();
      const { held, sites } = await read();
      const shown = (await display.buffer.read()).slice(0, SIZE * SIZE);
      return { held, sites, rounds: planner.rounds, shown };
    },
    /** How far the ground stands over the water at each corner of the shown map. */
    async rises() {
      const corners = (await relief.buffer.read()).slice(0, (SIZE + 1) ** 2);
      return corners.map(({ x: ground, w: water }) => ground - water);
    },
    /** Drives for `count` frames, and returns the cars that have a road. */
    async drive(count: number) {
      work = 'drive';
      for (let frame = 0; frame < count; frame++) await run();
      return (await traffic.buffer.read()).slice(0, CARS).filter(({ born }) => born > 0);
    },
  };
}

/** Level, dry cells with nothing but grass for two cells around. */
function openCountry({ held, sites }: Plan) {
  const bare = (i: number) =>
    roads[held[i]] === 0 && rivers[held[i]] === 0 && (sites[i].kind & (WET | STEEP)) === 0;
  return held.flatMap((_, i) => {
    const [x, y] = [i % SIZE, Math.floor(i / SIZE)];
    if (Math.min(x, y, SIZE - 1 - x, SIZE - 1 - y) < 3) return [];
    const around = Array.from(
      { length: 25 },
      (_unused, k) => i + (k % 5) - 2 + (Math.floor(k / 5) - 2) * SIZE,
    );
    return around.every(bare) ? [{ i, x, y }] : [];
  });
}

/** Checks that neighbours fit, and that the roads make one network. */
function expectSound(map: Plan, name?: string) {
  expect(faults(map), name).toBe(0);
  expect(networks(map), name).toBeLessThanOrEqual(1);
}

/** Checks that every cell has landed and shows what it holds. */
function expectShown({ held, shown }: Settled) {
  expect(shown.map(({ look }) => look & 255)).toEqual(held);
  expect(shown.every(({ at }) => at !== -1)).toBe(true);
}

it.each([1, 2, 3, 4, 5, 6])('plans land %i, and again once it is painted over', async (seed) => {
  const { make, paint, plan } = await createMap();
  await make(seed);
  const first = await plan();
  expectSound(first);
  expect(stuckRivers(first)).toBe(0);

  for (const [name, climate] of Object.entries({
    mountains: { hills: 1, towns: -1 },
    lake: { water: 1 },
    town: { towns: 1 },
  })) {
    await paint(climate, SIZE / 5, [[SIZE / 2, SIZE / 2]]);
    const next = await plan();
    expectSound(next, name);
    expect(stuckRivers(next), name).toBe(0);
  }
});

/** How much of the land that a stroke came near a town takes, and how much of that no road is near. */
function townAlong({ held, sites }: Plan, radius: number, points: readonly [number, number][]) {
  const inside = held.flatMap((_, i) => {
    const [x, y] = [(i % SIZE) + 0.5, Math.floor(i / SIZE) + 0.5];
    return points.some(([a, b]) => Math.hypot(x - a, y - b) < radius * 0.85) ? [i] : [];
  });
  const town = inside.filter((i) => sites[i].kind & TOWN);
  const bare = town.filter((i) =>
    Array.from({ length: 25 }, (_, k) => i + (k % 5) - 2 + (Math.floor(k / 5) - 2) * SIZE).every(
      (j) => roads[held[j]] === 0,
    ),
  );
  return { town: town.length / inside.length, bare: bare.length / town.length };
}

it('paints a town wherever a stroke goes, however fast', async () => {
  const radius = SIZE / 6;
  const line = (count: number) =>
    Array.from({ length: count }, (_, k): [number, number] => [
      SIZE * (0.3 + (0.4 * k) / (count - 1)),
      SIZE / 2,
    ]);
  const kinds: number[][] = [];
  for (const count of [4, 60]) {
    const { make, paint, plan } = await createMap();
    await make(7);
    await plan();
    for (const before of [{}, { hills: 1 }, { water: 1 }]) {
      await paint(before, radius, line(4));
      await plan();
      await paint({ towns: 1 }, radius, line(count));
      const map = await plan();
      expectSound(map);
      const { town, bare } = townAlong(map, radius, line(60));
      expect(town).toBeGreaterThan(0.65);
      expect(bare).toBeLessThan(0.15);
      kinds.push(map.sites.map(({ kind }) => kind & TOWN));
    }
  }
  expect(kinds.slice(3)).toEqual(kinds.slice(0, 3));
});

it('paints land to build on with auto, however high mountains are piled up there', async () => {
  const { make, paint, paintAuto, plan } = await createMap();
  const radius = SIZE / 4;
  const middle: [number, number][] = [[SIZE / 2, SIZE / 2]];
  /** Shares of the painted land, off the ragged edge. */
  const shareOf = ({ sites }: Plan, kind: number) => {
    const inside = sites.filter(
      (_, i) => Math.hypot((i % SIZE) - SIZE / 2, Math.floor(i / SIZE) - SIZE / 2) < radius * 0.5,
    );
    return inside.filter((site) => site.kind & kind).length / inside.length;
  };
  await make(3);
  await plan();
  for (let k = 0; k < 3; k++) {
    await paint({ hills: 1, towns: -1 }, radius, middle);
    await plan();
  }
  let towns = 0;
  for (let k = 0; k < 6; k++) {
    await paintAuto(radius, middle);
    const map = await plan();
    expectSound(map);
    expect(stuckRivers(map)).toBe(0);
    expect(shareOf(map, STEEP), `steep after stroke ${k}`).toBeLessThan(0.25);
    expect(shareOf(map, WET), `under water after stroke ${k}`).toBeLessThan(0.45);
    towns += shareOf(map, TOWN) / 6;
  }
  expect(towns).toBeGreaterThan(0.3);
});

it('leaves a town as it stands under snow and sand', async () => {
  const { make, paint, plan } = await createMap();
  await make(5, { towns: 0.5 });
  const { held } = await plan();
  for (const warmth of [-1, 1]) {
    await paint({ warmth, woods: 1 }, SIZE / 4, [[SIZE / 2, SIZE / 2]]);
    expect((await plan()).held).toEqual(held);
  }
});

it('keeps the roads by a lake out of the water', async () => {
  const { make, paint, plan, show, rises } = await createMap();
  for (const seed of [1, 2, 3]) {
    await make(seed, { towns: 0.5 });
    await plan();
    await paint({ water: 1 }, SIZE / 8, [[SIZE / 2, SIZE / 2]]);
    const { held } = await plan();
    await show();
    const above = await rises();
    const sunk = held.filter((variant, i) => {
      const corner = i + Math.floor(i / SIZE);
      const around = [corner, corner + 1, corner + SIZE + 1, corner + SIZE + 2];
      return roads[variant] !== 0 && around.some((at) => above[at] < 0);
    });
    expect(sunk, `roads under water on land ${seed}`).toEqual([]);
  }
});

it('replays the solve to what was planned, and undoes nothing', async () => {
  const { make, plan, watch } = await createMap();
  await make(5, { towns: 0.5 });
  const { held } = await plan();
  const settled = new Set<number>();
  let unforced = false;
  let last: number[] = [];
  for await (const { cells, open, playing } of watch()) {
    if (playing && open === 0) unforced = true;
    for (const i of settled) expect(cells[i].at, 'a cell that had settled').not.toBe(-1);
    cells.forEach(({ at }, i) => at !== -1 && settled.add(i));
    last = cells.map(({ look }) => look & 255);
  }
  expect(unforced, 'every cell decided before the last pass').toBe(true);
  expect(settled.size).toBe(held.length);
  expect(last).toEqual(held);
});

const COUNTRY = { water: -1, hills: -0.8 };

it('raises a heap around a tap, which waits for you', async () => {
  const { make, plan, show, raise, run, open, busy } = await createMap();
  await make(4, COUNTRY);
  const first = await plan();
  await show();
  const [{ i, x, y }] = openCountry(first);

  await raise(x, y);
  const heap = await open();
  expect(heap.size).toBeGreaterThan(REACH * REACH);
  for (const j of heap.keys()) {
    const away = Math.hypot((j % SIZE) - x, Math.floor(j / SIZE) - y);
    expect(away).toBeLessThanOrEqual(REACH + 1);
  }
  expect(heap.get(i)!.yours).toBe(1);
  await run(300);
  expect(busy(), 'as long as you like').toBe(true);
  expect((await open()).size).toBe(heap.size);
});

it('loses what would not fit around a tile you try, and gets it back', async () => {
  const { make, plan, show, raise, trial, left, offers } = await createMap();
  await make(4, COUNTRY);
  const first = await plan();
  await show();
  const [{ i, x, y }] = openCountry(first);

  await raise(x, y);
  const whole = await left();
  const before = offers();
  const { variant } = before.find(({ variant: card }) => countOf(roads[card]) === 4)!;
  await trial(variant);
  const tried = await left();
  expect(countOf(tried[i].x) + countOf(tried[i].y)).toBe(1);
  for (const j of BESIDE.map((step) => i + step)) {
    expect(countOf(tried[j].x) + countOf(tried[j].y)).toBeLessThan(
      countOf(whole[j].x) + countOf(whole[j].y),
    );
  }
  expect(offers(), 'the cards while you try one').toEqual(before);
  await trial();
  expect(await left()).toEqual(whole);
});

it('leaves you no choice in a lake', async () => {
  const { make, plan, show, raise, run, busy, offers } = await createMap();
  await make(4);
  const { sites } = await plan();
  await show();
  const i = sites.findIndex(({ kind }) => kind & WET);
  await raise(i % SIZE, Math.floor(i / SIZE));
  expect(offers()).toEqual([]);
  await run(60);
  expect(busy()).toBe(false);
});

it('lets a heap come down as something else that fits', async () => {
  const { make, plan, show, raise, drop, settle } = await createMap();
  await make(4, COUNTRY);
  let last = await plan();
  await show();
  const spots = openCountry(last);
  let changes = 0;
  for (const share of [0.1, 0.3, 0.5, 0.7, 0.9]) {
    const { x, y } = spots[Math.floor(share * spots.length)];
    await raise(x, y);
    drop();
    const map = await settle();
    if (map.held.some((variant, i) => variant !== last.held[i])) changes++;
    expectShown(map);
    expectSound(map);
    last = map;
  }
  expect(changes, 'heaps that made a difference').toBeGreaterThan(2);
});

it('keeps the tiles you take, and fits the rest of the map to them', async () => {
  const { make, plan, show, raise, offers, take, settle } = await createMap();
  await make(4, COUNTRY);
  const first = await plan();
  await show();
  const spots = openCountry(first);

  for (const [nth, sides] of [4, 2, 3, 1].entries()) {
    const { i, x, y } = spots[Math.floor((nth / 4) * spots.length)];
    await raise(x, y);
    const { variant } = offers().find((offer) => countOf(roads[offer.variant]) === sides)!;
    take(variant);
    const map = await settle();
    expect(map.held[i], 'what the cell holds in the end').toBe(variant);
    expectShown(map);
    expectSound(map);
  }
});

it('takes a tile over a river, where open ground is not among the options', async () => {
  const { make, plan, show, raise, offers, take, settle } = await createMap();
  await make(4, { hills: -0.8 });
  const first = await plan();
  await show();
  const straight = [5, 10];
  const river = first.held.flatMap((variant, i) => (straight.includes(rivers[variant]) ? [i] : []));
  let found: { i: number; bridge: number } | undefined;
  for (const i of river.filter((_, nth) => nth % 5 === 0)) {
    await raise(i % SIZE, Math.floor(i / SIZE));
    const bridge = offers().find(({ variant }) => roads[variant] !== 0);
    if (!bridge) continue;
    found = { i, bridge: bridge.variant };
    break;
  }
  expect(found, 'a river that a bridge fits over').toBeDefined();
  take(found!.bridge);
  const map = await settle();
  expect(map.held[found!.i]).toBe(found!.bridge);
  expect(faults(map)).toBe(0);
});

it('keeps the bridge to a tile you took, though the road beyond it ends', async () => {
  const { make, plan, pin } = await createMap();
  await make(5);
  const { held } = await plan();
  const crossing = roads.indexOf(15);
  const banks = held.flatMap((variant, i) => {
    const bridged = [0, 1, 2, 3].some((side) => {
      const j = beside(i, side);
      return j !== undefined && rivers[held[j]] === (side % 2 === 0 ? 10 : 5);
    });
    return bridged && roads[variant] === 0 && rivers[variant] === 0 ? [i] : [];
  });
  let kept = 0;
  for (const i of banks.filter((_, nth) => nth % 9 === 0)) {
    await pin(i, crossing);
    const map = await plan();
    // Where the land leaves no room for it, it goes
    if (map.held[i] !== crossing) continue;
    kept++;
    expect(map.rounds).toBeLessThan(6);
    expect(faults(map)).toBe(0);
  }
  expect(kept).toBeGreaterThan(1);
});

it('keeps a tile you took when you choose the one beside it', async () => {
  const { make, plan, show, raise, offers, take, settle } = await createMap();
  await make(4, COUNTRY);
  const first = await plan();
  await show();
  const [{ i, x, y }] = openCountry(first);
  const crossing = roads.indexOf(15);

  await raise(x, y);
  take(crossing);
  await settle();
  await raise(x + 1, y);
  const variants = offers().map(({ variant }) => variant);
  expect(variants, 'open ground where the road goes on').not.toContain(0);
  expect(variants).toContain(crossing);
  take(crossing);
  const { held } = await settle();
  expect([held[i], held[i + 1]]).toEqual([crossing, crossing]);
});

it('drives cars along the roads, one to a place', async () => {
  const { make, plan, show, drive } = await createMap();
  await make(3, { towns: 0.5 });
  const { held } = await plan();
  await show();

  const visited = new Set<number>();
  let driving = 0;
  for (let round = 0; round < 40; round++) {
    const cars = await drive(30);
    driving = cars.length;
    const places = new Set<string>();
    for (const { cell, enter, leave, along } of cars) {
      visited.add(cell);
      const sides = roads[held[cell]];
      expect(sides & (1 << enter), 'a road where it came in').not.toBe(0);
      expect(sides & (1 << leave), 'a road where it goes out').not.toBe(0);
      places.add([cell, enter, along >= 0.5].join());
    }
    expect(places.size, 'cars that share a place').toBe(cars.length);
  }
  const paved = held.filter((variant) => roads[variant] !== 0).length;
  expect(driving).toBeGreaterThan(CARS * 0.8);
  expect(visited.size / paved, 'share of the roads driven in 20 seconds').toBeGreaterThan(0.6);
});
