import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, std, type TgpuRoot } from 'typegpu';
import { afterEach, expect, it } from 'vitest';
import * as lists from '../src/lists.ts';
import * as machines from '../src/machines.ts';
import * as rows from '../src/rows.ts';
import * as table from '../src/table.ts';

const STEP = 1 / 60;
const COUNT = 4096;

let cleanup: (() => void) | undefined;

afterEach(() => {
  cleanup?.();
  cleanup = undefined;
});

async function setup() {
  const root = await gpuRoot();
  cleanup = () => root.destroy();
  return root;
}

const Actor = table.define('Actor', {
  device: { doing: machines.Row, inbox: d.u32 },
});

/** A table of `count` actors, and what steps them, `steps` at a time in one submit. */
function actors(
  root: TgpuRoot,
  count: number,
  next: (i: number, row: machines.Row, events: number) => machines.Row,
) {
  const all = table.create(root, Actor, { capacity: count });
  const { device } = all.gpu;
  const stepping = rows.each(root, all.live(), (i) => {
    'use gpu';
    const events = device.$[i].inbox;
    device.$[i].inbox = 0;
    device.$[i].doing = next(i, device.$[i].doing, events);
  });
  return {
    all,
    device,
    step(steps = 1, ...then: rows.Each[]) {
      const encoder = root.createCommandEncoder();
      const pass = encoder.beginComputePass();
      for (let k = 0; k < steps; k++) stepping.dispatch(pass);
      for (const each of then) each.dispatch(pass);
      pass.end();
      encoder.submit();
    },
    read: async () => (await all.buffers.device!.read()).map(({ doing }) => doing),
  };
}

const quiet =
  (next: (i: number, row: machines.Row) => machines.Row) =>
  (i: number, row: machines.Row, _events: number) => {
    'use gpu';
    return next(i, row);
  };

it('steps rows through guards, delays, hooks and the events the CPU writes', async () => {
  const root = await setup();
  const scared = root.createMutable(d.arrayOf(d.u32, 4));
  const entered = root.createMutable(d.arrayOf(d.u32, 4));
  const left = root.createMutable(d.arrayOf(d.u32, 4));
  const Mood = machines.define('Mood', {
    events: ['startle'],
    states: {
      calm: {
        enter: (i) => {
          'use gpu';
          entered.$[i] += 1;
        },
        next: [
          {
            to: 'flee',
            when: (i) => {
              'use gpu';
              return scared.$[i] === 1;
            },
          },
          { to: 'flee', on: 'startle' },
        ],
      },
      flee: {
        exit: (i) => {
          'use gpu';
          left.$[i] += 1;
        },
        next: [{ to: 'calm', after: 0.5 }],
      },
    },
  });
  const { all, step, read } = actors(root, 4, machines.step(Mood, STEP));
  const ids = [0, 1, 2, 3].map(() => all.add({ doing: machines.start(Mood.calm, 0) }));
  scared.write([1, 0, 0, 0]);
  step(); // enters calm
  all.fields.inbox.set(ids[1], Mood.events.startle);
  step();
  const states = async () => (await read()).map(({ state, age }) => [state, age]);
  expect(await states()).toEqual([
    [Mood.flee, 0],
    [Mood.flee, 0],
    [Mood.calm, 1],
    [Mood.calm, 1],
  ]);
  // The event was taken once: back in calm after half a second, the row stays there
  scared.write([0, 0, 0, 0]);
  step(31);
  expect(await states()).toEqual([
    [Mood.calm, 1],
    [Mood.calm, 1],
    [Mood.calm, 32],
    [Mood.calm, 32],
  ]);
  expect(await entered.read()).toEqual([2, 2, 1, 1]);
  expect(await left.read()).toEqual([1, 1, 0, 0]);
});

it('starts a row once whatever is sent after it, from the CPU or a kernel, sent or discarded', async () => {
  const root = await setup();
  const entered = root.createMutable(d.arrayOf(d.u32, 3));
  const Ring = machines.define('Ring', {
    events: ['fade'],
    states: {
      idle: { next: [{ to: 'idle', on: 'fade' }] },
      burning: {
        enter: (i) => {
          'use gpu';
          entered.$[i] += 1;
        },
        next: [{ to: 'idle', on: 'fade' }],
      },
    },
  });
  const { all, device, step, read } = actors(root, 3, machines.step(Ring, STEP));
  const ids = [0, 1, 2].map(() => all.add());
  step(3);

  // A start, a flush, then an event: the old mailbox lost the start here
  all.fields.doing.write(ids[0], machines.start(Ring.burning, 1));
  all.flush();
  all.fields.inbox.set(ids[0], Ring.events.fade);
  // A pass that is never submitted takes nothing
  const lost = root.createCommandEncoder().beginComputePass();
  rows
    .each(root, all.live(), () => {
      'use gpu';
    })
    .dispatch(lost);
  lost.end();
  // A kernel's start, over an event of its own
  const lighting = rows.each(root, { capacity: 1 }, () => {
    'use gpu';
    device.$[1].inbox = Ring.events.fade;
    device.$[1].doing = machines.start(Ring.burning, 1);
  });
  step(0, lighting);
  step();
  expect((await read()).map(({ state, age }) => [state, age])).toEqual([
    [Ring.burning, 0],
    [Ring.burning, 0],
    [Ring.idle, 4],
  ]);
  step();
  expect((await read())[0].state).toBe(Ring.burning);
  expect(await entered.read()).toEqual([1, 1, 0]);
});

it('shares each step’s roll among chances and rates, anew at every step of a row', async () => {
  const root = await setup();
  const Coin = machines.define('Coin', {
    states: {
      toss: {
        next: [
          { to: 'heads', chance: 0.25 },
          { to: 'tails', chance: 0.75 },
        ],
      },
      heads: { next: [{ to: 'out', chance: 0.1 }] },
      tails: { next: [{ to: 'out', rate: 1 }] },
      out: {},
    },
  });
  const { all, step, read } = actors(root, COUNT, quiet(machines.step(Coin, STEP)));
  // One seed for every row: the slot still tells their rolls apart
  for (let i = 0; i < COUNT; i++) all.add();
  const share = async (state: number, of = COUNT) =>
    (await read()).filter((row) => row.state === state).length / of;
  step();
  const [heads, tails] = [await share(Coin.heads), await share(Coin.tails)];
  expect(heads + tails).toBe(1);
  expect(Math.abs(heads - 0.25)).toBeLessThan(0.03);

  step(20);
  expect(Math.abs((await share(Coin.heads)) / heads - 0.9 ** 20)).toBeLessThan(0.05);
  step(40); // a second since the toss
  expect(Math.abs((await share(Coin.tails)) / tails - Math.exp(-1))).toBeLessThan(0.05);
});

it('draws even, independent numbers in hooks, between rows and between entries', async () => {
  const root = await setup();
  const drawn = root.createMutable(d.arrayOf(d.vec2f, COUNT));
  const Blink = machines.define('Blink', {
    states: {
      shut: { next: [{ to: 'open', after: STEP }] },
      open: {
        enter: (i) => {
          'use gpu';
          drawn.$[i] = d.vec2f(drawn.$[i].y, machines.roll());
        },
        next: [{ to: 'shut', after: STEP }],
      },
    },
  });
  const { all, step } = actors(root, COUNT, quiet(machines.step(Blink, STEP)));
  for (let i = 0; i < COUNT; i++) all.add();
  step(3); // open, shut, open

  const pairs = (await drawn.read()).map(({ x, y }) => [x, y]);
  const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / COUNT;
  const spread = (a: number[], b: number[]) =>
    mean(a.map((value, i) => (value - mean(a)) * (b[i] - mean(b)))) * 12;
  const [first, second] = [0, 1].map((k) => pairs.map((pair) => pair[k]));
  for (const values of [first, second]) {
    expect(Math.min(...values)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...values)).toBeLessThan(1);
    expect(Math.abs(mean(values) - 0.5)).toBeLessThan(0.02);
    expect(Math.abs(spread(values, values) - 1)).toBeLessThan(0.06);
  }
  // One row's draws say nothing of its next, nor of the next row's
  expect(Math.abs(spread(first, second))).toBeLessThan(0.06);
  expect(Math.abs(spread(first, [...first.slice(1), first[0]]))).toBeLessThan(0.06);
});

it('visits the rows a step left in each state, listed as it steps them', async () => {
  const root = await setup();
  const count = 1000; // not a whole number of workgroups
  const Tide = machines.define('Tide', {
    states: { low: { next: [{ to: 'high', after: STEP }] }, high: {}, slack: {} },
  });
  const next = machines.step(Tide, STEP);
  const byState = lists.create(root, { capacity: count }, { groups: Tide.names.length });
  const { all, step } = actors(root, count, (i, row, _events) => {
    'use gpu';
    const stepped = next(i, row);
    byState.append(stepped.state, i);
    return stepped;
  });
  const ids = Array.from({ length: count }, (_, i) =>
    all.add({ doing: { state: i % 3 === 0 ? Tide.slack : Tide.low, age: 0, seed: 0 } }),
  );
  for (let i = 9; i < count; i += 10) all.remove(ids[i]);
  const visits = root.createMutable(d.arrayOf(d.atomic(d.u32), count));
  const visitor = (state: number, amount: number) =>
    rows.each(root, byState.groups[state], (i) => {
      'use gpu';
      std.atomicAdd(visits.$[i], amount);
    });
  const publish: rows.Each = { dispatch: byState.finish, initAsync: byState.initAsync };
  step(1, publish, visitor(Tide.high, 1), visitor(Tide.slack, 100));
  const expected = Array.from({ length: count }, (_, i) => {
    if (i % 10 === 9) return 0;
    return i % 3 === 0 ? 100 : 1;
  });
  expect(await visits.read()).toEqual(expected);
});
