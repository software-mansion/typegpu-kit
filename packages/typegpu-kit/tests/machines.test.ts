import { d, tgpu, type TgpuComputePass } from 'typegpu';
import { describe, expect, expectTypeOf, it } from 'vitest';
import * as machines from '../src/machines.ts';
import type { State } from '../src/machines.ts';
import type { Dispatches } from '../src/lists.ts';
import * as frames from '../src/frames.ts';
import { recordingRoot } from '../src/testing.ts';

const STEP = 1 / 60;

describe('machines.define', () => {
  it('numbers the states in order, brands them with the name and checks the definition', () => {
    const Door = machines.define('Door', {
      events: ['push'],
      states: { shut: { next: [{ to: 'open', on: 'push' }] }, open: {} },
    });
    expect([Door.shut, Door.open, Door.names, Door.events]).toEqual([
      0,
      1,
      ['shut', 'open'],
      ['push'],
    ]);
    expect(Door.nameOf(Door.open)).toBe('open');
    expectTypeOf(Door.open).toEqualTypeOf<State<'Door', 'open'>>();
    expectTypeOf(Door.nameOf(Door.shut)).toEqualTypeOf<'shut' | 'open'>();
    expectTypeOf<machines.StateOf<typeof Door>>().toEqualTypeOf<State<'Door', 'open' | 'shut'>>();
    expectTypeOf<machines.EventOf<typeof Door>>().toEqualTypeOf<'push'>();

    expect(() =>
      machines.define('Typed', {
        events: ['startle'],
        states: {
          calm: {
            next: [
              // @ts-expect-error -- no such state
              { to: 'fleee' },
              // @ts-expect-error -- no such event
              { to: 'flee', on: 'startel' },
              // @ts-expect-error -- a guard returns a boolean
              { to: 'flee', when: (i: number) => i },
            ],
          },
          flee: {},
        },
      }),
    ).toThrow("sets `to` to 'fleee'");
    // @ts-expect-error -- a member's name
    expect(() => machines.define('Dice', { states: { roll: {} } })).toThrow(
      'as a definition member',
    );
    const Gait = machines.define('Gait', { states: { walk: {} } });
    const Mood = machines.define('Mood', { states: { calm: {} } });
    // @ts-expect-error -- states of two machines don't compare
    expect(Gait.walk === Mood.calm).toBe(true);
  });

  it('throws for what the types catch, for callers without them', () => {
    const cases: [object, string, string[]?][] = [
      [{}, 'a machine needs a state'],
      [{ a: { next: [{ to: 'b' }] } }, "sets `to` to 'b'. Use the name of a defined state."],
      [
        { a: { next: [{ to: 'a', on: 'x' }] } },
        "sets `on` to 'x'. Use the name of a defined event.",
      ],
      [{ a: { next: [{ to: 'a', after: -1 }] } }, 'has `after` set to -1 s'],
      [
        {
          a: {
            next: [
              { to: 'a', chance: 0.6 },
              { to: 'a', chance: 0.6 },
            ],
          },
        },
        'add up to 1.2',
      ],
      [{ a: { next: [{ to: 'a', chance: 0.5, rate: 1 }] } }, 'has a chance and a rate'],
      [{ a: { next: [{ to: 'a', rate: 0 }] } }, 'has `rate` set to 0'],
      [{ start: {} }, "reserves 'start' as a definition member"],
      [{ b: {}, 1: {} }, "rejects numeric state name '1'"],
      [{ a: {}, ['__proto__']: {} }, "'__proto__' can't name a state"],
      [{ a: {} }, 'unique events', ['x', 'x']],
      [{ a: {} }, 'at most 31', Array.from({ length: 32 }, (_, i) => `e${i}`)],
    ];
    for (const [states, message, events] of cases) {
      // oxlint-disable-next-line typescript/no-explicit-any -- what plain JavaScript passes
      expect(() => machines.define('Bad', { events, states } as any)).toThrow(message);
    }
  });
});

describe('machines.run', () => {
  it('enters the first state at the first step, then counts the time in it, valid steps only', () => {
    const log: string[] = [];
    const lengths = [0.5, 0.3];
    const Light = machines.define('Light', {
      states: {
        off: {
          enter: (i) => log.push(`enter off ${i}`),
          next: [{ to: 'on', after: (i) => lengths[i]! }],
        },
        on: { enter: (i) => log.push(`enter on ${i}`) },
      },
    });
    const lights = machines.run(Light, { count: 2 });
    expect(lights.state()).toBe(Light.off);
    lights.step(STEP);
    expect([log, lights.since()]).toEqual([['enter off 0', 'enter off 1'], 0]);
    for (const dt of [NaN, Infinity, -1, 0]) lights.step(dt);
    expect(lights.since()).toBe(0);
    for (let k = 0; k < 29; k++) lights.step(STEP);
    expect([lights.state(0), lights.state(1)]).toEqual([Light.off, Light.on]);
    expect(lights.since()).toBeCloseTo(29 * STEP);
    lights.step(STEP);
    expect([lights.state(), lights.since()]).toEqual([Light.on, 0]);
    expect(log.slice(2)).toEqual(['enter on 1', 'enter on 0']);
  });

  it('takes the first transition that holds, at most one a step, exiting before entering', () => {
    let hungry = false;
    let scared = false;
    const log: string[] = [];
    const Mood = machines.define('Mood', {
      states: {
        calm: {
          exit: () => log.push(`exit calm in ${mood.state()}`),
          next: [
            { to: 'flee', when: () => scared },
            { to: 'graze', when: () => hungry },
          ],
        },
        graze: { next: [{ to: 'flee', when: () => scared }] },
        flee: { enter: () => log.push(`enter flee in ${mood.state()}`) },
      },
    });
    const mood = machines.run(Mood);
    mood.step(STEP);
    hungry = true;
    scared = true;
    mood.step(STEP);
    expect(mood.state()).toBe(Mood.flee);
    expect(log).toEqual(['exit calm in 0', 'enter flee in 2']);
    mood.start(0, Mood.calm);
    mood.step(STEP); // enters calm
    scared = false;
    mood.step(STEP);
    expect(mood.state()).toBe(Mood.graze);
    scared = true;
    mood.step(STEP);
    expect(mood.state()).toBe(Mood.flee);
  });

  it('gives an event to the next step only, and what a hook sends or starts to the step after', () => {
    const Pair = machines.define('Pair', {
      events: ['poke'],
      states: {
        idle: {
          next: [
            { to: 'poked', on: 'poke', when: (i) => i === 0 || ready },
            { to: 'idle', after: 100 },
          ],
        },
        poked: { enter: (i) => i === 0 && pair.send.poke(1) },
      },
    });
    let ready = false;
    const pair = machines.run(Pair, { count: 2 });
    pair.step(STEP);
    pair.send.poke(1); // ignored: its guard doesn't hold, and the event is dropped
    pair.step(STEP);
    ready = true;
    pair.step(STEP);
    expect(pair.state(1)).toBe(Pair.idle);
    pair.send.poke(0);
    pair.step(STEP); // 0 is poked, and pokes 1
    expect([pair.state(0), pair.state(1)]).toEqual([Pair.poked, Pair.idle]);
    pair.step(STEP);
    expect(pair.state(1)).toBe(Pair.poked);

    const log: string[] = [];
    const Wave = machines.define('Wave', {
      events: ['push'],
      states: {
        still: {
          exit: (i) => i === 3 && wave.start(3, Wave.fallen),
          next: [
            { to: 'rising', when: (i) => i === 1 },
            { to: 'rising', on: 'push' },
          ],
        },
        rising: {
          enter: (i) => {
            log.push(`rise ${i}`);
            wave.start(0, Wave.fallen);
            wave.start(2, Wave.fallen);
          },
        },
        fallen: { enter: (i) => log.push(`fall ${i}`) },
      },
    });
    const wave = machines.run(Wave, { count: 4 });
    wave.step(STEP);
    wave.send.push(3);
    wave.step(STEP);
    expect(log).toEqual(['rise 1']);
    // A start from an exit wins over the transition
    expect([wave.state(0), wave.state(2), wave.state(3)]).toEqual([
      Wave.fallen,
      Wave.fallen,
      Wave.fallen,
    ]);
    wave.step(STEP);
    expect(log).toEqual(['rise 1', 'fall 0', 'fall 2', 'fall 3']);
  });

  it('shares one roll a step among chances in order, and gives a rate its share by step length', () => {
    const Walk = machines.define('Walk', {
      events: ['done'],
      states: {
        walk: {
          next: [
            { to: 'die', on: 'done', chance: 0.05 },
            { to: 'taunt', on: 'done', chance: 0.15 },
            { to: 'idle', on: 'done' },
          ],
        },
        die: {},
        taunt: {},
        idle: {},
      },
    });
    const walked = (roll: number) => {
      const walker = machines.run(Walk, { random: () => roll });
      walker.step(STEP);
      walker.send.done();
      walker.step(STEP);
      return Walk.nameOf(walker.state());
    };
    expect([0, 0.049, 0.05, 0.19, 0.2, 0.99].map(walked).join()).toBe(
      'die,die,taunt,taunt,idle,idle',
    );

    const Lamp = machines.define('Lamp', {
      states: {
        // Half the time out in a second
        lit: {
          next: [
            { to: 'flicker', chance: 0.25 },
            { to: 'out', rate: Math.LN2 },
          ],
        },
        flicker: {},
        out: {},
      },
    });
    const lamp = (roll: number, dt: number) => {
      const lit = machines.run(Lamp, { random: () => roll });
      lit.step(dt);
      lit.step(dt);
      return Lamp.nameOf(lit.state());
    };
    // A second's step takes [0.25, 0.75); half a second's 1 - 2^-0.5 after the chance; ten cut at 1
    expect([0.2, 0.3, 0.74, 0.76].map((roll) => lamp(roll, 1)).join()).toBe('flicker,out,out,lit');
    expect([0.53, 0.55].map((roll) => lamp(roll, 0.5)).join()).toBe('out,lit');
    expect(lamp(0.999, 10)).toBe('out');
  });

  it('tells subscribers at a start and once after a step that changed states, until they stop', () => {
    const Flow = machines.define('Flow', {
      events: ['play'],
      states: {
        title: { next: [{ to: 'playing', on: 'play' }] },
        playing: { enter: (i) => i === 0 && flow.start(1, Flow.playing) },
      },
    });
    const flow = machines.run(Flow, { count: 2 });
    const told: string[] = [];
    const stop = flow.subscribe(() =>
      told.push(`${Flow.nameOf(flow.state(0))} ${Flow.nameOf(flow.state(1))}`),
    );
    flow.step(STEP);
    flow.step(STEP);
    expect(told).toEqual([]);
    flow.send.play(0);
    flow.step(STEP); // 0 plays, and starts 1
    expect(told).toEqual(['playing playing']);
    flow.start(0, Flow.title);
    expect(told).toEqual(['playing playing', 'title playing']);
    stop();
    flow.step(STEP);
    flow.send.play(0);
    flow.step(STEP);
    expect(flow.state(0)).toBe(Flow.playing);
    expect(told).toHaveLength(2);

    expect(() => flow.state(2)).toThrow('machines 0 to 1, not 2');
    expect(() => flow.send.play(-1)).toThrow('not -1');
    expect(() => flow.start(0, 5 as typeof Flow.title)).toThrow('no state 5');
    expect(() => machines.run(Flow, { count: 0 })).toThrow('count must be');
  });
});

/** A roll for resolving shaders: the row and its tick, in thousandths. */
const counted = (i: number, tick: number) => {
  'use gpu';
  return d.f32(i + tick) / 1000;
};

/** The words of a buffer the rows wrote, by its label. */
const wordsOf = (recording: ReturnType<typeof recordingRoot>, label: string) => {
  const buffer = recording.log.writes.find((write) => write.buffer.label === label)?.buffer;
  return buffer ? new Uint32Array(recording.bytes(buffer).buffer.slice(0)) : new Uint32Array();
};

type Stepping = { step(pass: TgpuComputePass, frame: frames.Frame): void };
const stepOnce = (root: ReturnType<typeof recordingRoot>['root'], machine: Stepping) => {
  const encoder = root.createCommandEncoder();
  const pass = encoder.beginComputePass();
  machine.step(pass, frames.manual().begin(encoder, 0));
  pass.end();
};

describe('machines.create', () => {
  const Herd = machines.define('Herd', {
    events: ['startle', 'calm'],
    states: {
      graze: {
        next: [
          { to: 'flee', on: 'startle' },
          { to: 'walk', after: 2 },
        ],
      },
      walk: { next: [{ to: 'graze', after: 1 }] },
      flee: { next: [{ to: 'graze', on: 'calm' }] },
    },
  });

  it('uploads starts and sends at the flush or else the step, adding to what no step took', () => {
    const recording = recordingRoot();
    const { root } = recording;
    const herd = machines.create(root, Herd, { capacity: 8, step: STEP });
    const rows = () => wordsOf(recording, 'Herd_rows');
    const mail = () => wordsOf(recording, 'Herd_mail');
    const manual = frames.manual();
    let frame = manual.begin(root.createCommandEncoder(), 0);
    const step = () => {
      const pass = frame.encoder.beginComputePass();
      herd.step(pass, frame);
      pass.end();
      frame.encoder.submit();
      manual.settle(frame, 'submitted');
    };
    herd.start(3, Herd.flee);
    herd.send.calm(3);
    herd.send.startle(5);
    expect(rows()[3 * 2]).toBe(undefined);
    herd.flush(frame);
    expect([rows()[3 * 2], rows()[3 * 2 + 1], mail()[3], mail()[5]]).toEqual([
      Herd.flee,
      0,
      (0x80000000 | 2) >>> 0,
      1,
    ]);
    herd.send.calm(5);
    herd.flush(frame);
    expect(mail()[5]).toBe(3);
    step();
    frame = manual.begin(root.createCommandEncoder(), 1);
    herd.start(4, Herd.flee);
    herd.send.calm(5);
    step();
    expect([rows()[4 * 2], mail()[5]]).toEqual([Herd.flee, 2]);
  });

  it('defers new inputs across passes and views and rejects a conflicting flush before writing', () => {
    const { root, log } = recordingRoot();
    const herd = machines.create(root, Herd, { capacity: 4, step: STEP });
    const manual = frames.manual();
    const frame = manual.begin(root.createCommandEncoder(), 0);
    const pass = frame.encoder.beginComputePass();
    herd.step(pass, frame);
    pass.end();
    herd.start(2, Herd.walk);
    herd.send.startle(3);
    const before = log.writes.length;
    const view = frame.with({ dt: STEP });
    expect(() => herd.flush(view)).toThrow('before the first step');
    const again = frame.encoder.beginComputePass();
    herd.step(again, view);
    again.end();
    expect(log.writes).toHaveLength(before);
    manual.settle(frame, 'discarded');
    const retry = manual.begin(root.createCommandEncoder(), 1);
    herd.flush(retry);
    expect(log.writes.length).toBeGreaterThan(before);
    manual.settle(retry, 'discarded');
  });

  it('writes starts, and events alone, in consecutive slots at once', () => {
    const recording = recordingRoot();
    const { root, log } = recording;
    const herd = machines.create(root, Herd, { capacity: 1024, step: STEP });
    const before = log.writes.length;
    for (let slot = 0; slot < 1000; slot++) herd.start(slot, Herd.walk);
    herd.start(1010);
    for (let slot = 1012; slot < 1016; slot++) herd.send.calm(slot);
    herd.flush(frames.manual().begin(root.createCommandEncoder(), 0));
    // The rows, the CPU's events, the kernels' events cleared, and the roll ticks
    const writes = log.writes
      .slice(before)
      .map(({ buffer, offset, size }) => `${buffer.label} ${offset}+${size}`);
    expect(writes.join(', ')).toBe(
      'Herd_rows 0+8000, Herd_mail 0+4000, Herd_inbox 0+4000, Herd_ticks 0+4000, Herd_rows 8080+8, ' +
        'Herd_mail 4040+4, Herd_inbox 4040+4, Herd_ticks 4040+4, Herd_mail 4048+16',
    );
    const rows = wordsOf(recording, 'Herd_rows');
    expect([rows[999 * 2], rows[1010 * 2]]).toEqual([Herd.walk, Herd.graze]);
  });

  it('resolves a step and shaders that read the rows, naming the inject they miss', () => {
    const recording = recordingRoot();
    const { root } = recording;
    const scared = root.createReadonly(d.arrayOf(d.f32, 64));
    const Mood = machines.define('Mood', {
      events: ['startle'],
      states: {
        calm: {
          next: [
            {
              to: 'flee',
              when: (i) => {
                'use gpu';
                return scared.$[i] > 0.5;
              },
            },
            { to: 'flee', on: 'startle' },
          ],
        },
        flee: { next: [{ to: 'calm', after: 1.5 }] },
      },
    });
    const moods = machines.create(root, Mood, { capacity: 64, step: STEP });
    stepOnce(root, moods);
    const step = recording.log.shaders.at(-1)!;
    expect(step).toContain('fn Mood_next');
    expect(step).toContain('90u'); // 1.5 s at 60 steps a second

    // A shader reads two sets of one definition through their bound members, with nothing piped
    const others = machines.create(root, Mood, { capacity: 64, step: STEP });
    const out = root.createMutable(d.arrayOf(d.f32, 64));
    const read = tgpu.computeFn({ workgroupSize: [64], in: { gid: d.builtin.globalInvocationId } })(
      ({ gid }) => {
        'use gpu';
        if (moods.gpu.state(gid.x) === Mood.flee) out.$[gid.x] = moods.gpu.since(gid.x);
        others.gpu.send.startle(gid.x);
      },
    );
    const wgsl = tgpu.resolve([root.createComputePipeline({ compute: read })]);
    expect(wgsl.match(/var<storage, read_write> Mood_inbox\w*/g)).toEqual([
      'var<storage, read_write> Mood_inbox',
    ]);
    expect(wgsl.match(/var<storage, read> Mood_rows\w*/g)).toEqual([
      'var<storage, read> Mood_rows',
    ]);

    const unpiped = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      if (Herd.state(0) === Herd.flee) return;
    });
    expect(() => tgpu.resolve([root.createComputePipeline({ compute: unpiped })])).toThrow(
      "The pipeline is missing a fill for `Herd`'s rows",
    );
  });

  it('starts rows from kernels given kernelStarts, and rolls only in the step', () => {
    const { root } = recordingRoot();
    const Spark = machines.define('Spark', {
      states: {
        lit: {
          enter: (i) => {
            'use gpu';
            if (Spark.roll(i) < 0.5) Spark.start(i, Spark.out);
          },
        },
        out: {},
      },
    });
    const spawn = tgpu.computeFn({
      workgroupSize: [64],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      Spark.start(gid.x, Spark.lit);
    });
    const sparks = machines.create(root, Spark, {
      capacity: 64,
      step: STEP,
      roll: counted,
      kernelStarts: true,
    });
    const rolling = tgpu.computeFn({
      workgroupSize: [1],
      in: { gid: d.builtin.globalInvocationId },
    })(() => {
      'use gpu';
      if (Spark.roll(0) > 2) return;
    });
    const resolve = (rows: Pick<typeof sparks, 'inject'>, compute: typeof spawn) =>
      tgpu.resolve([root.pipe(rows.inject()).createComputePipeline({ compute })]);
    stepOnce(root, sparks);
    expect(resolve(sparks, spawn)).toContain('atomicStore');
    const unstarted = machines.create(root, Spark, { capacity: 64, step: STEP, roll: counted });
    expect(() => resolve(unstarted, spawn)).toThrow('given `kernelStarts`');
    expect(() => resolve(sparks, rolling)).toThrow('only in step guards, hooks');
  });

  it('lists rows by state in the step, for a kernel dispatched or a draw made over a list', () => {
    const { root, log } = recordingRoot();
    const out = root.createMutable(d.arrayOf(d.f32, 100));
    const herd = machines.create(root, Herd, {
      capacity: 100,
      step: STEP,
      lists: [Herd.flee, Herd.walk],
    });
    const listed = herd.lists.flee;
    expectTypeOf(listed).toEqualTypeOf<Dispatches>();
    // @ts-expect-error -- only selected states have lists
    expect(herd.lists.graze).toBeUndefined();
    const flee = tgpu.computeFn({ workgroupSize: [64], in: { gid: d.builtin.globalInvocationId } })(
      ({ gid }) => {
        'use gpu';
        if (gid.x >= listed.count()) return;
        const i = listed.slot(gid.x);
        out.$[i] = herd.gpu.since(i);
      },
    );
    const fleeing = root.createComputePipeline({ compute: flee });
    const encoder = root.createCommandEncoder();
    const pass = encoder.beginComputePass();
    const before = log.events.length;
    herd.step(pass, frames.manual().begin(encoder, 0));
    pass.setPipeline(fleeing);
    listed.dispatch(pass);
    pass.end();
    expect(log.events.slice(before, -1)).toEqual(['dispatch', 'dispatch', 'dispatch-indirect']);
    expect(log.shaders.join('\n')).toContain('workgroupBarrier');
    herd.destroy();
    expect(log.alive().join()).not.toContain('Herd_');

    const options = { capacity: 4, step: STEP };
    expect(() =>
      machines.create(root, Herd, { ...options, lists: [Herd.flee, Herd.flee] }),
    ).toThrow("'flee' twice");
    expect(() =>
      machines.create(root, Herd, { ...options, lists: [3 as typeof Herd.flee] }),
    ).toThrow("isn't a state of 'Herd'");
    const Other = machines.define('Other', { states: { flee: {} } });
    // @ts-expect-error -- a state of another definition
    machines.create(root, Herd, { ...options, lists: [Other.flee] }).destroy();

    // Per-state indirect draws turn named state lists into Draws & Dispatches
    const drawn = machines.create(root, Herd, {
      ...options,
      lists: [Herd.flee, Herd.graze],
      draws: { flee: { vertexCount: 6 } },
    });
    expect([typeof drawn.lists.flee.draw, typeof drawn.lists.flee.dispatch]).toEqual([
      'function',
      'function',
    ]);
    // @ts-expect-error -- graze has no draw configured
    expect(drawn.lists.graze.draw).toBeUndefined();
    expect(() =>
      machines.create(root, Herd, {
        ...options,
        lists: [Herd.flee],
        // @ts-expect-error -- graze is not in lists
        draws: { graze: { vertexCount: 6 } },
      }),
    ).toThrow(/not in `lists`/);
  });

  it('rolls from randf by default, starts ticks where `random` draws, and checks its options', () => {
    const recording = recordingRoot();
    const { root } = recording;
    const Coin = machines.define('Coin', {
      states: { heads: { next: [{ to: 'tails', chance: 0.5 }] }, tails: {} },
    });
    const coins = machines.create(root, Coin, { capacity: 4, step: STEP, random: () => 0.25 });
    coins.start(2);
    stepOnce(root, coins);
    expect(recording.log.shaders.at(-1)).toContain('randSeed2');
    expect(wordsOf(recording, 'Coin_ticks')[2]).toBe(2 ** 22);

    expect(() => machines.create(root, Herd, { capacity: 0, step: STEP })).toThrow('capacity');
    expect(() => machines.create(root, Herd, { capacity: 4, step: 0 })).toThrow(
      'step must be a positive',
    );
    const limited = recordingRoot({ limits: { maxComputeWorkgroupsPerDimension: 4 } });
    expect(() => machines.create(limited.root, Herd, { capacity: 257, step: STEP })).toThrow(
      'The largest capacity it allows is 256.',
    );
    const herd = machines.create(root, Herd, { capacity: 4, step: STEP });
    expect(() => herd.send.startle(4)).toThrow('slots 0 to 3, not 4');
    expect(() => herd.start(0, 7 as typeof Herd.flee)).toThrow('no state 7');
  });
});
