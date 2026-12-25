import { d, tgpu } from 'typegpu';
import { describe, expect, expectTypeOf, it } from 'vitest';
import * as machines from '../src/machines.ts';
import type { State } from '../src/machines.ts';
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
      { push: 1 },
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
    expect(() => machines.define('Dice', { states: { names: {} } })).toThrow(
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
      [{ events: {} }, "reserves 'events' as a definition member"],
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

describe('machines.step', () => {
  const Horse = machines.define('Horse', {
    events: ['startle'],
    states: {
      graze: {
        next: [
          { to: 'flee', on: 'startle' },
          { to: 'walk', after: 2 },
        ],
      },
      walk: {},
      flee: {
        next: [
          {
            to: 'graze',
            after: () => {
              'use gpu';
              return 1.5;
            },
          },
        ],
      },
    },
  });

  it('compiles waits into whole steps and binds nothing of its own', () => {
    const { root, log } = recordingRoot();
    const doing = root.createMutable(machines.Row);
    const step = machines.step(Horse, STEP);
    root
      .createComputePipeline({
        compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
          'use gpu';
          doing.$ = step(0, doing.$, 0);
        }),
      })
      .initSync();
    const wgsl = log.shaders.at(-1)!;
    expect(wgsl).toContain('>= 120u');
    expect(wgsl.match(/var<(storage|uniform)/g)).toHaveLength(1);
  });

  it('takes events only for a definition that has some, and refuses a step without a length', () => {
    const Lamp = machines.define('Lamp', { states: { off: {}, on: {} } });
    expectTypeOf<
      Parameters<ReturnType<typeof machines.step<'Horse', 'walk', 'startle'>>>
    >().toEqualTypeOf<[i: number, row: machines.Row, events: number]>();
    // @ts-expect-error - a lamp has no events to give
    void (() => machines.step(Lamp, STEP)(0, machines.start(Lamp.on, 0), 1));
    // @ts-expect-error - a horse's events are what it was sent
    void (() => machines.step(Horse, STEP)(0, machines.start(Horse.walk, 0)));
    expect(() => machines.step(Horse, 0)).toThrow('dt must be a positive number of seconds');
  });

  it('refuses a roll outside a step', () => {
    const { root } = recordingRoot();
    const drawn = root.createMutable(d.f32);
    const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      drawn.$ = machines.roll();
    });
    expect(() => root.createComputePipeline({ compute: kernel }).initSync()).toThrow(
      'Call `machines.roll` only in the guards',
    );
  });
});
