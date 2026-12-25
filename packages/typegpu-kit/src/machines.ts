/**
 * Defines states and transitions for machines that run on the CPU or for each row on the GPU, where
 * a row keeps its machine in a field of its own.
 *
 * @module
 * @binds what the guards and hooks read
 * @owns nothing: the rows are yours
 * @records nothing: call `step`'s function from a kernel that visits the rows, such as `rows.each`
 */

import { d, tgpu } from 'typegpu';
import { named } from './named.ts';

declare const stateBrand: unique symbol;
declare const stateKey: unique symbol;
/** Identifies a state by its index in machine `N`. Compiles to a literal in WGSL. */
export type State<N extends string = string, K extends string = string> = number & {
  readonly [stateBrand]: N;
  readonly [stateKey]: K;
};

/**
 * Tests whether machine `i` can take a transition. On the GPU, it is a shader function and `i` is
 * a row slot. On the CPU, `i` is the machine index.
 */
export type Guard = (i: number) => boolean;

/** Runs when machine `i` enters or leaves a state. On the GPU, it is a shader function. */
export type Hook = (i: number) => void;

/** Defines a transition out of a state. Every specified condition must hold. */
export interface Transition<K extends string, E extends string> {
  /** Names the destination state. */
  readonly to: K;
  /**
   * Allows the transition when the guard returns true. Checked last, after the other conditions
   * hold.
   */
  readonly when?: Guard;
  /**
   * Sets the delay in seconds after entering the state. A function computes the delay for machine
   * `i`.
   */
  readonly after?: number | ((i: number) => number);
  /** Requires this event in the current step. */
  readonly on?: E;
  /**
   * Assigns the transition a share of one roll in [0, 1) per step. The state's chances and rates
   * take consecutive shares of that roll in order. Chances of `0.05`, `0.15` and `0.3` receive 5,
   * 15 and 30 % respectively. The chances must sum to at most 1.
   */
  readonly chance?: number;
  /**
   * Sets an average transition rate per second. For a step of `dt` seconds, reserves a share `1 -
   * e^(-rate * dt)` of the roll after earlier shares. Truncates shares at 1.
   */
  readonly rate?: number;
}

/** Defines hooks for entering and leaving a state, and its outgoing transitions. */
export interface StateSpec<K extends string, E extends string> {
  /** Runs when a step enters the state, after the prior state's `exit`. */
  readonly enter?: Hook;
  /** Runs when a step leaves the state, before the next state's `enter`. */
  readonly exit?: Hook;
  /**
   * Lists transitions in the order each step checks them. The first whose conditions hold is
   * taken.
   */
  readonly next?: readonly Transition<K, E>[];
}

const RESERVED = [
  'name',
  'names',
  'events',
  'nameOf',
  'on',
  '~parts',
] as const;
type Reserved = (typeof RESERVED)[number];

const numeric = (name: string) => String(Number(name)) === name;

/** CPU starts from hooks enter one step later to avoid entering twice in the same step. */
const ENTERS = 1;
const ENTERS_LATER = 2;

/** Reserves one bit per event in a `u32`. */
const MAX_EVENTS = 31;
/** Reports that no transition matched, distinct from a transition back to the same state. */
const NONE = 0xffffffff;
/** The age of a row whose next step enters its state. */
const ENTERING = 0xffffffff;
/**
 * Allows rounding error in sums of CPU step durations when comparing against `after`, in seconds.
 */
const EPSILON = 1e-6;

interface Edge {
  readonly to: number;
  readonly mask: number;
  readonly after: number | ((i: number) => number);
  readonly when: Guard | undefined;
  /** Records whether the transition uses a chance or rate. Both are 0 otherwise. */
  readonly rolled: boolean;
  readonly chance: number;
  readonly rate: number;
}

interface Compiled {
  readonly enter: Hook | undefined;
  readonly exit: Hook | undefined;
  readonly next: readonly Edge[];
  readonly rolls: boolean;
}

/**
 * Holds one row's machine: its state, the steps since it entered and the seed of its rolls. Put it
 * in the row's struct. A zeroed one is in the first state, without having run its `enter`.
 */
export const Row = d.struct({ state: d.u32, age: d.u32, seed: d.u32 }).$name('Machine');
export type Row = d.Infer<typeof Row>;

/** Provides state names and event bits shared by every definition. */
export interface Members<N extends string, K extends string, E extends string> {
  /** Labels types and WGSL. It is not a lookup key. */
  readonly name: N;
  /** Lists states in order. Each state's index is its number. Machines start in the first state. */
  readonly names: readonly K[];
  /** Lists events in order. */
  readonly events: readonly E[];
  /** Returns a state name for labels and logs. */
  nameOf(state: State<N, K>): K;
  /** Gives each event's bit, for the `events` a GPU step takes, as in `Gait.on.startle`. */
  readonly on: { readonly [P in E]: number };
  readonly '~parts': readonly Compiled[];
}

/** Defines states and transitions. Needs no root. */
export type Definition<N extends string, K extends string, E extends string> = Members<N, K, E> & {
  readonly [P in K]: State<N, P>;
};

// oxlint-disable-next-line typescript/no-explicit-any -- matches a definition of any states and events
export type AnyDefinition = Members<any, any, any>;

/** Extracts the branded state type from a definition. */
export type StateOf<D extends AnyDefinition> = State<D['name'], D['names'][number]>;

/** Extracts the event names from a definition. */
export type EventOf<D extends AnyDefinition> = D['events'][number];

/** JavaScript lists integer keys first, so numeric state names would change the declared order. */
type Unnumbered = {
  readonly [
    index: number
  ]: 'a number, which JavaScript orders before the other states, names no state';
};

type Validated<K extends string, E extends string> = {
  readonly [P in K]: P extends Reserved
    ? `'${P}' is a member of every definition; name the state otherwise`
    : StateSpec<NoInfer<K>, NoInfer<E>>;
};

/**
 * Writes each transition's roll interval [from, until) at `2k` in `bounds`. Uses chances directly
 * and converts rates for steps of `dt` seconds. Assigns shares in order and truncates at 1.
 */
function fillShares(next: readonly Edge[], dt: number, bounds: Float64Array) {
  let share = 0;
  for (let k = 0; k < next.length; k++) {
    const edge = next[k];
    const from = share;
    if (edge.chance > 0) share += edge.chance;
    else if (edge.rate > 0) share -= Math.expm1(-edge.rate * dt);
    bounds[k * 2] = Math.min(from, 1);
    bounds[k * 2 + 1] = Math.min(share, 1);
  }
}

/**
 * Declares states, ordered transitions and events for a state machine. Each state can run hooks
 * when entered or left. Use `run` on the CPU with plain functions, or `step` on the GPU with
 * shader functions that take row slots. Needs no root, so define it where the resources its hooks
 * read live.
 *
 * `name` brands states such as `State<'Mood', 'calm'>` and labels WGSL functions and errors. It is not a lookup
 * key. Throws for undeclared transition targets or events, invalid delays, chances or rates,
 * chances that sum above 1, or a transition with both a chance and a rate. Also throws for missing
 * states, duplicate events, more than 31 events, numeric state names or reserved names such as
 * `on` and `__proto__`.
 *
 * @param name a label for types and WGSL
 * @param spec the events, then the states; machines start in the first
 * @returns a definition that `run` runs on the CPU and `step` runs per row on the GPU
 */
export function define<const N extends string, K extends string, const E extends string = never>(
  name: N,
  spec: { readonly events?: readonly E[]; readonly states: Validated<K, E> & Unnumbered },
): Definition<N, K, E> {
  const events = spec.events ?? [];
  const states = spec.states as unknown as Record<K, StateSpec<K, E>>;
  const names = Object.keys(states) as K[];
  const where = `machines.define('${name}')`;

  if (names.length === 0) throw new Error(`${where}: a machine needs a state.`);
  if (events.length > MAX_EVENTS || new Set(events).size !== events.length) {
    throw new RangeError(
      `${where} accepts at most ${MAX_EVENTS} unique events, got ${events.join(', ')}.`,
    );
  }
  // `{ __proto__: … }` sets the object prototype instead of declaring a state
  const prototype = Object.getPrototypeOf(states);
  if (
    (prototype !== Object.prototype && prototype !== null) ||
    names.some((key) => key === '__proto__')
  ) {
    throw new Error(`${where}: '__proto__' can't name a state.`);
  }
  for (const state of names) {
    if ((RESERVED as readonly string[]).includes(state)) {
      throw new Error(
        `${where} reserves '${state}' as a definition member. Choose another state name.`,
      );
    }
    if (numeric(state)) {
      throw new Error(
        `${where} rejects numeric state name '${state}' because JavaScript orders numeric keys first. Choose a nonnumeric name.`,
      );
    }
  }

  const compiled = names.map((state): Compiled => {
    const { enter, exit, next = [] } = states[state];
    let share = 0;
    const edges = next.map((edge, k): Edge => {
      const at = `${where}: '${state}', transition ${k}`;
      const to = names.indexOf(edge.to);
      if (to < 0)
        throw new Error(`${at} sets \`to\` to '${edge.to}'. Use the name of a defined state.`);
      let mask = 0;
      if (edge.on !== undefined) {
        const bit = events.indexOf(edge.on);
        if (bit < 0)
          throw new Error(`${at} sets \`on\` to '${edge.on}'. Use the name of a defined event.`);
        mask = 2 ** bit;
      }
      const after = edge.after ?? 0;
      if (typeof after === 'number' && !(after >= 0 && Number.isFinite(after))) {
        throw new RangeError(
          `${at} has \`after\` set to ${after} s. Use a finite number of seconds at or above 0.`,
        );
      }
      const { chance = 0, rate = 0 } = edge;
      if (edge.chance !== undefined && edge.rate !== undefined) {
        throw new Error(`${at} has a chance and a rate; give one.`);
      }
      if (edge.chance !== undefined) {
        if (!(chance > 0 && chance <= 1)) {
          throw new RangeError(
            `${at} has \`chance\` set to ${chance}. Use a value greater than 0 and at most 1.`,
          );
        }
        share += chance;
        if (share > 1 + 1e-9) {
          throw new RangeError(
            `${where}: the chances out of '${state}' add up to ${share}, past 1.`,
          );
        }
      }
      if (edge.rate !== undefined && !(rate > 0 && Number.isFinite(rate))) {
        throw new RangeError(
          `${at} has \`rate\` set to ${rate}. Use a finite number of transitions a second, above 0.`,
        );
      }
      const rolled = chance > 0 || rate > 0;
      return { to, mask, after, when: edge.when, rolled, chance, rate };
    });
    return { enter, exit, next: edges, rolls: edges.some((edge) => edge.rolled) };
  });

  const definition: Record<string, unknown> = {
    name,
    names,
    events,
    nameOf: (value: State<N, K>) => {
      const found = names[value];
      if (found === undefined) throw new RangeError(`${where} has no state ${value}.`);
      return found;
    },
    on: Object.fromEntries(events.map((event, bit) => [event, 2 ** bit])),
    '~parts': compiled,
  };
  names.forEach((key, index) => {
    definition[key] = index;
  });

  return definition as unknown as Definition<N, K, E>;
}

export interface RunOptions {
  /** Sets the number of CPU machines, each with its own index. Default 1. */
  readonly count?: number;
  /**
   * Draws a number in [0, 1) for each step in a state with chances or rates. Default
   * `Math.random`.
   * @cpu
   */
  readonly random?: () => number;
}

/** Runs machines on the CPU. Methods that select a machine take its index, with a default of 0. */
export interface Running<N extends string, K extends string, E extends string> {
  /** Holds the definition the machines run, from `machines.define`. */
  readonly definition: Definition<N, K, E>;
  /** Reports the number of machines, from the `count` option. */
  readonly count: number;
  /** Returns the state of machine `i`. */
  state(i?: number): State<N, K>;
  /** Returns the seconds machine `i` has spent in its state. */
  since(i?: number): number;
  /** Sends an event to machine `i` for its next step. That step drops the event if unused. */
  readonly send: { readonly [P in E]: (i?: number) => void };
  /**
   * Starts machine `i` in `state` and notifies subscribers. Defaults to the first state. Runs
   * `enter` at the next step. When called from a hook, notifies after the current step and runs
   * `enter` one step later.
   */
  start(i?: number, state?: State<N, K>): void;
  /** Advances every machine by `dt` seconds. */
  step(dt: number): void;
  /**
   * Calls `listener` after steps that change a state and after each `start`. Returns a function
   * that unsubscribes. Use it with `useSyncExternalStore(flow.subscribe, () => flow.state())`.
   */
  subscribe(listener: () => void): () => void;
}

/**
 * Runs a definition on the CPU with every machine in the first state. Runs that state's `enter` at
 * the first step. Throws unless `count` is an integer above 0.
 *
 * @allocates never in a step
 * @param def the definition, from `machines.define`
 * @returns machines that step when you call `step`
 */
export function run<N extends string, K extends string, E extends string>(
  def: Definition<N, K, E>,
  options: RunOptions = {},
): Running<N, K, E> {
  const { count = 1, random = Math.random } = options;
  if (!Number.isInteger(count) || count < 1) {
    throw new RangeError(`machines.run: count must be a whole number, 1 or more, got ${count}.`);
  }
  const states = def['~parts'];
  const current = new Uint32Array(count);
  const age = new Float64Array(count);
  const entering = new Uint8Array(count).fill(ENTERS);
  let inbox = new Uint32Array(count);
  let taking = new Uint32Array(count);
  const listeners = new Set<() => void>();
  const notify = () => {
    for (const listener of listeners) listener();
  };
  let stepping = false;
  let startedInStep = false;
  // Recalculate roll intervals when the step duration changes
  const bounds = states.map((state) => new Float64Array(state.next.length * 2));
  let boundsDt = Number.NaN;

  const at = (i: number) => {
    if (!(Number.isInteger(i) && i >= 0 && i < count)) {
      throw new RangeError(`'${def.name}' has machines 0 to ${count - 1}, not ${i}.`);
    }
    return i;
  };

  const send = Object.fromEntries(
    def.events.map((event, bit) => {
      const mask = 2 ** bit;
      return [
        event,
        (i = 0) => {
          inbox[at(i)] |= mask;
        },
      ];
    }),
  ) as Running<N, K, E>['send'];

  const step = (elapsed: number) => {
    const dt = Number.isFinite(elapsed) && elapsed > 0 ? elapsed : 0;
    // Events sent by hooks must wait until the next step
    const taken = inbox;
    inbox = taking;
    taking = taken;
    inbox.fill(0);
    if (dt !== boundsDt) {
      for (let s = 0; s < states.length; s++) {
        if (states[s].rolls) fillShares(states[s].next, dt, bounds[s]);
      }
      boundsDt = dt;
    }

    let changed = false;
    stepping = true;
    try {
      for (let i = 0; i < count; i++) {
        const from = current[i];
        if (entering[i] === ENTERS_LATER) continue;
        if (entering[i] === ENTERS) {
          entering[i] = 0;
          age[i] = 0;
          states[from].enter?.(i);
          continue;
        }

        const ev = taken[i];
        const seconds = age[i] + dt;
        const state = states[from];
        const shares = bounds[from];
        let roll = -1;
        let to = -1;
        for (let k = 0; k < state.next.length; k++) {
          const edge = state.next[k];
          if ((ev & edge.mask) !== edge.mask) continue;
          const after = typeof edge.after === 'number' ? edge.after : edge.after(i);
          if (seconds + EPSILON < after) continue;
          if (edge.rolled) {
            if (roll < 0) roll = random();
            if (roll < shares[k * 2] || roll >= shares[k * 2 + 1]) continue;
          }
          if (edge.when !== undefined && !edge.when(i)) continue;
          to = edge.to;
          break;
        }

        if (to < 0) {
          age[i] = seconds;
          continue;
        }
        state.exit?.(i);
        // A start from `exit` overrides the pending transition
        if (entering[i] === ENTERS_LATER) continue;
        current[i] = to;
        age[i] = 0;
        changed = true;
        states[to].enter?.(i);
      }
    } finally {
      stepping = false;
    }

    if (startedInStep) {
      startedInStep = false;
      changed = true;
      for (let i = 0; i < count; i++) if (entering[i] === ENTERS_LATER) entering[i] = ENTERS;
    }
    if (changed) notify();
  };

  return {
    definition: def,
    count,
    state: (i = 0) => current[at(i)] as State<N, K>,
    since: (i = 0) => age[at(i)],
    send,
    start(i = 0, state = 0 as State<N, K>) {
      at(i);
      if (!(Number.isInteger(state) && state >= 0 && state < states.length)) {
        throw new RangeError(`'${def.name}' has no state ${state}.`);
      }
      current[i] = state;
      age[i] = 0;
      if (stepping) {
        entering[i] = ENTERS_LATER;
        startedInStep = true;
      } else {
        entering[i] = ENTERS;
        notify();
      }
    },
    step,
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
}

/** Marks code that a step runs, where `roll` has a row's seed. */
const stepping = /* @__PURE__ */ tgpu.slot(false);
const seed = /* @__PURE__ */ tgpu.privateVar(d.u32);
const stream = /* @__PURE__ */ tgpu.privateVar(d.u32);
const refuseRoll = /* @__PURE__ */ tgpu.comptime((): number => {
  throw new Error('Call `machines.roll` only in the guards, hooks and `after` functions of a step.');
});

/**
 * Draws the row's next number in [0, 1), in a guard, a hook or an `after` function that a GPU step
 * runs. A step calls `after` functions every time, so to keep a random duration, draw it in `enter`
 * and store it.
 */
export const roll = (): number => {
  'use gpu';
  if (!stepping.$) return refuseRoll();
  // PCG, one stream per slot, so rows that start from one seed still differ
  const at = seed.$ * d.u32(747796405) + stream.$;
  seed.$ = at;
  const word = ((at >>> ((at >>> 28) + 4)) ^ at) * d.u32(277803737);
  return d.f32(((word >>> 22) ^ word) >>> 8) / 16777216;
};

/**
 * Gives the machine of a row that enters `state` at its next step, which runs the state's `enter`
 * and drops the row's events. Write it where the row is written, on the CPU or from a kernel.
 *
 * @param seeded varies the rolls of rows with the same slot, such as from `Math.random() * 2 ** 32`
 * @returns the row's machine
 */
export const start = (state: number, seeded: number): Row => {
  'use gpu';
  return Row({ state: d.u32(state), age: ENTERING, seed: d.u32(seeded) });
};

/** Builds a function that runs state `current`'s `enter` or `exit` hook, if it has one. */
function hookFn(label: string, states: readonly Compiled[], hook: 'enter' | 'exit') {
  const hooks = states.flatMap((state, index) => {
    const fn = state[hook];
    return fn ? [{ index, fn }] : [];
  });
  return named(label, (i: number, current: number) => {
    'use gpu';
    for (const h of tgpu.unroll(hooks)) {
      if (current === h.index) h.fn(i);
    }
  });
}

/** Builds a function that returns the destination of the first transition that holds, or `NONE`. */
function pickFn(def: AnyDefinition, dt: number) {
  // Unrolls every state's transitions into one function, in the order `run` checks them
  const table = def['~parts']
    .map((state, s) => {
      const shares = new Float64Array(state.next.length * 2);
      fillShares(state.next, dt, shares);
      const edges = state.next.map((edge, k) => ({
        to: edge.to,
        mask: edge.mask,
        wait:
          typeof edge.after === 'number' ? Math.max(0, Math.ceil(edge.after / dt - EPSILON)) : 0,
        after: typeof edge.after === 'number' ? undefined : edge.after,
        rolled: edge.rolled,
        from: shares[k * 2],
        until: shares[k * 2 + 1],
        when: edge.when,
      }));
      return { state: s, rolls: state.rolls, edges };
    })
    .filter((s) => s.edges.length > 0);
  return named(`${def.name}_next`, (i: number, current: number, age: number, events: number) => {
    'use gpu';
    for (const s of tgpu.unroll(table)) {
      if (current === s.state) {
        const drawn = s.rolls ? roll() : 0;
        for (const e of tgpu.unroll(s.edges)) {
          // Tests of an edge's own fields resolve in JS, keeping always-true conditions out of WGSL
          if (e.mask === 0 || (events & e.mask) !== 0) {
            if (
              e.after === undefined
                ? e.wait === 0 || age >= e.wait
                : d.f32(age) * dt >= e.after(i)
            ) {
              if (!e.rolled || (drawn >= e.from && drawn < e.until)) {
                if (e.when === undefined || e.when(i)) return d.u32(e.to);
              }
            }
          }
        }
        return d.u32(NONE);
      }
    }
    return d.u32(NONE);
  });
}

type Step<E extends string> = [E] extends [never]
  ? (i: number, row: d.InferGPU<typeof Row>) => d.InferGPU<typeof Row>
  : (i: number, row: d.InferGPU<typeof Row>, events: number) => d.InferGPU<typeof Row>;

/**
 * Builds the shader function that steps row `i`: it takes the row's machine, with the bits of the
 * events it received when the definition has any, runs the hooks of the transition it makes and
 * returns the machine to store. Guards and hooks read `i`'s other fields themselves. A guard that
 * reads another row's state reads it from before or after that row's step.
 *
 * @param def the definition, from `machines.define`
 * @param dt the length of a step in seconds, such as a fixed-step clock's `sim.step`. Transitions
 * compile it into their waits and rate shares
 * @returns a `'use gpu'` function to call once per row and step
 */
export function step<N extends string, K extends string, E extends string>(
  def: Members<N, K, E>,
  dt: number,
): Step<E> {
  if (!(dt > 0 && Number.isFinite(dt))) {
    throw new RangeError(`machines.step: dt must be a positive number of seconds, got ${dt}.`);
  }
  const { name, '~parts': states } = def;
  const pick = pickFn(def, dt);
  const enter = hookFn(`${name}_enter`, states, 'enter');
  const exit = hookFn(`${name}_exit`, states, 'exit');
  const stepped = tgpu
    .fn((i: number, row: d.InferGPU<typeof Row>, events: number) => {
      'use gpu';
      seed.$ = row.seed;
      stream.$ = d.u32(i) * 2 + 1;
      if (row.age === ENTERING) {
        enter(i, row.state);
        return Row({ state: row.state, age: 0, seed: seed.$ });
      }
      const age = row.age + 1;
      const to = pick(i, row.state, age, d.u32(events));
      if (to === NONE) return Row({ state: row.state, age, seed: seed.$ });
      exit(i, row.state);
      enter(i, to);
      return Row({ state: to, age: 0, seed: seed.$ });
    })
    .with(stepping, true)
    .$name(`${name}_step`);
  if (def.events.length > 0) return stepped as unknown as Step<E>;
  const quiet = (i: number, row: d.InferGPU<typeof Row>) => {
    'use gpu';
    return stepped(i, row, 0);
  };
  return quiet as Step<E>;
}
