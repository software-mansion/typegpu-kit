// Runs the show: prints a ticket, wakes its picture, and tears it off by hand or by itself

import { clock } from '@typegpu/kit';
import { PARKED } from './printer.ts';
import { TASKS } from './pictures.ts';
import { smooth } from './room.ts';
import { BAND, createSheet, LENGTH, type Sheet, type Vec3 } from './sheet.ts';

const STEP = 1 / 120;
/** Seconds the head takes for a pass. */
const PASS = 0.082;
/** Passes the show opens with, before the first print is done. */
const OPENING = 5;
/** Units of paper between the slot and the line below the head's. */
const LEAD = 0.02;
/** Seconds a finished print lies flat, and until its tear when nobody touches it. */
const FLAT = 0.5;
/** Seconds after its room until a picture comes out of the paper. */
const BEAT = 0.2;
/** Seconds after the last touch until the printer carries on by itself. */
const PATIENCE = 4;
/** How far a hand must pull past the paper's reach to tear it. */
const TEAR = 0.11;
/** Seconds the tear takes to run from one edge to the other. */
const RIP = 0.22;
/** Seconds after a tear until the next ticket prints, once this one is clear of the blade. */
const NEXT = 0.6;
/** Seconds after a tear until the pen ticks the task off. */
export const TICK = 0.08;
/** Feed under which a ticket is too short to tear. */
const SHORT = 0.3;

const { sin, cos, min, max, abs, floor } = Math;

/** What the show does that can be heard. */
export type Cue = 'pass' | 'open' | 'rip' | 'grab' | 'ding' | 'tick' | 'button';

export interface Ticket {
  readonly sheet: Sheet;
  task: number;
  /** Seconds since it began to print, since its print finished and since it was torn. */
  age: number;
  finished: number;
  torn: number;
  /** Its age when it was torn, past which nothing more is printed. */
  burnt: number;
  /** The edge that tears first. */
  edge: 0 | 1;
  /** Whether its picture has woken, and how deep it is, on a spring. */
  open: boolean;
  readonly depth: clock.Spring;
  /** How far it reaches out of the paper, a beat later. */
  readonly reach: clock.Spring;
  /** How hard it is pulled, from 0 to 1 as it tears. */
  pull: number;
  /** Seconds the printer has tugged at it by itself. */
  tug: number;
  /** How loose things in it trail behind the paper's moves, and where the paper was. */
  readonly sway: clock.Spring;
  x: number;
  /** Where it flies when nobody holds it. */
  side: number;
  alive: boolean;
}

export type Director = ReturnType<typeof createDirector>;

export interface DirectorOptions {
  /** Tickets there can be at once. */
  readonly slots: number;
  /** The task it starts with, already printed. */
  readonly first: number;
  /** Hears each cue, and which way the head runs. */
  readonly cue: (cue: Cue, way?: number) => void;
}

export function createDirector({ slots, first: opening, cue }: DirectorOptions) {
  const sim = clock.fixedStep({ step: STEP, maxSteps: 8 });
  const tickets = Array.from({ length: slots }, (): Ticket => ({
    sheet: createSheet(),
    task: 0,
    age: 0,
    finished: 0,
    torn: 0,
    burnt: Infinity,
    edge: 0,
    open: false,
    depth: clock.spring({ stiffness: 150, damping: 13 }),
    reach: clock.spring({ stiffness: 190, damping: 12 }),
    pull: 0,
    tug: 0,
    sway: clock.spring({ stiffness: 90, damping: 7 }),
    x: 0,
    side: 1,
    alive: false,
  }));

  const state = {
    /** Seconds of the show. */
    time: 0,
    /** Seconds a finished ticket stays before the printer tears it off itself. */
    stay: 3.5,
    /** Seconds since the last touch. */
    idle: 1e3,
    current: tickets[0]!,
    /** The ticket a hand holds. */
    held: undefined as Ticket | undefined,
    head: PARKED,
    pressed: 0,
    /** The jolt a tear gives the head, fading. */
    jolt: 0,
    /** Air the pointer stirs, fading. */
    gust: [0, 0, 0] as [number, number, number],
    next: 0,
  };
  let passes = -1;
  let flights = 0;

  const passesIn = Math.ceil((LENGTH - LEAD) / BAND - 1e-6);
  const printing = passesIn * PASS;

  const load = (task: number) => {
    const ticket = tickets.find((each) => !each.alive);
    if (!ticket) return;
    ticket.sheet.reset();
    ticket.task = task;
    ticket.age = 0;
    ticket.finished = 0;
    ticket.torn = 0;
    ticket.burnt = Infinity;
    ticket.open = false;
    ticket.pull = 0;
    ticket.x = 0;
    for (const spring of [ticket.depth, ticket.reach, ticket.sway]) {
      spring.value = 0;
      spring.velocity = 0;
    }
    ticket.alive = true;
    state.current = ticket;
    passes = -1;
  };

  /** Units of paper out of the slot `age` seconds into a print: a jerk for each pass. */
  const feedAt = (age: number) => {
    const at = age / PASS;
    const pass = min(floor(at), passesIn);
    const through = pass < passesIn ? smooth((at - pass) / 0.4) : 0;
    const rest = smooth((age - printing) / 0.16);
    return min((pass + through) * BAND + LEAD, LENGTH - 0.02) + rest * 0.02;
  };

  /** Tears a ticket off from one edge on. A task that never finished printing prints again, unless `skipped`. */
  const tear = (ticket: Ticket, edge: 0 | 1, skipped = false) => {
    if (ticket.torn > 0 || ticket.sheet.state.feed < SHORT) return;
    ticket.sheet.cut();
    ticket.edge = edge;
    ticket.torn = 1e-4;
    ticket.burnt = ticket.age;
    state.jolt = 1;
    ticket.side = edge === 0 ? 1 : -1;
    flights++;
    const done = skipped || ticket.finished > 0;
    state.next = done ? (ticket.task + 1) % TASKS.length : ticket.task;
    cue('rip');
  };

  /** Takes a ticket by a top corner, each flight by the other one, for a hand nobody sees. */
  const pinch = (sheet: Sheet) => {
    const side = flights % 2 ? -1 : 1;
    const grab = (sheet.state.grab ??= {
      s: 0.2,
      x: side * 0.38,
      target: sheet.at(0.2, side * 0.38),
      grip: 0.3,
    });
    return { side, grab };
  };

  /** Pulls a finished ticket off along a path of its own. */
  const tearItself = (ticket: Ticket) => {
    const { sheet } = ticket;
    ticket.tug = sheet.state.grab ? ticket.tug + STEP : 0;
    const { side, grab } = pinch(sheet);
    const tug = smooth(ticket.tug / 0.42);
    const from = sheet.at(0.2, side * 0.38);
    grab.target = [from[0] + side * 0.05 * tug, from[1] + 0.05 * tug, from[2] + 0.055 * tug];
    if (ticket.tug > 0.42) tear(ticket, side > 0 ? 1 : 0);
  };

  /** Where the hand nobody sees carries a torn ticket: up, out toward the eye and past it. */
  const carry = (ticket: Ticket) => {
    const { grab } = ticket.sheet.state;
    if (!grab || ticket === state.held) return;
    const t = ticket.torn;
    if (t > 2.3) {
      ticket.sheet.state.grab = undefined;
      return;
    }
    // Held up for a moment while the pen strikes it out, then away
    const go = max(t - 1.6, 0) * 2;
    const side = Math.sign(grab.x) || 1;
    grab.target = [
      grab.target[0] + side * (0.12 + go * go * 9) * STEP,
      grab.target[1] + (0.16 + go * 1.1) * STEP,
      grab.target[2] + (0.4 + go * 2.8) * STEP,
    ];
  };

  const step = () => {
    const { time } = state;
    for (const ticket of tickets) {
      if (!ticket.alive) continue;
      const { sheet } = ticket;
      ticket.age += STEP;
      if (ticket.torn === 0) {
        sheet.state.feed = min(feedAt(ticket.age), LENGTH);
        if (ticket.finished > 0 || ticket.age > printing + 0.16) {
          if (ticket.finished === 0) cue('ding');
          ticket.finished += STEP;
        }
        const pull = sheet.state.grab;
        if (pull && ticket === state.held && sheet.strain() > TEAR) {
          tear(ticket, pull.x < 0 ? 0 : 1);
        }
        const wait = ticket.finished - FLAT - state.stay;
        if (wait > 0 && state.idle > PATIENCE && !state.held) tearItself(ticket);
        else if (pull && ticket !== state.held) sheet.state.grab = undefined;
      } else {
        const before = ticket.torn;
        ticket.torn += STEP;
        sheet.release(ticket.edge);
        if (ticket.torn > RIP) sheet.release(ticket.edge === 0 ? 1 : 0);
        carry(ticket);
        if (
          before < TICK &&
          ticket.torn >= TICK &&
          ticket.finished > 0 &&
          !TASKS[ticket.task]!.finale
        ) {
          cue('tick');
        }
        // The next ticket starts once this one is clear of the blade
        if (before < NEXT && ticket.torn >= NEXT && ticket === state.current) load(state.next);
      }
      const { grab } = sheet.state;
      const free = ticket.torn > 0 && !grab;
      // A ticket let go is a flat print again
      const open = ticket.finished > FLAT && !free;
      if (open && !ticket.open) cue('open');
      ticket.open = open;
      ticket.depth.step(open ? 1 : 0, STEP);
      ticket.reach.step(open && ticket.finished > FLAT + BEAT ? 1 : 0, STEP);
      const pulled = grab && ticket.torn === 0 ? max(1 + (sheet.strain() - TEAR) / 0.34, 0) : 0;
      ticket.pull += (min(pulled, 1) - ticket.pull) * clock.ease(STEP, 12);

      const breeze = 0.05;
      const wind: Vec3 = [
        state.gust[0] + sin(time * 0.7 + ticket.side) * breeze + (free ? ticket.side * 2.6 : 0),
        state.gust[1] + (free ? sin(time * 3.1) * 0.8 : 0),
        state.gust[2] + sin(time * 1.13) * breeze * 1.6 + (free ? cos(time * 2.3) * 1.2 + 1.2 : 0),
      ];
      sheet.step(STEP, wind, free ? 2.2 : 1.5);

      const [x, y, z] = sheet.middle();
      ticket.sway.step(min(max((ticket.x - x) / STEP, -1), 1), STEP);
      ticket.x = x;
      if (ticket.torn > 1 && (abs(x) > 2.4 || y < -1.6 || y > 3 || z > 3.4 || z < -2.2)) {
        if (ticket !== state.held) ticket.alive = false;
      }
      if (ticket.torn > 7 && ticket !== state.held) ticket.alive = false;
    }
    if (!state.current.alive || state.current.torn > NEXT + 0.1) load(state.next);
    for (let k = 0; k < 3; k++) state.gust[k]! *= 0.965;
  };

  /** Sets off with a ticket nearly printed. */
  const begin = () => {
    load((((floor(opening) || 0) % TASKS.length) + TASKS.length) % TASKS.length);
    const ticket = state.current;
    ticket.age = printing - OPENING * PASS;
    ticket.sheet.state.feed = feedAt(ticket.age);
    for (let k = 0; k < 240; k++) ticket.sheet.step(STEP, [0, 0, 0]);
  };
  begin();

  return {
    state,
    tickets,

    update(dt: number) {
      // A hand that holds still is still there
      state.idle = state.held ? 0 : state.idle + dt;
      state.time += dt;
      for (let steps = sim.update(dt); steps > 0; steps--) step();
      const ticket = state.current;
      const { age, torn } = ticket;
      const busy = torn === 0 && age < printing;
      if (busy) {
        const at = age / PASS;
        const pass = floor(at);
        const run = smooth((at - pass - 0.12) / 0.88);
        const way = pass % 2 ? 1 : -1;
        state.head = -way * PARKED + way * 2 * PARKED * run;
        if (pass !== passes) {
          passes = pass;
          cue('pass', way);
        }
      } else {
        const home = Math.sign(state.head) * PARKED;
        state.head += (home - state.head) * clock.ease(dt, 20);
      }
      state.pressed += (0 - state.pressed) * clock.ease(dt, 9);
      state.jolt += (0 - state.jolt) * clock.ease(dt, 7);
    },

    /** Whether the head is at work. */
    printing: () => state.current.torn === 0 && state.current.age < printing,

    /** Units of a ticket that are printed whole, and which way the head runs. */
    print(ticket: Ticket) {
      const age = min(ticket.age, ticket.burnt);
      if (age >= printing) return { printed: 9, way: 1 };
      const pass = floor(age / PASS);
      return { printed: pass * BAND, way: pass % 2 ? 1 : -1 };
    },

    /** Tears off whatever is there and prints the next task. */
    skip() {
      state.pressed = 1;
      cue('button');
      const ticket = state.current;
      if (ticket.torn > 0) return;
      if (ticket.sheet.state.feed < SHORT) return;
      const { side } = pinch(ticket.sheet);
      tear(ticket, side > 0 ? 1 : 0, true);
    },
  };
}
