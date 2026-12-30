// What becomes of each piece: hauled out wet, pegged, taken hold of, unpegged and blown away

import { d } from 'typegpu';
import type { Cloth, PegState } from './cloth.ts';
import type { Layout } from './layout.ts';
import { PIECE, PIECES } from './pieces.ts';
import { createRopes } from './ropes.ts';
import type { Pattern } from './tailor.ts';

/** Seconds washing takes to dry. */
const DRYING = 13;
/** Seconds a piece flies before it is out of sight. */
const FLIGHT = 2.8;
/** Seconds a call rings for, and the pause between its two pulses. */
const RING = { long: 0.9, from: 0.36, to: 0.52 };
/** Metres beyond the wall where washing waits, behind the window. */
const INDOORS = 1.15;
/** Metres a second the pulley hauls at. */
const HAUL = 3.1;
const FAR = -500;
/** How far the cloth's edge stands above its line, in metres. */
const ABOVE = 0.03;

/** What the cat weighs on its line, against a square metre of dry cotton. */
const CAT = 1.3;

export type State = 'away' | 'hung' | 'loose';
/** Where the wind takes a piece: over the roofs, or into the camera. */
export type Way = 'roofs' | 'lens';

export interface Garment {
  state: State;
  rope: number;
  x: number;
  speed: number;
  goal: number;
  /** Whether it swings out past pieces that already hang on its line. */
  passes: boolean;
  /** The calls missed, on a jersey. */
  calls: number;
  /** 1 as it comes out of the wash, 0 dry. */
  wet: number;
  /** Seconds in its state. */
  since: number;
  fresh: boolean;
  /** Seconds it still rings for, shaking on its pegs. */
  ringing: number;
  /** Pegs still to pop, first one first, and the seconds until it does. */
  popping: number[];
  wait: number;
  /** Seconds between two pegs. */
  apart: number;
  way: Way;
  side: number;
  readonly first: number;
}

/** A peg that popped off, tumbling down into the street. */
export interface Loose {
  readonly at: d.v3f;
  readonly speed: d.v3f;
  turn: number;
  left: number;
}

export interface Events {
  /** A peg popped at `x`, from -1 to 1 across the street. */
  readonly pop: (x: number) => void;
  /** A piece came to rest on its line. */
  readonly land: (x: number, wet: number) => void;
  /** A jersey rings: another call missed. */
  readonly buzz: (x: number) => void;
}

const whole = (g: Garment) => g.state === 'hung' && g.popping.length === 0;

const setState = (g: Garment, state: State) => {
  g.state = state;
  g.since = 0;
};

/** How a flying piece lies: facing the street, rolling as it goes. */
const lieOf = (g: Garment, i: number) => {
  const t = g.since;
  const lens = g.way === 'lens';
  const tumble = g.side * (0.15 + t * 0.2) + Math.sin(i * 2.4) * 0.25;
  // Never so far over that its message stops reading
  const roll = lens ? 0.3 + t * 0.12 : Math.min(Math.max(tumble, -0.5), 0.5);
  const turn = lens ? -0.2 : Math.sin(t * 2.2 + i) * 0.45;
  const tilt = lens ? -0.35 : -0.25 + Math.sin(t * 1.7 + i * 2) * 0.3;
  const [cr, sr] = [Math.cos(roll), Math.sin(roll)];
  return {
    right: d.vec3f(cr * Math.cos(turn), sr, -cr * Math.sin(turn)),
    up: d.vec3f(-sr, cr * Math.cos(tilt), Math.sin(tilt)),
  };
};

/** How a pegged piece lies in a gust: its hem lifted towards the street, never over its line. */
const liftOf = (blowing: number, i: number, t: number) => {
  const lift = 0.3 + blowing * 0.55 + Math.sin(t * 7 + i * 2) * 0.12 * blowing;
  return { right: d.vec3f(1, 0, 0), up: d.vec3f(0, Math.cos(lift), -Math.sin(lift)) };
};

export function createWashing(options: {
  cloth: Cloth;
  pattern: Pattern;
  layout: Layout;
  events: Events;
}) {
  const { cloth, pattern, layout, events } = options;
  let arranged = layout;
  let ropes = createRopes(layout.ropes);
  const pegs: PegState[] = [];
  const garments = PIECES.map((piece, i): Garment => {
    const first = pegs.length;
    for (const _ of piece.pegs) pegs.push({ position: d.vec3f(0, FAR, 0), holds: 0 });
    return {
      state: 'away',
      rope: layout.places[i]![0],
      x: 0,
      speed: 0,
      goal: 0,
      passes: false,
      calls: 14,
      wet: 0,
      since: 0,
      fresh: true,
      ringing: 0,
      popping: [],
      wait: 0,
      apart: 0,
      way: 'roofs',
      side: 1,
      first,
    };
  });
  const loose: Loose[] = [];
  let laid = true;
  let blown = 0;

  const holding = (g: Garment, i: number) => pegs[g.first + i]!.holds > 0;

  const hang = (i: number, x: number, wet: number) => {
    const g = garments[i]!;
    const [rope, goal] = arranged.places[i]!;
    Object.assign(g, {
      state: 'hung',
      rope,
      x,
      goal,
      wet,
      speed: 0,
      since: 0,
      passes: false,
      fresh: true,
      ringing: 0,
    });
    g.popping = [];
    for (const k of PIECES[i]!.pegs.keys()) pegs[g.first + k]!.holds = 1;
  };

  const pop = (g: Garment, k: number) => {
    const peg = pegs[g.first + k]!;
    if (peg.holds === 0) return;
    peg.holds = 0;
    ropes.knock(g.rope, peg.position.x, -0.5, 0.2);
    const first = g.popping.length === PIECES[garments.indexOf(g)]!.pegs.length - 1;
    events.pop(peg.position.x / arranged.walls);
    loose.push({
      at: d.vec3f(peg.position),
      speed: d.vec3f(
        g.side * 0.8 + Math.sin(k * 3 + g.first) * 0.9,
        2.6 + (k % 2),
        first ? 3.1 : 1.3,
      ),
      turn: 0,
      left: 1.6,
    });
  };

  /** Keeps the pegs on their lines. */
  const follow = () => {
    for (const [i, g] of garments.entries()) {
      if (g.state !== 'hung') continue;
      const { slack } = PIECES[i]!;
      const rung = RING.long - g.ringing;
      const rings = g.ringing > 0 && (rung < RING.from || rung > RING.to);
      const shake = rings ? Math.sin(rung * 150) * 0.016 : 0;
      const out = g.passes ? Math.min(Math.abs(g.goal - g.x) * 0.5, 0.34) : 0;
      for (const [k, [u, v]] of PIECES[i]!.pegs.entries()) {
        const peg = pegs[g.first + k]!;
        ropes.at(g.rope, g.x + u * slack + shake, peg.position);
        peg.position.y += v + ABOVE;
        peg.position.z += out;
      }
    }
  };

  const washing = {
    garments,
    pegs,
    loose,
    get ropes() {
      return ropes;
    },
    get layout() {
      return arranged;
    },

    /** Moves everything to the lines of another layout, with what the last had no room for if `out`. */
    arrange(next: Layout, out: boolean) {
      const waiting = out ? arranged.idle.filter((i) => !next.idle.includes(i)) : [];
      arranged = next;
      ropes = createRopes(next.ropes);
      for (const [i, g] of garments.entries()) {
        const [rope, x] = next.places[i]!;
        if (next.idle.includes(i)) washing.vanish(i);
        if (g.state === 'hung') Object.assign(g, { rope, x, goal: x, speed: 0, fresh: true });
        g.rope = rope;
      }
      for (const i of waiting) washing.place(i);
    },
    /** Hangs a piece where it belongs at once, dry. */
    place(i: number) {
      if (!arranged.idle.includes(i)) hang(i, arranged.places[i]![1], 0);
    },
    /** Hauls pieces out of their windows, spaced as they will hang so none runs into the next. */
    haul(pieces: readonly number[], wetOf: (i: number) => number) {
      for (const i of pieces) {
        // On its way in: back out again
        const g = garments[i]!;
        if (g.state === 'hung') g.goal = arranged.places[i]![1];
      }
      const out = pieces.filter((i) => garments[i]!.state !== 'hung' && !arranged.idle.includes(i));
      const first = arranged.ropes.map((_, rope) =>
        Math.max(...out.map((i) => arranged.places[i]!).map(([on, x]) => (on === rope ? x : -9))),
      );
      for (const i of out) {
        const [rope, x] = arranged.places[i]!;
        hang(i, -arranged.walls - INDOORS - (first[rope]! - x), wetOf(i));
        const g = garments[i]!;
        g.passes = garments.some(
          (o, k) => !out.includes(k) && o.state === 'hung' && o.rope === rope && o.x < x,
        );
      }
    },
    /** Hauls everything back in. */
    takeIn() {
      for (const [rope] of arranged.ropes.entries()) {
        const on = garments.filter((g) => g.state === 'hung' && g.rope === rope);
        const far = Math.max(...on.map((g) => g.x)) + arranged.walls + INDOORS + 1.2;
        for (const g of on) g.goal = g.x - far;
      }
    },
    /** Pops the pegs of a piece one after the other, from the side the pull or the wind comes. */
    unpeg(i: number, side: number, way: Way = 'roofs', wait = 0, apart = 0.17) {
      const g = garments[i]!;
      if (g.state !== 'hung' || g.popping.length > 0) return;
      const order = [...PIECES[i]!.pegs.keys()].filter((k) => holding(g, k));
      if (side < 0) order.reverse();
      Object.assign(g, { popping: order, wait, way, side, apart });
    },

    /** Advances everything while it blows from 0 to 1. */
    step(dt: number, blowing: number, held: number) {
      blown = blowing;
      for (const [i, g] of garments.entries()) {
        const piece = PIECES[i]!;
        g.since += dt;
        if (g.state === 'away') continue;
        if (g.state === 'hung') {
          const left = g.goal - g.x;
          // The pulley comes round in tugs
          const tug = 0.62 + 0.38 * Math.sin(g.since * 9);
          const most = Math.min(Math.abs(left) * 3.4, HAUL * tug);
          g.speed += (Math.sign(left) * most - g.speed) * Math.min(dt * 11, 1);
          const moving = Math.abs(left) > 0.03;
          g.x += g.speed * dt;
          if (moving && Math.abs(g.goal - g.x) <= 0.03) {
            events.land(g.x / arranged.walls, g.wet);
            ropes.knock(g.rope, g.x, 0.5 + g.wet, 0);
            if (i <= PIECE.nextJersey) {
              g.ringing = RING.long;
              events.buzz(g.x / arranged.walls);
            }
          }
          g.wet = Math.max(g.wet - dt / DRYING, 0);
          g.ringing = Math.max(g.ringing - dt, 0);
          if (g.x < -arranged.walls - INDOORS - 0.9 && g.goal < g.x + 0.1) washing.vanish(i);
        }
        const weight = piece.weight * piece.width * piece.height * piece.layers * (0.24 + g.wet);
        for (const [k, [u]] of piece.pegs.entries()) {
          const peg = pegs[g.first + k]!;
          if (peg.holds === 0) continue;
          ropes.hang(g.rope, g.x + u * piece.slack, weight / piece.pegs.length);
        }
        if (g.popping.length > 0) {
          g.wait -= dt;
          if (g.wait <= 0) {
            pop(g, g.popping.shift()!);
            // The last peg fights the longest
            g.wait = g.apart * (g.popping.length === 1 ? 2.6 : 1);
            if (g.popping.length === 0) setState(g, 'loose');
          }
        }
        if (held === i && g.state === 'loose') g.since = 0;
        if (g.state === 'loose') g.wet = Math.max(g.wet - dt * 0.6, 0);
        if (g.state === 'loose' && g.since > FLIGHT && held !== i) washing.vanish(i);
      }
      ropes.hang(arranged.cat.rope, arranged.cat.x, CAT);
      ropes.step(dt, blowing * 3 + 0.4);
      follow();
      for (let i = loose.length - 1; i >= 0; i--) {
        const peg = loose[i]!;
        peg.speed.y -= 9.8 * dt;
        for (const axis of ['x', 'y', 'z'] as const) peg.at[axis] += peg.speed[axis] * dt;
        peg.turn += dt * 11;
        peg.left -= dt;
        if (peg.left < 0) loose.splice(i, 1);
      }
    },

    vanish(i: number) {
      const g = garments[i]!;
      setState(g, 'away');
      g.fresh = true;
      for (const k of PIECES[i]!.pegs.keys()) {
        const peg = pegs[g.first + k]!;
        peg.holds = 0;
        peg.position.y = FAR;
      }
    },

    /** Uploads how every piece moves, and returns whether one is to be laid out. */
    write(eye: d.v3f, held: number) {
      laid = false;
      follow();
      cloth.motions.write(
        garments.map((g, i) => {
          const piece = PIECES[i]!;
          const fresh = g.fresh ? 1 : 0;
          laid ||= g.fresh;
          g.fresh = false;
          const top = ropes.at(g.rope, g.x);
          const origin =
            g.state === 'away' ? d.vec3f(i * 3, FAR, 0) : d.vec3f(top.x, top.y + ABOVE, top.z);
          const flying = g.state === 'loose' && held !== i;
          const heft = piece.weight * (1 + g.wet * 3.2);
          return {
            origin,
            fresh,
            gravity: g.state === 'away' ? 0 : flying ? 0.25 : 1,
            carry: flying
              ? carryOf(g, i, eye)
              : d.vec4f(0, 0, 0, held === i ? 0 : Math.sqrt(blown) * 6),
            ...(flying ? lieOf(g, i) : liftOf(blown, i, g.since)),
            slack: piece.slack,
            sail: g.state === 'away' ? 0 : (piece.layers === 2 ? (flying ? 0.5 : 1.1) : 1.7) / heft,
            drag: g.state === 'away' ? 20 : 0.35 / heft + 0.12,
            puff:
              piece.layers === 2 && g.state !== 'away'
                ? (flying ? 1.1 : 2.6) / (piece.weight * (1 + g.wet * 0.5))
                : 0,
            shape: piece.layers === 2 && whole(g) && held !== i ? 34 + g.wet * 60 : 0,
            middle: pattern.middles[i]!,
            indoors: g.state === 'hung' && g.x < piece.width - arranged.walls ? 1 : 0,
            firstPeg: g.first,
            pegs: piece.pegs.length,
          };
        }),
      );
      cloth.writePegs(pegs);
      return laid;
    },
  };

  const carryOf = (g: Garment, i: number, eye: d.v3f) => {
    const t = g.since;
    const from = arranged.places[i]![1];
    if (g.way === 'lens') {
      // Past the camera's shoulder, close enough to feel, leaving the street in sight
      const rise = arranged.passing.rise + Math.max(t - 0.6, 0) * 8;
      return d.vec4f((eye.x - arranged.passing.left - from) * 1.5, rise, 2.6 + t * 9, 6);
    }
    const spin = Math.sin(t * 5 + i * 2);
    // Out past its neighbours, up between the houses, then away over the roofs
    return d.vec4f(
      g.side * arranged.walls * 0.22 - from * 0.45 + spin * 0.9,
      1.9 + t * 1.5 + Math.cos(t * 4 + i) * 0.5,
      2.2 - t * 4.6,
      3,
    );
  };

  return washing;
}

export type Washing = ReturnType<typeof createWashing>;
