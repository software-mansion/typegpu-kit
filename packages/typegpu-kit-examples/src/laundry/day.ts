// The course of a washing day: what happens by itself, what a hand does, and what the wind does

import { cameras } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Sound } from './audio.ts';
import type { Shot } from './layout.ts';
import { NOTIFICATIONS, PIECE, PIECES } from './pieces.ts';
import type { Washing, Way } from './washing.ts';
import type { Wind } from './wind.ts';

/** Seconds of the day that plays by itself, and when each part of it begins. */
const DAY = 16.4;
const AT = { swipe: 1.7, next: 2.4, gust: 5.6 };
/**
 * Seconds after a gust begins: the camera goes to the sock left behind, its pairing fails and wakes
 * the cat, it tries again, Mamma calls back before anyone, and the rest is hauled out after her.
 */
const CLEARED = { look: 2.2, stall: 2.9, start: 4, call: 5.5, haul: 7.4 };
/** Seconds without a touch before the day goes on by itself. */
const REST = 6;
/** Seconds a gust takes to build, to blow and to die down. */
const GUST = { build: 0.6, blow: 1.15, fade: 0.8 };
/** Seconds the pigeon flies before it turns back. */
const FLOWN = 4.2;
/** A pull this far, in metres, or this fast, in metres a second, takes a piece off its pegs. */
const TUG = { far: 0.6, fast: 5 };
/** The height of a line above the cloth's own edge, where a hand still finds the piece. */
const NEARBY = 0.08;
/** How far in front of its line a hand holds a piece, in metres. */
const BEFORE = 0.2;

export interface Values {
  wind: number;
  quiet: boolean;
}

export function createDay(options: { washing: Washing; wind: Wind; sound: Sound; values: Values }) {
  const { washing, wind, sound, values } = options;
  const { garments } = washing;
  let calls = 15;
  let jersey: number = PIECE.jersey;
  let clock = 0;
  let untouched = REST + 1;
  let gusting = -1;
  let cleared = -1;
  let passed = 0;
  let spinner = 0;
  let awake = 0;
  let glance = 0;
  let bird = { away: 0, facing: 1, x: 0, y: 0, z: 0 };
  let returning = 0;
  let quiet = false;
  /** How wet what is owed comes out, or -1 when nothing waits for a piece still in the air. */
  let owed = -1;
  let held = -1;
  /** Whether a hand strokes the air. */
  let stirring = false;
  const from = d.vec3f();
  const spot = d.vec3f();
  const hand = d.vec3f();
  const last = d.vec3f();
  const pull = d.vec3f();
  const puffed = d.vec3f();
  const ray: cameras.CpuRay<number[]> = { origin: [0, 0, 0], direction: [0, 0, -1] };

  const isOut = (i: number) => garments[i]!.state === 'hung';
  const spare = () => (jersey === PIECE.jersey ? PIECE.nextJersey : PIECE.jersey);

  /** Puts the next call from Mamma, one more than the last, on the jersey that is not out. */
  const count = () => {
    jersey = spare();
    garments[jersey]!.calls = calls;
    calls = calls < 99 ? calls + 1 : 14;
  };
  const ring = () => {
    if (garments[spare()]!.state === 'hung') return;
    count();
    washing.haul([jersey], () => 1);
  };

  const gust = () => {
    if (gusting >= 0 || cleared >= 0 || quiet) return;
    gusting = 0;
    cleared = 0;
    const { walls } = washing.layout;
    for (const [i, g] of garments.entries()) {
      if (g.state !== 'hung' || i === PIECE.sock || i === held) continue;
      const across = (g.x + walls) / (walls * 2);
      const final = i === PIECE.sheet;
      const way: Way = final ? 'lens' : 'roofs';
      washing.unpeg(i, 1, way, final ? 1.2 : 0.45 + across * 0.8, final ? 0.02 : 0.09);
    }
    startle();
  };

  const stalled = () => cleared > CLEARED.stall && cleared < CLEARED.start;

  const startle = () => {
    if (bird.away === 0) bird.away = 0.001;
  };

  const haulAll = (wet: number) => {
    owed = garments.some((g) => g.state === 'loose') ? wet : -1;
    const free = garments[spare()]!.state === 'away';
    if (garments[jersey]!.state !== 'hung' && free) count();
    const out = [...PIECES.keys()].filter((i) => i > PIECE.nextJersey || i === jersey);
    washing.haul(out, (i) => (i === jersey ? 1 : i < NOTIFICATIONS ? wet : 0.1));
  };

  const reach = (z: number, out: d.v3f) => {
    const [ox, oy, oz] = ray.origin as [number, number, number];
    const [dx, dy, dz] = ray.direction as [number, number, number];
    const t = (z - oz) / dz;
    out.x = ox + dx * t;
    out.y = oy + dy * t;
    out.z = z;
    return out;
  };

  /** The piece under the ray, nearest first. */
  const pick = () => {
    let found = -1;
    let nearest = -Infinity;
    for (const [i, g] of garments.entries()) {
      if (g.state !== 'hung' || g.popping.length > 0) continue;
      const line = washing.ropes.at(g.rope, g.x);
      if (line.z <= nearest) continue;
      const at = reach(line.z, spot);
      const piece = PIECES[i]!;
      const within =
        Math.abs(at.x - g.x) < piece.width / 2 + 0.05 &&
        at.y < line.y + NEARBY &&
        at.y > line.y - piece.height - 0.1;
      if (!within) continue;
      found = i;
      nearest = line.z;
    }
    return found;
  };

  /** What a swipe does, when the wind plays it: a tug at one shoulder, then peg by peg. */
  const flick = () => {
    const { rope, x } = garments[jersey]!;
    const line = washing.ropes.at(rope, x);
    wind.state.puffAt = d.vec3f(x - 0.3, line.y - 0.4, line.z);
    puffed.x = 11;
    puffed.y = 5;
    puffed.z = 7;
    washing.unpeg(jersey, 1, 'roofs', 0.12, 0.26);
  };

  const go = (dt: number) => {
    untouched = held >= 0 || stirring ? 0 : untouched + dt;
    const before = clock;
    if (values.quiet !== quiet) {
      quiet = values.quiet;
      cleared = -1;
      owed = -1;
      if (quiet) washing.takeIn();
      else haulAll(0);
    }
    if (cleared >= 0) {
      const then = cleared;
      cleared += dt;
      if (then < CLEARED.stall && cleared >= CLEARED.stall) {
        const { rope, x } = garments[PIECE.sock]!;
        washing.ropes.knock(rope, x, 1.6, 0.8);
        glance = 1.5;
      }
      if (then < CLEARED.call && cleared >= CLEARED.call) ring();
      if (cleared > CLEARED.haul) {
        cleared = -1;
        haulAll(0.55);
      }
    } else if (owed >= 0) haulAll(owed);
    if (untouched > REST && !quiet) {
      const past = (at: number) => before < at && clock >= at;
      clock += dt;
      if (past(AT.swipe) && isOut(jersey)) flick();
      if (past(AT.next)) ring();
      if (past(AT.gust)) gust();
      if (clock > DAY) clock = 0;
    } else if (!quiet && cleared < 0) {
      // While someone plays, what they swiped away comes back after a while
      clock = DAY - 5;
      returning = garments.some(
        (g, i) => i > PIECE.nextJersey && g.state === 'away' && !washing.layout.idle.includes(i),
      )
        ? returning + dt
        : 0;
      if (garments[jersey]!.state !== 'hung' && garments[spare()]!.state === 'away') ring();
      if (returning > 3.2 && gusting < 0) {
        haulAll(0.7);
        returning = 0;
      }
    }
  };

  const day = {
    ray,
    hand,
    /** The piece a hand holds, or -1. */
    get held() {
      return held;
    },
    /** Seconds since a gust began, or -1. */
    get gusting() {
      return gusting;
    },
    /** Whether what a gust took is still gone. */
    get emptied() {
      return cleared >= 0;
    },
    /** How hard it blows, from 0 to 1. */
    get blowing() {
      if (gusting < 0) return 0;
      const { build, blow, fade } = GUST;
      if (gusting < build) return (gusting / build) ** 2;
      return Math.min(Math.max(1 - (gusting - build - blow) / fade, 0), 1);
    },
    get shot(): Shot {
      const { open, wide, sock } = washing.layout.shots;
      if (cleared > CLEARED.look && cleared < CLEARED.call && isOut(PIECE.sock)) return sock;
      if (untouched < REST) return wide;
      return clock < AT.swipe + 0.5 || clock > DAY - 1.6 ? open : wide;
    },
    get mood() {
      return { awake, bird, spinner: stalled() ? -1 : spinner };
    },
    /** Hangs the washing out, the sheet still on its way from the window. */
    begin() {
      for (const i of PIECES.keys()) {
        if (i !== PIECE.nextJersey && i !== PIECE.sheet) washing.place(i);
      }
      washing.haul([PIECE.sheet], () => 1);
    },
    touch() {
      sound.wake();
      untouched = 0;
    },
    /** Clears every notification but one. */
    clearAll: gust,
    /** A tap: a puff of air at what is there. */
    puff() {
      const at = reach(-0.3, spot);
      wind.state.puffAt = d.vec3f(at.x, at.y, at.z);
      puffed.x = 0;
      puffed.y = 2;
      puffed.z = -13;
    },
    wakeCat() {
      glance = 2.2;
      sound.meow();
    },
    startle() {
      startle();
      sound.coo();
    },
    grab() {
      held = pick();
      stirring = held < 0;
      if (stirring) {
        const at = reach(0, last);
        wind.state.puffAt = d.vec3f(at.x, at.y, at.z);
        return false;
      }
      const z = washing.ropes.at(garments[held]!.rope, garments[held]!.x).z;
      reach(z + BEFORE, hand);
      for (const axis of ['x', 'y', 'z'] as const) {
        last[axis] = hand[axis];
        from[axis] = hand[axis];
      }
      return true;
    },
    move(dt: number) {
      const follow = 1 - Math.exp(-dt * 26);
      if (held < 0) {
        if (!stirring) return;
        // A hand through empty air drags the air with it
        const at = reach(0, hand);
        const speed = Math.max(dt, 1 / 120);
        puffed.x = Math.min(Math.max(((at.x - last.x) / speed) * 1.6, -15), 15);
        puffed.y = Math.min(Math.max(((at.y - last.y) / speed) * 1.6, -15), 15);
        puffed.z = Math.hypot(puffed.x, puffed.y) * -0.35;
        wind.state.puffAt = d.vec3f(at.x, at.y, -0.2);
        last.x = at.x;
        last.y = at.y;
        return;
      }
      const g = garments[held]!;
      const z = washing.ropes.at(g.rope, g.x).z;
      reach(z + BEFORE, hand);
      const [dx, dy] = [hand.x - from.x, hand.y - from.y];
      const step = Math.max(dt, 1 / 120);
      pull.x += ((hand.x - last.x) / step - pull.x) * follow;
      pull.y += ((hand.y - last.y) / step - pull.y) * follow;
      last.x = hand.x;
      last.y = hand.y;
      if (Math.hypot(dx, dy) > TUG.far || Math.hypot(pull.x, pull.y) > TUG.fast) {
        washing.unpeg(held, dx < 0 ? -1 : 1, 'roofs', 0, 0.12);
      }
    },
    /** Sounds the wind and the pulleys, once a frame. */
    listen() {
      sound.air(day.blowing, garments.filter((g) => g.state !== 'away').length / PIECES.length);
      for (const g of garments) {
        if (g.state === 'hung' && Math.abs(g.speed) > 0.8) {
          sound.squeak(g.x / washing.layout.walls, Math.abs(g.speed));
          break;
        }
      }
    },
    release() {
      held = -1;
      stirring = false;
      pull.x = 0;
      pull.y = 0;
    },

    /** Advances the day, unless it only blows while the washing settles. */
    step(dt: number, settling = false) {
      if (!settling) go(dt);
      if (gusting >= 0) {
        gusting += dt;
        if (gusting > GUST.build + GUST.blow + GUST.fade) gusting = -1;
      }
      const blowing = day.blowing;
      passed += dt;
      const lull = 0.75 + Math.sin(passed * 0.9) * 0.3;
      const { breeze } = wind.state;
      breeze.x = (0.35 * lull + blowing * 2.2) * values.wind;
      breeze.y = (0.1 + blowing * 0.9) * values.wind;
      breeze.z = (1.5 * lull + blowing * 8.5) * values.wind;
      wind.state.rough = (0.9 + blowing * 3.6) * (0.3 + values.wind * 0.7);
      for (const axis of ['x', 'y', 'z'] as const) {
        puffed[axis] *= Math.exp(-dt * 6);
        wind.state.puff[axis] = puffed[axis];
      }

      spinner += stalled() ? 0 : dt * (cleared > CLEARED.start ? 2.2 : 0.9);
      glance = Math.max(glance - dt, 0);
      awake += ((glance > 0 ? 1 : 0) - awake) * Math.min(dt * 9, 1);
      fly(dt);
    },
  };

  const fly = (dt: number) => {
    const { pigeon } = washing.layout;
    const line = washing.ropes.at(0, pigeon);
    if (bird.away > 0) {
      bird.away += dt;
      const t = bird.away;
      if (t < FLOWN) {
        bird = {
          away: t,
          facing: 1,
          x: line.x + t * 1.4 + t * t * 0.4,
          y: line.y + t * 1.5,
          z: -t * t * 1.3,
        };
      } else if (t < FLOWN + 2.2) {
        // Comes back the way it went
        const s = 1 - (t - FLOWN) / 2.2;
        const ease = s * s * (3 - 2 * s);
        bird = {
          away: t,
          facing: -1,
          x: line.x + ease * 5,
          y: line.y + 0.02 + ease * 2.6,
          z: line.z - ease * 5,
        };
      } else bird.away = 0;
    }
    if (bird.away === 0) bird = { away: 0, facing: 1, x: line.x, y: line.y + 0.008, z: line.z };
  };
  return day;
}

export type Day = ReturnType<typeof createDay>;
