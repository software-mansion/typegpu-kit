// What the fish and the turtle are up to: where each swims, who gathers to food, who flees and who
// is swallowed. Plain numbers, written to the cards once a frame

import type { Cards } from './cards.ts';
import { KINDS } from './kinds.ts';
import { SPECIES } from './species.ts';
import { DEPTH, EYE } from './stage.ts';
import {
  clamp,
  follow,
  mouthOf,
  pose,
  swim,
  type Aim,
  type Point,
  type Swimmer,
} from './swimmer.ts';
import type { FileKey } from './terminal.ts';

export interface Meal {
  readonly prey: Swimmer;
  /** Whether nothing else is hunted. */
  readonly last: boolean;
}

/** Where to gather, for everybody when there are crumbs and for the curious otherwise. */
export interface Food extends Point {
  readonly crumbs: boolean;
}

/** Whether it takes its file's name from the listing, as the first of a school does. */
export const leads = ({ member }: Swimmer) => member < 1;

/** Seconds between two bites, at least. */
const GULP = 0.24;

export type Tank = ReturnType<typeof createTank>;

/** Puts everyone in. `aspect` is read each frame: half the glass's width over its height. */
export function createTank(cards: Cards, room: { aspect: number }) {
  // An even, repeatable spread in place of chance
  let drawn = 0;
  const next = (low: number, high: number) => {
    drawn = (drawn + 0.754877666) % 1;
    return low + (high - low) * drawn;
  };

  /** Everything is smaller in a narrow window. */
  const scale = () => clamp(room.aspect / 1.62, 0.45, 1);

  const firstOfSchool = KINDS.findIndex(({ file }) => file === 'sardines');
  const swimmers = KINDS.map((kind, i): Swimmer => {
    const card = cards.states[i]!;
    if (kind.species !== 'turtle') card.kind = SPECIES.indexOf(kind.species);
    card.fill = 0.17;
    return {
      card,
      kind,
      file: kind.file,
      member: kind.file === 'sardines' ? i - firstOfSchool : -1,
      place: { x: 0, y: 0, z: 1 },
      speed: { x: 0.1, y: 0, z: 0 },
      goal: { x: 1, y: 0, z: 1 },
      bored: 0,
      named: 0,
      scared: 0,
      eager: 0,
      eaten: false,
      out: false,
      wait: 0,
      facing: 1,
      tilt: 0,
    };
  });
  const tuna = swimmers[0]!;
  const puffer = swimmers.find(({ file }) => file === 'puffer')!;
  const guide = swimmers[firstOfSchool]!;

  const events = { meal: undefined as ((meal: Meal) => void) | undefined };
  /** Who the tuna is after now and next, for how long, and which way it is headed. */
  let hunt: { prey: Swimmer; others: Swimmer[]; since: number; facing: number } | undefined;
  /** The file to hunt once its swimmers are out. */
  let wanted: FileKey | undefined;
  let time = 0;

  /** Half the tank's width at a depth, as far as a swimmer of `size` goes. */
  const side = (z: number, size: number) =>
    Math.max(0.1, (room.aspect * (EYE + z)) / EYE - size * 0.85);

  /** Whether it is hunted, or its school is. */
  const isPrey = ({ file }: Swimmer) => hunt?.prey.file === file;

  /** The tuna's growth from what it has swallowed: where it is, how fast it goes, and where to. */
  const bulk = { now: 0, speed: 0, goal: 0 };
  /** Seconds left of the tuna's pass across the glass after its meal, and the side it goes to. */
  const pass = { left: 0, side: 1 };

  /** Whether everybody keeps out of the way of something on the floor. */
  let hushed = false;

  /** Whoever everybody else makes room for: the tuna and its meal, or a blown up puffer. */
  const star = () => {
    if (hunt || pass.left > 0) return tuna;
    return puffer.card.puff > 0.12 && !puffer.eaten ? puffer : undefined;
  };

  const wander = (self: Swimmer) => {
    const { goal, kind, place } = self;
    goal.z = next(...kind.depth);
    const reach = side(goal.z, self.card.size);
    if (kind.species === 'eel') {
      // Hidden: never far from the weeds
      goal.x = room.aspect * next(0.72, 1.12);
      goal.y = next(-0.72, -0.2);
    } else {
      // Mostly the open water, now and then through the listing
      goal.x = next(0, 1) < 0.16 ? next(-0.9, -0.3) * reach : next(0.02, 0.98) * reach;
      if (Math.abs(goal.x - place.x) < kind.size) goal.x = place.x > reach * 0.4 ? 0 : reach * 0.9;
      goal.y = next(-0.62, 0.7);
    }
    self.bored = next(4, 9);
  };

  /** What `self` does next: the last that applies of roaming, schooling, feeding and the hunt. */
  const aimOf = (self: Swimmer, i: number, food: Food | undefined): Aim => {
    const { kind, member, goal } = self;
    const small = scale();
    const { size } = self.card;
    if (hunt && self === tuna) {
      const { prey, since } = hunt;
      return {
        x: prey.place.x - hunt.facing * size * 0.95,
        y: prey.place.y,
        z: prey.place.z,
        pace: 0.9 + since * 1.3,
        ease: 5,
        calm: false,
      };
    }
    if (pass.left > 0 && self === tuna) {
      // Right across the glass, and out of the picture
      const x = pass.side * room.aspect * 2.6;
      return { x, y: 0.1, z: 0.12, pace: 0.95, ease: 2.4, calm: false };
    }
    if (star() === self) {
      return { x: room.aspect * 0.42, y: 0.08, z: 0.12, pace: 1.7, ease: 3, calm: true };
    }
    if (isPrey(self)) {
      // Into the open water, away from the listing, one behind the other
      const turn = time * 1.9 - member * 0.3;
      const x = room.aspect * (0.5 + 0.36 * Math.cos(turn));
      return {
        x,
        y: 0.12 + 0.34 * Math.sin(turn * 1.3),
        z: 0.3,
        pace: 0.75,
        ease: 1.7,
        calm: false,
      };
    }

    if (star() || hushed) {
      // Out of the way: the tuna past the edge, the puffer where its turn will find it, and the
      // others far back, along the top and the bottom
      const far = { pace: 1.3, ease: 3, calm: true };
      if (self === tuna) return { x: pass.side * room.aspect * 2.7, y: 0.1, z: 1.95, ...far };
      if (self === puffer && !hushed) return { x: room.aspect * 0.8, y: -0.42, z: 1.1, ...far };
      const share = (i * 0.618 + 0.86) % 1;
      const top = i % 2 === 1;
      const x = room.aspect * (top ? 1.15 - 1.95 * share : -0.4 - share);
      const y = top ? 1.3 - (i % 3) * 0.2 : -0.52 + (i % 3) * 0.06;
      const sway = Math.sin(time * 0.6 + i * 1.7);
      return { x: x + sway * 0.45, y: y + sway * 0.08, z: 1.95, ...far };
    }

    const hurry = (self.scared > 0 ? 2.4 : 1) * (self.eager > 0 ? 2.3 : 1);
    const pace = kind.speed * (0.6 + 0.4 * small) * hurry;
    const curious = kind.species === 'koi' || kind.species === 'clown' || member >= 0;
    if (food && self.scared === 0 && (food.crumbs ? kind.species !== 'eel' : curious)) {
      const turn = i * 2.4 + time * 0.5;
      const ring = size * 1.25 + 0.2 + (i % 3) * 0.09;
      return {
        x: food.x + Math.cos(turn) * ring,
        y: food.y + Math.sin(turn) * ring * 0.55,
        z: food.z + (self === tuna ? 0.45 : 0) + Math.sin(turn * 0.7) * 0.2,
        pace: pace * 3,
        ease: 2.6,
        calm: true,
      };
    }
    const ease = self.scared > 0 ? 1.4 : 1.7;
    if (member > 0) {
      // The school keeps round its first
      const lead = guide.eaten ? goal : guide.place;
      const turn = i * 2.4 + time * 0.4;
      return {
        x: lead.x + Math.cos(turn) * 0.42 * small * (0.5 + (member % 3) * 0.3),
        y: lead.y + Math.sin(turn * 1.3) * 0.24 * small,
        z: lead.z + Math.sin(turn) * 0.25,
        pace: pace * 0.9,
        ease,
        calm: true,
      };
    }
    return { ...goal, pace, ease, calm: true };
  };

  /** Sets off after what is wanted, if it is there. */
  const setOff = () => {
    const [prey, ...others] = swimmers.filter((each) => each.file === wanted && !each.eaten);
    if (!prey) wanted = undefined;
    if (!prey || tuna.named < 1 || [prey, ...others].some((each) => each.named < 1)) return;
    wanted = undefined;
    hunt = { prey, others, since: 0, facing: Math.sign(prey.place.x - tuna.place.x) || 1 };
  };

  /** Draws the prey in and swallows it once it is at the tuna's mouth. */
  const bite = (dt: number) => {
    const { card, place } = tuna;
    if (!hunt) {
      card.gape -= card.gape * follow(dt, 5);
      return;
    }
    const { prey, others, since } = hunt;
    // Turns round once it has overshot
    if ((prey.place.x - place.x) * hunt.facing < -card.size * 0.3) hunt.facing *= -1;
    const front = mouthOf(tuna);
    const away = ({ place: at }: Swimmer) =>
      Math.hypot(front.x - at.x, front.y - at.y, (front.z - at.z) * 0.5);
    const gap = away(prey);
    const pull = follow(dt, 7) * Math.max(0, 1 - gap / (card.size * (1.1 + since * 0.3)));
    prey.place.x += (front.x - prey.place.x) * pull;
    prey.place.y += (front.y - prey.place.y) * pull;
    prey.place.z += (front.z - prey.place.z) * pull;
    card.gape += ((gap < card.size * 0.75 ? 1 : 0) - card.gape) * follow(dt, 12);
    if (gap >= 0.13 + prey.card.size * 0.6 || since < GULP) return;

    prey.eaten = true;
    prey.card.suck = 0.01;
    // Glides on while it swallows
    tuna.facing = hunt.facing;
    tuna.goal.x = place.x + tuna.facing * 1.2;
    tuna.goal.y = place.y + 0.15;
    tuna.bored = 1.4;
    others.sort((a, b) => away(a) - away(b));
    const following = others.shift();
    if (!following) Object.assign(pass, { left: 3, side: -Math.sign(place.x) || 1 });
    hunt = following && { ...hunt, prey: following, since: 0 };
    events.meal?.({ prey, last: !following });
  };

  return {
    swimmers,
    tuna,
    events,
    mouthOf,
    scale,
    puffer,
    /** The file being hunted, or about to be. */
    get hunted() {
      return hunt?.prey.file ?? wanted;
    },
    /** Whether one alone has the stage: the first out of the listing, or the star of a scene. */
    get solo() {
      return (tuna.out && guide.wait > 0) || star() !== undefined || hushed;
    },
    /** Keeps everybody out of the way, for as long as it is set. */
    hush(on: boolean) {
      hushed = on;
    },

    /** Puts everyone back behind their file's name. */
    reset(rowOf: (file: FileKey) => { x: number; y: number }) {
      hunt = undefined;
      wanted = undefined;
      pass.left = 0;
      Object.assign(bulk, { now: 0, speed: 0, goal: 0 });
      drawn = 0;
      time = 0;
      for (const self of swimmers) {
        const row = rowOf(self.file);
        const i = Math.max(0, self.member);
        self.place.x = row.x + (i > 0 ? ((i * 0.618) % 1) * 0.6 - 0.3 : 0);
        self.place.y = row.y + (i > 0 ? ((i * 0.38) % 1) * 0.3 - 0.15 : 0);
        self.place.z = self.kind.depth[0] + 0.12 + (i % 3) * 0.2;
        Object.assign(self.speed, { x: 0.12, y: 0, z: 0 });
        Object.assign(self, { bored: 0, named: 0, scared: 0, eager: 0, eaten: false, out: false });
        Object.assign(self, { facing: 1, tilt: 0 });
        Object.assign(self.card, { shown: 0, lit: 0, suck: 0, puff: 0, gape: 0, yaw: 0.2 });
      }
    },

    /** Lets a file's swimmers out of the listing. */
    release(file: FileKey) {
      for (const self of swimmers) {
        if (self.file !== file || self.out) continue;
        const { depth, debut } = self.kind;
        self.out = true;
        self.wait = debut[2];
        self.goal.x = debut[0] * room.aspect * (1 + depth[0] / EYE);
        self.goal.y = debut[1];
        self.goal.z = depth[0] + 0.1;
        self.bored = 5;
        self.eager = 1.7;
      }
    },

    /** Brings back a file that was removed, from beyond the glass's edge. */
    restore(file: FileKey) {
      for (const self of swimmers) {
        if (self.file !== file || !self.eaten) continue;
        self.eaten = false;
        self.card.suck = 0;
        self.card.shown = 0;
        self.place.x = side(self.place.z, 0) + self.kind.size * 2;
        wander(self);
      }
    },

    /** Has the tuna grow to `share` more than its own size. */
    fatten(share: number) {
      bulk.goal = share;
    },
    /** Sends the tuna after everyone of `file`, as soon as they are out of the listing. */
    chase(file: FileKey) {
      wanted = file;
    },

    /** Frightens everyone away from a point of the glass. */
    startle(x: number, y: number) {
      hunt = undefined;
      wanted = undefined;
      pass.left = 0;
      for (const self of swimmers) {
        const { place, speed, goal } = self;
        const far = Math.hypot(place.x - x, place.y - y) + 0.05;
        const [dx, dy] = [(place.x - x) / far, (place.y - y) / far];
        const hard = 3.4 * Math.exp(-far * 0.55) * (self.kind.species === 'turtle' ? 0.3 : 1);
        goal.x = place.x + dx * 1.6;
        goal.y = place.y + dy * 0.8;
        goal.z = Math.min(DEPTH - 0.5, place.z + 0.5);
        speed.x += dx * hard;
        speed.y += dy * hard * 0.6;
        speed.z += hard * 0.45;
        self.scared = 1.5;
        self.bored = 1.8;
      }
    },

    /** Moves everyone by `dt` seconds. `food` is where they gather, if there is any. */
    update(dt: number, food: Food | undefined) {
      time += dt;
      const small = scale();
      if (wanted) setOff();
      if (hunt) hunt.since += dt;
      // Crumbs end the show
      pass.left = food?.crumbs ? 0 : Math.max(0, pass.left - dt);
      // Springs to its new size with every bite
      bulk.speed += ((bulk.goal - bulk.now) * 210 - bulk.speed * 13) * dt;
      bulk.now += bulk.speed * dt;
      swimmers.forEach((self, i) => {
        const { card, place, goal } = self;
        card.size = self.kind.size * small * (1 + card.puff * 0.5);
        if (self === tuna) card.size *= 1 + bulk.now;
        card.haze += ((self === star() || isPrey(self) ? 0 : 1) - card.haze) * follow(dt, 5);
        if (self.out) self.wait = Math.max(0, self.wait - dt);
        if (!self.out || self.wait > 0) return;
        self.named = Math.min(1, self.named + dt * 1.15);
        // The names of those who only look on are no louder than their bodies
        const looksOn = hushed || (star() !== undefined && star() !== self && !isPrey(self));
        const lit = self.named < 0.93 ? 0 : looksOn ? 0.25 : 1;
        card.lit += (lit - card.lit) * follow(dt, 14);
        if (self.eaten) {
          if (card.suck === 0) return;
          card.suck = Math.min(1.4, card.suck + dt * 1.7);
          Object.assign(card.mouth, mouthOf(tuna));
          if (card.suck >= 1.4) Object.assign(card, { shown: 0, suck: 0 });
          return;
        }
        card.shown = Math.min(1, card.shown + dt * 1.6);
        self.bored -= dt;
        self.scared = Math.max(0, self.scared - dt);
        self.eager = Math.max(0, self.eager - dt);
        const reached = Math.hypot(goal.x - place.x, goal.y - place.y) < card.size * 0.6;
        if (self.bored <= 0 || (reached && self.eager === 0)) wander(self);
        swim(self, aimOf(self, i, food), swimmers, dt);
        if (isPrey(self)) {
          const edge = side(place.z, card.size) * 0.96;
          place.x = clamp(place.x, -edge, edge);
        }
        if (self === tuna) bite(dt);
        pose(self, dt, self === tuna ? hunt?.facing : undefined);
      });
    },
  };
}
