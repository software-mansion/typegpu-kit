// One swimmer: where it is and what it feels, and how its body follows the way it goes

import { fitName, type CardState } from './cards.ts';
import { MARGIN, type Kind } from './kinds.ts';
import type { FileKey } from './terminal.ts';

export type Point = { x: number; y: number; z: number };

export interface Swimmer {
  readonly card: CardState;
  readonly file: FileKey;
  readonly kind: Kind;
  /** Its number in the school of sardines, or -1. */
  readonly member: number;
  readonly place: Point;
  readonly speed: Point;
  readonly goal: Point;
  /** Seconds until it picks another place to go. */
  bored: number;
  /** 0 while its name is in the listing, 1 once it is on its side. */
  named: number;
  /** Seconds it is still frightened for. */
  scared: number;
  /** Seconds it hurries for, out of the listing. */
  eager: number;
  /** Swallowed, or on the way down. */
  eaten: boolean;
  /** Free to leave the listing, and the seconds it still hangs back. */
  out: boolean;
  wait: number;
  /** 1 while it heads right, -1 left. */
  facing: number;
  tilt: number;
}

/** Where a swimmer wants to be, how fast it goes there, and how soon it is up to that speed. */
export interface Aim extends Point {
  pace: number;
  ease: number;
  /** Whether it gives way to its neighbours and slows down as it arrives. */
  calm: boolean;
}

/** The part of the way to its target that something following at `rate` covers in `dt`. */
export const follow = (dt: number, rate: number) => 1 - Math.exp(-dt * rate);
export const clamp = (x: number, low: number, high: number) => Math.min(high, Math.max(low, x));

/** The front of a swimmer, where its mouth is. */
export const mouthOf = ({ place, card, tilt }: Swimmer) => {
  const reach = card.size * 0.98 * Math.cos(card.yaw);
  return {
    x: place.x + reach * Math.cos(tilt),
    y: place.y + reach * Math.sin(tilt) - card.size * 0.03,
    z: place.z,
  };
};

/** Turns `self` the way it goes, moves its fins and stands its card there. `chasing` is
 * the side its prey is on, if it has any. */
export function pose(self: Swimmer, dt: number, chasing: number | undefined) {
  const { card, place, speed, kind } = self;
  const { size } = card;
  const rate = Math.hypot(speed.x, speed.y, speed.z);
  if (speed.x * self.facing < -0.05) self.facing *= -1;
  // By the shorter way round, and leaning into a climb
  const heading = chasing
    ? Math.atan2(speed.z * 0.2, chasing)
    : Math.atan2(speed.z * 0.5, self.facing * (Math.abs(speed.x) + 0.14));
  let turn = heading - card.yaw;
  turn -= Math.round(turn / (Math.PI * 2)) * Math.PI * 2;
  const most = dt * (chasing || self.scared > 0 ? 9 : 5.5);
  card.yaw += clamp(turn * follow(dt, 7), -most, most);
  const climb = clamp(speed.y / (rate + 0.2), -0.32, 0.32);
  self.tilt += (climb * Math.cos(card.yaw) - self.tilt) * follow(dt, 4);

  if (kind.species === 'turtle') {
    card.phase += dt * (1.5 + rate * 3);
    card.swing = 0.12;
  } else {
    card.phase += dt * (3.2 + (rate / size) * 5.5);
    card.swing = kind.species === 'eel' ? 0.42 : Math.min(0.62, 0.3 + rate * 0.3);
  }

  const cell = (size * MARGIN * 2) / card.grid.x;
  const [c, s] = [Math.cos(self.tilt) * cell, Math.sin(self.tilt) * cell];
  card.right.x = c;
  card.right.y = s;
  card.up.x = -s * 2;
  card.up.y = c * 2;
  Object.assign(card.origin, place);
  fitName(card, kind.name.length, self.named < 0.93 ? 0 : Math.abs(Math.cos(card.yaw)));
}
