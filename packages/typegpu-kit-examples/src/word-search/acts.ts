// What each word does when it is found: where its figure goes and how it moves, second by second

import type { Sound } from './audio.ts';
import type { Page, Word } from './layout.ts';

/** A figure as the CPU moves it. */
export interface Body {
  origin: [number, number, number];
  roll: number;
  scale: number;
  time: number;
  reach: number;
  heart: [number, number];
  a: [number, number, number, number];
  b: [number, number, number, number];
}

export interface Push {
  at: [number, number];
  radius: number;
  height: number;
  kick: number;
  /** Steps of the sheet it still kicks for. */
  left: number;
}

/** What an act does to everything but its figure. */
export interface Stagehands {
  /** Swells the paper this frame. */
  swell(x: number, y: number, radius: number, height: number): void;
  /** Kicks the paper this frame, up or down. */
  kick(x: number, y: number, radius: number, strength: number): void;
  /** Runs once, the first frame past `at` seconds. */
  once(at: number, does: () => void): void;
  /** Runs `count` times, `gap` seconds apart from `from` on. */
  each(from: number, gap: number, count: number, does: (i: number) => void): void;
  /** Knocks the pen away, if the hand is the page's own. */
  toss(velocity: [number, number, number], turns: number): void;
  knock(by: number): void;
  sound(name: Sound): void;
  /** Where the pen is. */
  readonly pen: readonly [number, number, number];
  readonly dt: number;
}

export interface Act {
  /** Seconds it lasts. */
  readonly long: number;
  /** When its word is crossed off. */
  readonly done: number;
  play(body: Body, t: number, page: Page, hands: Stagehands): void;
  /** Where the pen waits meanwhile, in the hand of nobody. */
  pen(t: number, body: Body, page: Page): [number, number, number];
  /** Who turns up as well, if its word has been found before, and what it does. */
  readonly friend?: Word;
  readonly join?: Join;
}

type Join = (body: Body, t: number, page: Page, hands: Stagehands, lead: Body) => void;

const clamp = (value: number, low: number, high: number) => Math.min(Math.max(value, low), high);
const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const smooth = (from: number, to: number, value: number) => {
  const t = clamp((value - from) / (to - from), 0, 1);
  return t * t * (3 - 2 * t);
};

/** Where the puzzle lies, for figures to keep off the headline and the small print. */
const roomOf = ({ grid, half, upright }: Page) => ({
  left: grid.left,
  right: half[0],
  top: upright ? grid.top : half[1],
  bottom: upright ? grid.top - grid.rows * grid.pitch : -half[1],
});

/** Puts a figure's middle over a point of the page, `high` above it. */
const over = (body: Body, x: number, y: number, high: number) => {
  body.origin = [x, y, high];
};

const whale: Act = {
  long: 3.5,
  done: 2.7,
  play(body, t, page, hands) {
    const [hx, hy] = body.heart;
    const { left, right, top, bottom } = roomOf(page);
    body.scale = page.upright ? 4 : 4.6;
    const middle = clamp(hx + 0.4, left + body.scale * 0.95, right - body.scale * 1.1);
    const k = clamp((t + 0.12) / 3.1, 0, 1);
    // Quick up, slow over the top, quick down
    const u = k + 0.125 * Math.sin(k * Math.PI * 2);
    const arc = Math.sin(u * Math.PI);
    const x = middle + mix(-2.1, 2.1, u) * (body.scale / 4.9);
    const y = clamp(hy, bottom + 3.7, top - 4.2) - 0.7 + 1.9 * arc;
    over(body, x, y, mix(-2.5, 2.3, arc ** 0.75));
    body.roll = mix(0.72, -0.72, u);
    body.a = [
      mix(-0.62, 0.62, u),
      mix(0.1, 0.34, arc),
      Math.sin(t * 4.4) * 0.3,
      mix(-0.55, 0.3, u),
    ];
    body.b = [Math.sin(t * 2.6 + 0.6) * 0.35, 0, 0, 0];

    const rising = smooth(0, 0.25, t) * (1 - smooth(0.3, 0.6, t));
    hands.swell(x + 0.6, y + 0.2, 1.7, rising * 0.85);
    hands.once(0, () => hands.sound('swell'));
    hands.once(0.3, () => {
      hands.kick(x + 1, y, 1.5, 420);
      hands.sound('breach');
      hands.knock(0.8);
    });
    hands.once(2.05, () => hands.toss([0.8, 1.2, 7.4], 2));
    hands.once(2.62, () => {
      hands.kick(x + 2.2, y - 1.4, 1.3, -760);
      hands.sound('splash');
      hands.knock(1);
    });
    hands.once(2.95, () => hands.kick(x - 0.6, y, 1.2, -420));
  },
  // Below and to the right, where the whale comes down
  pen: (t, { heart: [x, y] }, page) => [
    Math.min(x + 2.6, page.half[0] - 2),
    Math.max(y - 1.7, 0.6 - page.half[1]),
    1.4 + Math.sin(t * 3) * 0.08,
  ],
};

/** Up out of the page by `to` seconds, and back under it from `from`. */
const above = (t: number, to: number, from: number, long: number) =>
  smooth(0, to, t) * (1 - smooth(from, long, t));

const cat: Act = {
  long: 5.4,
  done: 3.9,
  play(body, t, page, hands) {
    const [hx, hy] = body.heart;
    const { left, right, top, bottom } = roomOf(page);
    body.scale = page.upright ? 3.3 : 3.75;
    const x = clamp(hx - 3.2, left + body.scale * 0.8, right - body.scale);
    const y = clamp(hy, bottom + body.scale * 1.32, top - body.scale * 1.5);
    const up = above(t, 0.75, 4.7, 5.4);
    over(body, x, y, mix(-3.4, 1.25, up) + 0.5 * Math.sin(Math.min(t / 0.95, 1) * Math.PI));
    body.roll = 0;
    // It minds the pen, wherever that goes
    const [px, py] = hands.pen;
    const [dx, dy] = [(px - x) / body.scale, (py - y) / body.scale - 0.36];
    const ease = 1 - Math.exp(-hands.dt * 9);
    body.a[0] = mix(body.a[0], clamp(dx * 1.1, -1, 1), ease);
    body.a[1] = mix(body.a[1], clamp(dy * 1.3, -1, 1), ease);
    body.a[2] = Math.sin(t * 2.4);
    body.a[3] = Math.max(smooth(1.3, 1.38, t) * (1 - smooth(1.42, 1.52, t)), 0);
    // Two feints, then a swipe that lands
    const swipe = (at: number, long: number) =>
      Math.sin(clamp((t - at) / long, 0, 1) * Math.PI) ** 0.7;
    const paw = Math.max(swipe(1.7, 0.5) * 0.8, swipe(2.45, 0.42), swipe(3.05, 0.5));
    const wag = Math.sin(t * 17) * 0.05 * paw;
    body.b = [
      clamp(dx, 0.5, 0.74) + wag,
      clamp(dy + 0.36, -0.2, 0.3),
      paw,
      smooth(2.2, 2.4, t) * (1 - smooth(2.5, 2.6, t)),
    ];
    hands.swell(x, y - 1.5, 2, smooth(0, 0.25, t) * (1 - smooth(0.45, 0.8, t)) * 0.7);
    hands.once(0, () => hands.sound('swell'));
    hands.once(0.4, () => {
      hands.kick(x, y - 1, 1.6, 300);
      hands.sound('pop');
    });
    hands.once(1.1, () => hands.sound('purr'));
    hands.once(3.24, () => {
      hands.toss([4.4, 1.4, 6.4], 2);
      hands.sound('tick');
    });
    hands.once(4.95, () => {
      hands.kick(x, y - 1, 1.6, -420);
      hands.sound('splash');
    });
  },
  // Dangled in front of it
  pen(t, body, page) {
    const [x, y] = body.origin;
    const s = body.scale;
    return [
      Math.min(x + s * (0.8 + 0.2 * Math.sin(t * 1.9 - 1.2)), page.half[0] - 2.4),
      y + s * (0.34 + 0.3 * Math.sin(t * 2.9)),
      2.6,
    ];
  },
};

/** The cat again, small and off to the side, once it has seen a spider. */
const catWatches: Join = (body, t, page, hands, lead) => {
  const { right, top, bottom } = roomOf(page);
  body.scale = page.upright ? 2.5 : 2.8;
  const x = right - body.scale;
  const y = (top + bottom) / 2 + (page.upright ? 3.6 : 1.1);
  const long = ACTS.SPIDER.long;
  over(body, x, y, mix(-2.6, 1, above(t, 0.8, long - 0.7, long)));
  body.roll = 0;
  const [dx, dy] = [(lead.origin[0] - x) / body.scale, (lead.origin[1] - y) / body.scale];
  const ease = 1 - Math.exp(-hands.dt * 8);
  body.a[0] = mix(body.a[0], clamp(dx, -1, 1), ease);
  body.a[1] = mix(body.a[1], clamp(dy * 1.2, -1, 1), ease);
  body.a[2] = Math.sin(t * 3.4);
  body.a[3] = 0;
  const near = 1 - smooth(0.9, 1.7, Math.hypot(dx, dy));
  const paw = near * Math.max(Math.sin(t * 7), 0) ** 0.6;
  body.b = [clamp(dx, -0.1, 0.7), clamp(dy, -0.8, 0.3), paw, near * 0.7];
};

const spider: Act = {
  long: 6,
  done: 4.6,
  friend: 'CAT',
  join: catWatches,
  play(body, t, page, hands) {
    const [hx, hy] = body.heart;
    const { left, right, top, bottom } = roomOf(page);
    body.scale = page.upright ? 3.2 : 3.6;
    const [homeX, homeY] = [
      clamp(hx, left + body.scale * 0.85, right - body.scale),
      clamp(hy, bottom + body.scale, top - body.scale * 0.9),
    ];
    const { long } = spider;
    const up = above(t, 0.7, long - 0.8, long);
    if (t < 0.7) body.origin = [homeX, homeY, 0];
    // Round the page and home again, on a path that wanders
    // Spiders run, stop dead, and run again
    const dashes = 3;
    const run = clamp((t - 1.1) / (long - 1.9), 0, 1) * dashes;
    const s = Math.min((Math.floor(run) + smooth(0.32, 1, run % 1)) / dashes, 1);
    const way = (k: number): [number, number] => {
      const turn = k * Math.PI * 2;
      const [middleX, middleY] = [left + (page.upright ? 4.6 : 3.4), (top + bottom) / 2 - 0.8];
      const settle = smooth(0, 0.16, k) * (1 - smooth(0.84, 1, k));
      return [
        mix(homeX, middleX + Math.sin(turn + 0.4) * 0.8, settle),
        mix(homeY, middleY + Math.cos(turn + 0.4) * 0.7, settle),
      ];
    };
    const [x, y] = way(s);
    const [nextX, nextY] = way(Math.min(s + 0.012, 1));
    const [stepX, stepY] = [x - body.origin[0], y - body.origin[1]];
    const walked = Math.hypot(stepX, stepY);
    if (s > 0 && s < 1) {
      const heading = Math.atan2(x - nextX, nextY - y);
      const turn = Math.atan2(Math.sin(heading - body.roll), Math.cos(heading - body.roll));
      body.roll += turn * (1 - Math.exp(-hands.dt * 4));
    }
    body.origin = [x, y, mix(-1.1, 0.05, up)];
    body.a = [body.a[0] + walked / (body.scale * 0.75), up, 0, 0];
    hands.swell(
      x,
      y,
      1.1,
      t < 0.7 ? 0.7 * smooth(0, 0.3, t) * (1 - smooth(0.4, 0.7, t)) : -0.12 * up,
    );
    hands.once(0, () => hands.sound('swell'));
    hands.once(0.35, () => {
      hands.kick(hx, hy, 0.9, 380);
      hands.sound('pop');
    });
    hands.each(1.2, 0.15, 24, () => hands.sound('tick'));
    hands.once(long - 0.45, () => {
      hands.kick(x, y, 1, -420);
      hands.sound('splash');
    });
  },
  pen: (_t, _body, page) => [page.half[0] * 0.5, 0.8 - page.half[1], 1.4],
};

/** The whale comes up under the umbrella and blows. */
const whaleBlows: Join = (body, t, page, _hands, lead) => {
  const { long } = ACTS.UMBRELLA;
  body.scale = page.upright ? 2.7 : 3.1;
  const up = above(t - 0.9, 0.9, long - 2.0, long - 1.1);
  const { left, right, top, bottom } = roomOf(page);
  const x = clamp(lead.origin[0] - 0.3 * body.scale, left + body.scale * 0.8, right - body.scale);
  const y = Math.max(top - 8.8, bottom + 0.6 + body.scale * 0.45);
  over(body, x, y + Math.sin(t * 2.2) * 0.12, mix(-2.4, 1.1, up));
  body.roll = 0.12 + 0.06 * Math.sin(t * 1.9);
  body.a = [0.25 + 0.1 * Math.sin(t), 0.3, Math.sin(t * 4) * 0.35, -0.25];
  body.b = [
    Math.sin(t * 3) * 0.4,
    smooth(1.9, 2.2, t) * (1 - smooth(long - 2.2, long - 1.8, t)),
    0,
    0,
  ];
};

const umbrella: Act = {
  long: 6,
  done: 4.7,
  friend: 'WHALE',
  join: whaleBlows,
  play(body, t, page, hands) {
    const [hx, hy] = body.heart;
    const [halfX, halfY] = page.half;
    const { long } = umbrella;
    body.scale = page.upright ? 2.9 : 3.3;
    const open =
      t < 0.75 ? 0.04 : 1 + 0.35 * Math.exp(-(t - 0.75) * 6) * -Math.cos((t - 0.75) * 17);
    const shut = smooth(long - 1.1, long - 0.75, t);
    const float = smooth(0.8, 2.6, t) * (1 - smooth(long - 1.5, long - 0.5, t));
    const { left, right, top, bottom } = roomOf(page);
    const x = clamp(hx, left + body.scale * 0.95, right - body.scale - 0.2);
    const y = clamp(hy, bottom + body.scale, top - body.scale * 1.15);
    const high = clamp(top - body.scale * 1.2, y - 1, y + 2);
    over(
      body,
      x + Math.sin(t * 1.4) * 0.45 * float,
      mix(y, high, float) + Math.sin(t * 2.7) * 0.14 * float,
      mix(-3, 0.9, above(t, 0.55, long - 0.75, long)) + float * 0.7,
    );
    body.roll = 0;
    body.a = [
      Math.max(mix(open, 0.03, shut), 0.03),
      t * 0.45 + 2.4 * smooth(0.6, 1.5, t),
      Math.sin(t * 1.4 + 0.6) * 0.24 * float + 0.16,
      smooth(1, 1.5, t) * (1 - smooth(long - 1.7, long - 1.2, t)),
    ];
    hands.swell(x, y, 1.3, smooth(0, 0.25, t) * (1 - smooth(0.4, 0.7, t)) * 0.9);
    hands.once(0, () => hands.sound('swell'));
    hands.once(0.35, () => hands.kick(x, y, 1.1, 360));
    hands.once(0.76, () => {
      hands.sound('pop');
      hands.knock(0.7);
      hands.kick(x, y, 1.6, -200);
    });
    // Drops drum on the paper
    hands.each(1.4, 0.13, 22, (i) => {
      const [u, v] = [(i * 0.618) % 1, (i * 0.755) % 1];
      hands.kick((u * 2 - 1) * halfX * 0.85, (v * 2 - 1) * halfY * 0.85, 0.16, -190);
      hands.sound('tick');
    });
    hands.once(long - 0.35, () => {
      hands.kick(x, y, 1.1, -520);
      hands.sound('splash');
    });
  },
  pen: (_t, _body, page) => [page.half[0] * 0.55, -page.half[1] * 0.5, 1.5],
};

const volcano: Act = {
  long: 6,
  done: 3.4,
  play(body, t, page, hands) {
    const [hx, hy] = body.heart;
    const { left, right, top, bottom } = roomOf(page);
    const { long } = volcano;
    body.scale = page.upright ? 3.5 : 3.9;
    const x = clamp(hx, left + body.scale * 0.95, right - body.scale * 0.95);
    const y = clamp(hy, bottom + body.scale * 1.26, top - body.scale);
    const grown = above(t, 1.5, long - 1.1, long);
    const shake = Math.sin(t * 61) * 0.03 * smooth(0.2, 0.8, t) * (1 - smooth(2, 4.8, t));
    over(body, x + shake, y, mix(-2.4, 0.9, above(t, 0.9, long - 0.9, long)));
    body.roll = 0;
    const blow = smooth(1.45, 1.75, t) * (1 - smooth(long - 0.9, long - 0.5, t));
    body.a = [mix(0.15, 1, grown), blow, Math.max(t - 1.45, 0), 0];
    hands.swell(x, y - body.scale * 0.45, 2.6, 0.8 * above(t, 0.9, long - 1, long));
    hands.once(0, () => hands.sound('rumble'));
    hands.each(0.2, 0.13, 9, () => hands.knock(0.35));
    hands.once(1.48, () => {
      hands.sound('breach');
      hands.knock(1.6);
      hands.kick(x, y, 1.8, -420);
    });
    hands.each(2.1, 0.17, 14, (i) => {
      const [u, v] = [(i * 0.618) % 1, (i * 0.381) % 1];
      const away = body.scale * (0.6 + 0.6 * v);
      hands.kick(x + (u * 2 - 1) * away, y - body.scale * (0.3 + 0.4 * v), 0.2, -260);
      hands.sound('tick');
    });
  },
  pen: (_t, _body, page) => [-page.half[0] * 0.1, page.half[1] * 0.55, 1.6],
};

export const ACTS: Readonly<Record<Word, Act>> = {
  WHALE: whale,
  CAT: cat,
  SPIDER: spider,
  UMBRELLA: umbrella,
  VOLCANO: volcano,
};
