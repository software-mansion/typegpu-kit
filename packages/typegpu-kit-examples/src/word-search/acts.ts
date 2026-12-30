// What each word does when it is found: where its figure goes and how it moves, second by second

import {
  above,
  clamp,
  mix,
  over,
  roomOf,
  smooth,
  type Act,
  type Body,
  type Join,
} from './acting.ts';
import { catPose, pawOf } from './cat.ts';
import type { Word } from './layout.ts';
import { spiderPose } from './spider.ts';
import { TOWARD, UP } from './stage.ts';
import { sheltered, umbrellaPose } from './umbrella.ts';
import { volcanoPose } from './volcano.ts';
import { whalePose } from './whale.ts';

const whale: Act = {
  long: 3.5,
  done: 2.7,
  play(body, t, page, hands) {
    const [hx, hy] = body.heart;
    const { left, right, top, bottom } = roomOf(page);
    body.scale = page.upright ? 3.9 : 4.35;
    // Its tail keeps off the headline
    const middle = clamp(hx + 0.4, left + body.scale * 1.2, right - body.scale * 1.1);
    const k = clamp((t + 0.12) / 3.1, 0, 1);
    // Quick up, slow over the top, quick down
    const u = k + 0.125 * Math.sin(k * Math.PI * 2);
    const arc = Math.sin(u * Math.PI);
    const x = middle + mix(-1.8, 2.1, u) * (body.scale / 4.9);
    const y = clamp(hy, bottom + 3.7, top - 4.2) - 1.2 + 1.9 * arc;
    over(body, x, y, mix(-2.5, 2.3, arc ** 0.75));
    body.roll = mix(0.72, -0.72, u);
    Object.assign(
      body,
      whalePose({
        yaw: mix(-0.62, 0.62, u),
        bend: mix(0.1, 0.34, arc),
        beat: Math.sin(t * 4.4) * 0.3,
        arms: Math.sin(t * 2.6 + 0.6) * 0.35,
        roll: mix(-0.55, 0.3, u),
        blow: 0.55 * smooth(0.8, 1.1, t) * (1 - smooth(1.9, 2.3, t)),
      }),
    );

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
    over(body, x, y, mix(-3.4, 0.8, up) + 0.5 * Math.sin(Math.min(t / 0.95, 1) * Math.PI));
    body.roll = 0;
    // It stares out of the page first, then minds the pen, in glances
    const [px, py] = hands.pen;
    const [dx, dy] = [(px - x) / body.scale, (py - y) / body.scale - 0.36];
    hands.each(1.95, 1.5, 2, () => {
      body.aim = [clamp(dx, -0.4, 0.4), clamp(dy, -0.4, 0.4)];
    });
    glance(body, dx * smooth(1.2, 1.5, t), hands.dt);
    // The paw comes up, feints twice and bats
    const paw = smooth(2.25, 2.6, t) * (1 - smooth(3.7, 4.1, t));
    const bat = Math.sin(clamp((t - 2.7) / 0.3, 0, 2) * Math.PI) ** 2 * 0.09;
    const swat = smooth(3.24, 3.32, t) * (1 - smooth(3.45, 3.7, t)) * 0.16;
    Object.assign(
      body,
      catPose({
        look: body.look,
        gaze: body.gaze,
        tail: Math.sin(t * 2.4),
        paw: [clamp(dx, 0.6, 0.78) + swat, clamp(dy + 0.36, 0, 0.3) - bat],
        raised: paw,
        crouch: 0,
      }),
    );
    hands.swell(x, y - 1.5, 2, smooth(0, 0.25, t) * (1 - smooth(0.45, 0.8, t)) * 0.7);
    hands.once(0, () => hands.sound('swell'));
    hands.once(0.4, () => {
      hands.kick(x, y - 1, 1.6, 300);
      hands.sound('pop');
    });
    hands.once(1.1, () => hands.sound('purr'));
    hands.once(3.3, () => {
      hands.toss([4.4, 1.4, 6.4], 2);
      hands.sound('tick');
    });
    hands.once(4.95, () => {
      hands.kick(x, y - 1, 1.6, -420);
      hands.sound('splash');
    });
  },
  // In on its face while it stares
  film: (t) => ({
    near: 0.44 * smooth(0.6, 1.1, t) * (1 - smooth(2.1, 2.5, t)),
    up: 0.4,
  }),
  // Dangled in front of it
  pen(t, body, page) {
    const [x, y] = body.origin;
    const s = body.scale;
    // Until the paw has it
    const caught = smooth(2.8, 3.1, t);
    const [pawX, pawY, pawZ] = pawOf(body);
    return [
      mix(
        Math.min(x + s * (0.8 + 0.2 * Math.sin(t * 1.9 - 1.2)), page.half[0] - 2.4),
        x + pawX * s,
        caught,
      ),
      mix(
        y + s * (0.34 + 0.3 * Math.sin(t * 2.9)),
        y + (pawY * UP[1] + pawZ * TOWARD[1]) * s,
        caught,
      ),
      mix(2.6, body.origin[2] + (pawY * UP[2] + pawZ * TOWARD[2]) * s, caught),
    ];
  },
};

/**
 * Turns a head smartly to where it means to look, and holds it there for its face to settle. Its
 * pupils follow what it watches all the while.
 */
const glance = (body: Body, watched: number, dt: number) => {
  const ease = 1 - Math.exp(-dt * 16);
  body.gaze = mix(body.gaze, clamp(watched, -1, 1), 1 - Math.exp(-dt * 7));
  body.look = [mix(body.look[0], body.aim[0], ease), mix(body.look[1], body.aim[1], ease)];
};

/** The cat again, small and off to the side, once it has seen a spider. */
const catWatches: Join = (body, t, page, hands, lead) => {
  const { right, top, bottom } = roomOf(page);
  body.scale = page.upright ? 2.4 : 2.65;
  const x = right - body.scale * 0.95;
  const y = (top + bottom) / 2 + (page.upright ? 3.8 : 1.25);
  const long = ACTS.SPIDER.long;
  over(body, x, y, mix(-2.6, 1, above(t, 0.8, long - 0.7, long)));
  body.roll = 0;
  const [dx, dy] = [(lead.origin[0] - x) / body.scale, (lead.origin[1] - y) / body.scale];
  hands.each(0, 1.2, 5, () => (body.aim = [clamp(dx, -1, 1), clamp(dy * 1.2, -1, 1)]));
  glance(body, dx, hands.dt);
  const near = 1 - smooth(0.9, 1.7, Math.hypot(dx, dy));
  const paw = near * Math.max(Math.sin(t * 7), 0) ** 0.6;
  Object.assign(
    body,
    catPose({
      look: body.look,
      gaze: body.gaze,
      tail: Math.sin(t * 3.4),
      paw: [clamp(dx, -0.1, 0.7), clamp(dy, -0.8, 0.3)],
      raised: paw,
      crouch: near * 0.7,
    }),
  );
};

const spider: Act = {
  long: 6,
  done: 4.6,
  friend: 'CAT',
  join: catWatches,
  play(body, t, page, hands) {
    const [hx, hy] = body.heart;
    const { left, right, top, bottom } = roomOf(page);
    body.scale = page.upright ? 2.8 : 3.05;
    // Its feet stay on the puzzle, whichever way it turns
    const room = body.scale * 1.18;
    const [homeX, homeY] = [
      clamp(hx, left + room, right - room),
      clamp(hy, bottom + room, top - room),
    ];
    const { long } = spider;
    const up = above(t, 0.7, long - 0.8, long);
    if (t < 0.7) body.origin = [homeX, homeY, 0];
    // Round the page and home again: spiders run, stop dead, and run again
    const dashes = 3;
    const run = clamp((t - 1.1) / (long - 1.9), 0, 1) * dashes;
    const s = Math.min((Math.floor(run) + smooth(0.32, 1, run % 1)) / dashes, 1);
    const way = (k: number): [number, number] => {
      const turn = k * Math.PI * 2;
      const [middleX, middleY] = [left + room + 0.1, (top + bottom) / 2 - 0.55];
      const settle = smooth(0, 0.16, k) * (1 - smooth(0.84, 1, k));
      return [
        mix(homeX, middleX + Math.sin(turn + 0.4) * 0.2, settle),
        mix(homeY, middleY + Math.cos(turn + 0.4) * 1.1, settle),
      ];
    };
    const [x, y] = way(s);
    const [nextX, nextY] = way(Math.min(s + 0.012, 1));
    const [stepX, stepY] = [x - body.origin[0], y - body.origin[1]];
    body.walked += Math.hypot(stepX, stepY) / (body.scale * 0.75);
    if (s > 0 && s < 1) {
      const heading = Math.atan2(x - nextX, nextY - y);
      const turn = Math.atan2(Math.sin(heading - body.roll), Math.cos(heading - body.roll));
      body.roll += turn * (1 - Math.exp(-hands.dt * 4));
    }
    body.origin = [x, y, mix(-1.1, 0.05, up)];
    Object.assign(body, spiderPose({ strides: body.walked, stand: up }));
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

/** The whale comes up under the umbrella and blows, and lifts it by one side. */
const whaleBlows: Join = (body, t, page, _hands, lead) => {
  const { long } = ACTS.UMBRELLA;
  body.scale = page.upright ? 2.7 : 3.1;
  const up = above(t - 0.9, 0.9, long - 2.0, long - 1.1);
  const { left, right, top, bottom } = roomOf(page);
  const x = clamp(lead.origin[0] + 0.55 * body.scale, left + body.scale * 0.8, right - body.scale);
  const y = Math.max(top - 8.8, bottom + 0.6 + body.scale * 0.45);
  over(body, x, y + Math.sin(t * 2.2) * 0.12, mix(-2.4, 1.1, up));
  body.roll = 0.12 + 0.06 * Math.sin(t * 1.9);
  Object.assign(
    body,
    whalePose({
      yaw: 0.25 + 0.1 * Math.sin(t),
      bend: 0.3,
      beat: Math.sin(t * 4) * 0.35,
      arms: Math.sin(t * 3) * 0.4,
      roll: -0.25,
      blow: smooth(1.9, 2.2, t) * (1 - smooth(long - 2.2, long - 1.8, t)),
    }),
  );
  const since = Math.max(t - 2.15, 0);
  const hit =
    smooth(2.15, 2.35, t) *
    (1 - smooth(long - 2, long - 1.4, t)) *
    (1 + 0.45 * Math.exp(-since * 3) * Math.cos(since * 13));
  // Nothing rains on a fountain
  Object.assign(lead, sheltered(lead, smooth(1.7, 2.1, t)));
  lead.roll += 0.3 * hit;
  lead.origin[1] += 0.45 * hit;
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
    const x = clamp(hx, left + body.scale * 1.05, right - body.scale - 0.2);
    const y = clamp(hy, bottom + body.scale, top - body.scale * 1.15);
    const high = clamp(top - body.scale * 1.2, y - 1, y + 2);
    over(
      body,
      x + Math.sin(t * 1.4) * 0.45 * float,
      mix(y, high, float) + Math.sin(t * 2.7) * 0.14 * float,
      mix(-3, 0.9, above(t, 0.55, long - 0.75, long)) + float * 0.7,
    );
    body.roll = 0;
    Object.assign(
      body,
      umbrellaPose({
        open: Math.max(mix(open, 0.03, shut), 0.03),
        spin: t * 0.45 + 2.4 * smooth(0.6, 1.5, t),
        lean: Math.sin(t * 1.4 + 0.6) * 0.24 * float + 0.16,
        rain: smooth(1, 1.5, t) * (1 - smooth(long - 1.7, long - 1.2, t)),
      }),
    );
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
    body.scale = page.upright ? 3.2 : 3.5;
    const x = clamp(hx, left + body.scale * 0.95, right - body.scale * 0.95);
    const y = clamp(hy, bottom + body.scale * 1.26, top - body.scale * 1.1);
    const grown = above(t, 1.5, long - 1.1, long);
    const shake = Math.sin(t * 61) * 0.03 * smooth(0.2, 0.8, t) * (1 - smooth(2, 4.8, t));
    over(body, x + shake, y, mix(-2.4, 0.9, above(t, 0.9, long - 0.9, long)));
    body.roll = 0;
    const blow = smooth(1.45, 1.75, t) * (1 - smooth(long - 0.9, long - 0.5, t));
    Object.assign(
      body,
      volcanoPose({ grown: mix(0.15, 1, grown), blow, since: Math.max(t - 1.45, 0) }),
    );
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
