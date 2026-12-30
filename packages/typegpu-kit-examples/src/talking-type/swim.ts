import { d, type TgpuUniform } from 'typegpu';
import { DRAGON, HAND, JELLYFISH, WHALE, type Stance } from './creatures.ts';
import type { Chat } from './chat.ts';
import type { Pose } from './flock.ts';
import { ANSWER } from './things.ts';

/** How a kind is built, and where it goes on the page. */
interface Build {
  /** Its half extent for bumping, how much of the page it keeps clear, and its head, in em. */
  readonly reach: readonly [number, number];
  readonly keeps: number;
  readonly head: readonly [number, number];
  /** The units of an em on a wide page and a narrow one. */
  readonly em: readonly [number, number];
  /** How far below the top of the answer it gathers, in units, and how small, on either page. */
  readonly start: readonly [number, number];
  readonly snug: readonly [number, number];
  /** How far down the page it roams, as a share of it. */
  readonly level: number;
  /** Whether it is long, and so turns round to swim the other way. */
  readonly long: boolean;
}

const JELLY: Build = {
  reach: [14, 14],
  keeps: 14,
  head: [0, -12],
  em: [20, 11.8],
  start: [240, 272],
  snug: [0.72, 0.87],
  level: 0.55,
  long: false,
};
/** The builds by kind, in the order of `creatures.ts`. */
const BUILDS: readonly Build[] = [
  JELLY,
  {
    reach: [17, 7],
    keeps: 18,
    head: [15, 0],
    em: [20, 10.3],
    start: [318, 318],
    snug: [0.87, 0.87],
    level: 0.57,
    long: true,
  },
  {
    reach: [9, 13],
    keeps: 10,
    head: [0, -8],
    em: [20, 13.6],
    start: [238, 262],
    snug: [0.77, 0.87],
    level: 0.53,
    long: false,
  },
  {
    reach: [20, 9],
    keeps: 25,
    head: [18, -1],
    em: [20, 9.6],
    start: [318, 318],
    snug: [0.87, 0.87],
    level: 0.57,
    long: true,
  },
];
/** Seconds of a jellyfish's beat, and the part of it that contracts. */
const BEAT = 2.1;
const CLOSING = 0.24;
/** How the creature is pulled to where it goes, and the fastest it goes, in units and seconds. */
const EAGER = 5.5;
const FASTEST = 620;
/** How hard it pushes what it bumps. */
const PUSH = 13000;

/** How far a long creature turns its face to the reader, in radians. */
const SIDELONG = 0.32;

const smooth = (from: number, to: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - from) / (to - from)));
  return t * t * (3 - 2 * t);
};
const clamp = (x: number, most: number) => Math.min(most, Math.max(-most, x));

/** An eye that closes and opens, `t` seconds after it began. */
const wink = (t: number) => smooth(0, 0.09, t) * (1 - smooth(0.2, 0.34, t));

/** Seconds: of this frame, since the letters let go, and since they were called back, or until. */
export interface Times {
  readonly dt: number;
  readonly out: number;
  readonly back: number;
}

/** Where the pointer leads the creature, in pixels, or nowhere. */
export interface Lead {
  at: [number, number] | undefined;
  /** Whether it holds still under a stroke that parts its letters. */
  still: boolean;
}

/** Moves the creature about the page: after the pointer, or on its own way round. */
export function createSwim(
  chat: Chat,
  stance: TgpuUniform<typeof Stance>,
  pose: TgpuUniform<typeof Pose>,
) {
  const at: [number, number] = [0, 0];
  /** The middle of its grid, which a hand turns about its wrist. */
  const middle: [number, number] = [0, 0];
  const going: [number, number] = [0, 0];
  let lean = 0;
  let kind = JELLYFISH!;
  let build = JELLY;
  let facing = 1;
  let yaw = 0;
  let angle = 0;
  let stroke = 0;
  let pulse = 0;
  let time = 0;
  let em = 1;
  /** When it last answered a tap. */
  let replied = -Infinity;

  return {
    get at(): readonly [number, number] {
      return at;
    },
    get going(): readonly [number, number] {
      return going;
    },
    /** Whether it is turning round, seen from its end. */
    get turning() {
      return build.long && Math.abs(Math.cos(yaw)) < 0.85;
    },
    /** Whether a point of the page, in pixels, is on the creature. */
    holds(x: number, y: number) {
      const { reach } = build;
      const [dx, dy] = [x - middle[0], y - middle[1]];
      const along = Math.cos(angle) * dx + Math.sin(angle) * dy;
      const over = Math.cos(angle) * dy - Math.sin(angle) * dx;
      return Math.hypot(along / (reach[0] * em), over / (reach[1] * em)) < 1.1;
    },

    /** Keeps its place on a page that was `width` by `height`. */
    refit(width: number, height: number, to: { readonly width: number; readonly height: number }) {
      at[0] *= to.width / width;
      at[1] *= to.height / height;
    },

    /** Waits over the answer's bubble as a creature of `next` kind. */
    wait(next: number) {
      kind = next;
      build = BUILDS[next]!;
      facing = 1;
      const card = chat.things[ANSWER]!;
      at[0] = card.goal[0];
      at[1] = card.goal[1] - card.half[1] + build.start[chat.wide ? 0 : 1] * chat.unit;
      going[0] = going[1] = lean = 0;
      middle[0] = at[0];
      middle[1] = at[1];
      angle = 0;
      yaw = kind === JELLYFISH ? 0.3 : kind === HAND ? 0 : -SIDELONG;
      pulse = 0;
      replied = -Infinity;
      stroke = kind === HAND ? 0 : 1.2;
    },

    /** Seconds since a dragon began to breathe fire, below 0 for one that doesn't. */
    get breath() {
      return kind === DRAGON && time - replied < 3 ? time - replied - 0.1 : -1;
    },
    /** 1 when it faces right, -1 when it faces left. */
    get facing() {
      return facing;
    },

    /** Answers a tap at `from`: a pulse away from it, a wink, a high five or a breath of fire. */
    reply(from: readonly [number, number]) {
      replied = time;
      // Fire throws a dragon back
      if (kind === DRAGON) going[0] -= facing * 300 * chat.unit;
      if (kind !== JELLYFISH) return;
      pulse = Math.ceil(pulse);
      const way = [at[0] - from[0], at[1] - from[1] - 6 * em] as const;
      const long = Math.max(Math.hypot(...way), 1);
      for (const n of [0, 1] as const) going[n] += (way[n]! / long) * 430 * chat.unit;
    },

    /** Steps the time by `dt` seconds. Returns how hard it bumped anything. */
    update(times: Times, size: readonly [number, number], lead: Lead, pace: number) {
      const { dt, out, back } = times;
      const { unit } = chat;
      const [width, height] = size;
      const page = chat.wide ? 0 : 1;
      // It gathers a little small, holds that pose, and then grows
      const snug = build.snug[page];
      em = build.em[page] * unit * (snug + (1 - snug) * smooth(2.9, 4.5, out));
      time += dt;
      const since = time - replied;
      const five = smooth(0, 0.09, since) * (1 - smooth(0.12, 0.6, since));
      if (kind === HAND) em *= 1 + 0.17 * five;
      let beat = 0;

      const free = smooth(2.7, 3.9, out) * (1 - smooth(0, 0.5, back));
      const goal: [number, number] = [at[0], at[1]];
      if (lead.at && !lead.still) {
        // It turns once the pointer is well behind it
        const behind = (lead.at[0] - at[0]) * facing;
        if (build.long && time - replied > 1.6 && behind < -6 * em) facing = -facing;
        goal[0] = lead.at[0] - build.head[0] * em * facing;
        goal[1] = lead.at[1] - build.head[1] * em;
      } else if (!lead.still) {
        // On its own it goes up to the question first, and then round the page
        const turn = (out - 3) * 0.62 * pace;
        const roam = [
          width * (width > height ? (build.long ? 0.13 : 0.2) : 0.1),
          height * 0.105,
        ] as const;
        goal[0] = width / 2 + Math.sin(turn + 0.5) * roam[0];
        goal[1] = height * build.level - Math.cos(turn * 1.3) * roam[1];
      }

      // It stays on the page
      const [half, low] = [width * 0.5, height * 0.5];
      goal[0] = half + clamp(goal[0] - half, Math.max(half - build.keeps * em, 0));
      goal[1] = low + clamp(goal[1] - low, Math.max(low - build.reach[1] * em * 0.7, 0));

      let thrust = 1;
      if (kind === JELLYFISH) {
        // Its letters gather into a closed bell, which opens in one long first breath
        pulse += (dt / BEAT) * pace * free;
        const phase = pulse % 1;
        thrust = 0.45 + 2.1 * smooth(0, CLOSING * 0.6, phase) * (1 - smooth(CLOSING, 0.75, phase));
      }
      const steps = Math.max(1, Math.ceil(dt / 0.009));
      const h = dt / steps;
      for (let k = 0; k < steps; k++) {
        for (const n of [0, 1] as const) {
          going[n] += ((goal[n] - at[n]) * EAGER * thrust * free - going[n] * 2.6) * h;
          at[n] += going[n] * h;
        }
        const speed = Math.hypot(...going) / (FASTEST * unit);
        if (speed > 1) for (const n of [0, 1] as const) going[n] /= speed;
      }

      const [vx, vy] = [going[0] / unit, going[1] / unit];
      const thrown = time - replied < 1.6;
      if (build.long && !lead.at && !thrown && Math.abs(vx) > 26) facing = Math.sign(vx);
      const speed = Math.hypot(vx, vy);
      let toYaw = yaw;
      let toAngle = 0;
      if (kind === JELLYFISH) {
        toYaw = yaw + dt * 0.35;
        yaw = toYaw;
        toAngle = clamp(vx * 0.0022, 0.55) + Math.sin(time * 0.7) * 0.05;
        stroke += dt;
      } else if (kind === HAND) {
        toYaw = clamp(vx * 0.003, 0.6);
        stroke += dt * 5.6 * pace;
        // It waves, once its letters have gathered
        toAngle = clamp(vx * 0.0012, 0.3) + Math.sin(stroke) * 0.62 * smooth(2.1, 2.9, out);
      } else {
        toYaw = facing > 0 ? -SIDELONG : Math.PI + SIDELONG;
        toAngle = clamp((vy / Math.max(speed, 90)) * 0.55, 0.45) * facing;
        stroke += dt * (kind === WHALE ? 2 + speed * 0.008 : 3.4 + speed * 0.008) * pace;
      }
      yaw += (toYaw - yaw) * (1 - Math.exp(-dt * (build.long ? 4.5 : 3.2)));
      angle += (toAngle - angle) * (1 - Math.exp(-dt * 3));
      lean += (clamp(-going[0] / (em * 22), 0.5) - lean) * (1 - Math.exp(-dt * 2.2));

      if (kind === JELLYFISH) {
        const phase = pulse % 1;
        beat = smooth(0, CLOSING, phase) * (1 - smooth(CLOSING + 0.08, 0.95, phase));
        const first = 1 - smooth(2.05, 2.7, out);
        beat = Math.max(beat, first * 0.95);
      } else if (kind === WHALE) {
        // It blinks
        const lazy = (time / 3.4) % 1;
        beat = Math.max(
          smooth(0.93, 0.955, lazy) * (1 - smooth(0.97, 1, lazy)),
          wink(since),
          wink(since - 0.55),
        );
      } else if (kind === DRAGON) {
        // Its jaw is open while it breathes fire
        const wide = smooth(0, 0.12, since) * (1 - smooth(0.9, 1.4, since));
        beat = Math.max(0.5 + 0.5 * Math.sin(time * 1.7), wide * 1.5);
      } else if (kind === HAND) {
        beat = 0.7 * (1 - smooth(1.9, 2.6, out)) - 0.12 * five;
      }
      stance.write({
        kind,
        time,
        yaw,
        pitch: kind === JELLYFISH ? -0.24 : kind === WHALE ? 0.24 : kind === DRAGON ? 0.18 : 0.05,
        beat,
        stroke,
        lean,
      });
      // The hand turns about its wrist, below its middle
      const wrist = kind === HAND ? 9 * em : 0;
      middle[0] = at[0] + Math.sin(angle) * wrist;
      middle[1] = at[1] + (1 - Math.cos(angle)) * wrist;
      pose.write({
        at: d.vec2f(...middle),
        going: d.vec2f(...going),
        turn: d.vec2f(Math.cos(angle), Math.sin(angle)),
        angle,
        em,
      });

      if (out < 2.4 || back > 0 || dt === 0) return 0;
      let bumped = 0;
      chat.things.forEach((body, i) => {
        if (i === ANSWER || body.give === 0 || body.shown < 0.3) return;
        const x = body.rest[0] + body.off[0] - middle[0];
        const y = body.rest[1] + body.off[1] - middle[1];
        // The body's nearest point to the creature, which is an oval
        const near = [
          Math.sign(x) * Math.max(0, Math.abs(x) - body.half[0]),
          Math.sign(y) * Math.max(0, Math.abs(y) - body.half[1]),
        ] as const;
        const depth =
          1 - Math.hypot(near[0] / (build.reach[0] * em), near[1] / (build.reach[1] * em));
        if (depth <= 0) return;
        const long = Math.max(Math.hypot(x, y), 1);
        const way = [(x / long) * 0.5, Math.sign(y) * 0.9] as const;
        const hard = PUSH * Math.min(depth, 0.6) * body.give * unit * dt * smooth(2.4, 3.2, out);
        body.pace[0] += way[0] * hard;
        body.pace[1] += way[1] * hard;
        const lever = clamp((middle[0] - body.rest[0]) / body.half[0], 1);
        body.spin += (-way[1] * lever * hard * 0.9) / Math.max(body.half[0], 60 * unit);
        bumped = Math.max(bumped, depth);
      });
      return bumped;
    },
  };
}
