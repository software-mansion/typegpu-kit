// How one bust holds itself: a heavy head on a spring, quick eyes that hold on while it turns,
// blinks, and a face that eases from mood to mood. Knows nothing of the GPU

import { MOODS, type Act, type Mood, type MoodName } from './mood.ts';

/** What sets one member apart. */
export interface Temper {
  readonly name: string;
  /** Upper and lower lids' rest, in radians from the eye's middle, and the pupil's radius. */
  readonly lids: number;
  readonly lower: number;
  readonly pupilSize: number;
  /** How heavy the head is: 1 swings slowest. */
  readonly weight: number;
  /** The way it holds its head while it looks at you, in radians. */
  readonly rest: number;
  /** Whether it sleeps through everything, until the pointer is on it. */
  readonly aloof?: boolean;
  /** What it says when you come near. */
  readonly greeting: string;
  /** Which of `REACTIONS` it starts with. */
  readonly first: number;
}

/** How a bust is held this frame. */
export interface Pose {
  yaw: number;
  pitch: number;
  roll: number;
  /** The eyes' direction, in the head's axes. */
  readonly gaze: [number, number, number];
  readonly mood: Mood;
  /** How far the lids are shut by a blink, 0 to 1. */
  blink: number;
  /** How far the bust is out of its ring, 1 for all the way. */
  lean: number;
  /** The sunglasses' height over the nose, or none while it has none. */
  shades: number | undefined;
  /** The ring's highlight, 0 to 1. */
  ring: number;
}

/** A pose, with what its springs and clocks remember. */
export interface Body extends Pose {
  readonly temper: Temper;
  readonly phase: number;
  readonly speed: { yaw: number; pitch: number; lean: number };
  /** When it next blinks and flicks its eyes, and when it last blinked. */
  blinks: number;
  blinked: number;
  flicks: number;
  readonly flick: [number, number];
}

/** What a body is asked for this frame. */
export interface Aim {
  /** The way to what it watches, in head units from between its eyes. */
  readonly toward: readonly [number, number, number];
  /** The same for the eyes, which are quicker. */
  readonly eyes: readonly [number, number, number];
  /** Whether it is only facing the viewer, its head held its own way. */
  readonly resting: boolean;
  readonly asleep: boolean;
  /** What it is doing about a tap. */
  readonly doing: Act | undefined;
  readonly mood: MoodName;
  /** Which way it turns from a tap. */
  readonly side: number;
  readonly hovered: boolean;
  /** How far out of its ring it wants to be. */
  readonly lean: number;
}

/** The farthest a head turns and nods, in radians. */
const YAW = 0.68;
const PITCH = [-0.36, 0.38] as const;
/** The eyes' reach to each side, down and up. */
const EYES = { side: 0.48, down: 0.2, up: 0.34 };
/** How much of the way a head turns; the eyes go the rest. */
const SHARE = 0.6;
const BLINK = 0.2;
/** How a sleeper's head hangs. */
const NOD = 0.27;

export const clamp = (x: number, low: number, high: number) => Math.min(Math.max(x, low), high);

export const createBody = (temper: Temper, index: number): Body => ({
  temper,
  phase: index * 1.7,
  yaw: temper.rest,
  pitch: temper.aloof ? NOD : 0,
  roll: 0,
  gaze: [-Math.sin(temper.rest), 0, Math.cos(temper.rest)],
  mood: { ...(temper.aloof ? MOODS.asleep : MOODS.calm) },
  blink: 0,
  lean: 0,
  shades: undefined,
  ring: 0,
  speed: { yaw: 0, pitch: 0, lean: 0 },
  blinks: 0.6 + index * 0.37,
  blinked: -9,
  flicks: 0,
  flick: [0, 0],
});

/** Swings the head toward where it wants to be, and the bust in or out of its ring. */
function swing(m: Body, aim: Aim, time: number, dt: number) {
  const { temper, speed } = m;
  const { doing, asleep } = aim;
  const [dx, dy, dz] = aim.toward;
  const breath = Math.sin(time * 1.3 + m.phase);
  let yaw = clamp(Math.atan2(dx, dz) * SHARE * 1.1, -YAW, YAW) + (aim.resting ? temper.rest : 0);
  let pitch = clamp(-Math.atan2(dy, Math.hypot(dx, dz)) * SHARE, PITCH[0], PITCH[1]);
  if (asleep) pitch = NOD + 0.035 * breath;
  else if (doing?.turn) [yaw, pitch] = doing.turn;
  const stiff = 150 - 95 * temper.weight;
  const drag = 2 * Math.sqrt(stiff) * (0.66 - 0.16 * temper.weight);
  // Small steps keep the spring steady when a frame is long
  const steps = Math.max(1, Math.ceil(dt / 0.01));
  const h = dt / steps;
  for (let k = 0; k < steps; k++) {
    speed.yaw += (stiff * (yaw - m.yaw) - drag * speed.yaw) * h;
    speed.pitch += (stiff * (pitch - m.pitch) - drag * speed.pitch) * h;
    m.yaw += speed.yaw * h;
    m.pitch += speed.pitch * h;
    // Out slowly, so that its dots can be seen to divide
    speed.lean += (21 * (aim.lean - m.lean) - 7.4 * speed.lean) * h;
    m.lean += speed.lean * h;
  }
  const tilt = -0.1 * m.yaw - 0.03 * clamp(speed.yaw, -4, 4) + 0.02 * breath + (asleep ? 0.13 : 0);
  m.roll += (tilt - m.roll) * (1 - Math.exp(-(asleep ? 3 : 9) * dt));
}

/** Points the eyes, which get there before the head and stay there while it catches up. */
function look(m: Body, aim: Aim, dt: number) {
  const { gaze } = m;
  let [dx, dy, dz] = aim.eyes;
  if (aim.doing?.away) {
    dx = Math.sin(m.yaw + 0.25 * aim.side);
    dy = -0.2;
    dz = Math.cos(m.yaw);
  }
  const [cy, sy, cp, sp] = [Math.cos(m.yaw), Math.sin(m.yaw), Math.cos(m.pitch), Math.sin(m.pitch)];
  const length = Math.hypot(dx, dy, dz);
  const ex = (cy * dx - sy * dz) / length;
  const ey = (sp * sy * dx + cp * dy + sp * cy * dz) / length;
  const ez = (cp * sy * dx - sp * dy + cp * cy * dz) / length;
  const reach = Math.hypot(ex / EYES.side, ey / (ey > 0 ? EYES.up : EYES.down));
  const kept = 1 / Math.max(reach, ez > 0 ? 1 : 0.001);
  const snap = 1 - Math.exp(-48 * dt);
  gaze[0] += (ex * kept + m.flick[0] - gaze[0]) * snap;
  gaze[1] += (ey * kept + m.flick[1] - gaze[1]) * snap;
  gaze[2] = Math.sqrt(Math.max(1 - gaze[0] ** 2 - gaze[1] ** 2, 0.1));
}

/** Moves a body on by `dt` seconds. */
export function settle(m: Body, aim: Aim, time: number, dt: number, random: () => number) {
  const between = (low: number, high: number) => low + (high - low) * random();
  swing(m, aim, time, dt);
  if (time > m.flicks) {
    m.flicks = time + between(0.35, 1.4);
    m.flick[0] = between(-0.045, 0.045);
    m.flick[1] = between(-0.03, 0.03);
  }
  look(m, aim, dt);

  if (time > m.blinks) {
    m.blinked = time;
    m.blinks = time + (random() < 0.15 ? 0.3 : between(2, 6));
  }
  // Shut fast, open slower
  const shut = (time - m.blinked) / BLINK;
  const closing = Math.sin(Math.min(shut * 1.6, 1) * Math.PI * 0.5);
  m.blink = shut < 1 ? closing * Math.min((1 - shut) / 0.38, 1) : 0;

  const want = MOODS[aim.mood];
  const quick = aim.mood === 'sneezing' || aim.mood === 'startled';
  const ease = 1 - Math.exp(-(quick ? 26 : aim.asleep ? 3.5 : 9) * dt);
  for (const key of Object.keys(want) as (keyof Mood)[]) {
    m.mood[key] += (want[key] - m.mood[key]) * ease;
  }
  m.shades = aim.doing?.shades;
  m.ring += ((aim.hovered ? 1 : 0) - m.ring) * (1 - Math.exp(-11 * dt));
}
