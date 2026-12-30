// How the busts behave: whom they watch, how their eyes, lids and heavy heads follow, and what
// they do when nobody is about. Knows nothing of the GPU

import type { Layout } from './layout.ts';
import { act, LANDED, MOODS, REACTIONS, SNEEZE_AT, type Mood, type MoodName, type Reaction } from './mood.ts';
import { cursorAt, DOUBT, LOOM, OUTBURST, ROUND, SHOWN, STARE, within } from './script.ts';

/** What sets one member apart. */
export interface Temper {
  readonly name: string;
  /** Upper and lower lids' rest, in radians from the eye's middle, and the pupil's radius. */
  readonly lids: number;
  readonly lower: number;
  readonly pupilSize: number;
  /** How heavy the head is: 1 swings slowest. */
  readonly weight: number;
  /** Whether it keeps its eyes on you whatever passes, until the pointer is on it. */
  readonly aloof?: boolean;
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
  /** What it has to say about what is going on, if anything. */
  says: string | undefined;
}

/** What a member looks at. */
type Focus = 'pointer' | 'viewer' | 'floor' | number;

interface Member extends Pose {
  readonly temper: Temper;
  readonly speed: { yaw: number; pitch: number; lean: number };
  focus: Focus;
  /** When it next looks elsewhere, blinks and flicks its eyes, and when it last blinked. */
  turns: number;
  blinks: number;
  blinked: number;
  flicks: number;
  readonly flick: [number, number];
  /** Seconds it is behind the pointer. */
  readonly lag: number;
  reaction: Reaction | undefined;
  reacted: number;
  side: number;
  reactions: number;
  /** A mood it was given, and until when. */
  given: MoodName | undefined;
  until: number;
  /** Until when it is wishing someone well. */
  blessed: number;
}

/** Something a scene shows or sounds. */
export interface Events {
  sneeze?(member: number): void;
  tap?(member: number, reaction: Reaction): void;
  land?(member: number): void;
  notice?(): void;
}

/** Head units from the wall to the plane the pointer moves in. */
const NEAR = 2.8;
/** The farthest a head turns and nods, in radians. */
const YAW = 0.68;
const PITCH = [-0.36, 0.38] as const;
/** The farthest aside anyone looks, as a slope: past it, pupils would leave the reader's sight. */
const ASIDE = 1.7;
/** The eyes' reach to each side, down and up. */
const EYES = { side: 0.48, down: 0.2, up: 0.34 };
/** How much of the way a head turns; the eyes go the rest. */
const SHARE = 0.6;
/** Seconds a pointer may rest before they lose interest, and before the wall runs its own. */
const BORED = 2.4;
const ALONE = 7;
const BLINK = 0.2;
/** Pointer samples kept, for members to lag behind it by. */
const TRAIL = 64;

const clamp = (x: number, low: number, high: number) => Math.min(Math.max(x, low), high);

export function createLife(tempers: readonly Temper[], events: Events, random = Math.random) {
  const between = (low: number, high: number) => low + (high - low) * random();
  const members: Member[] = tempers.map((temper, i) => ({
    temper,
    yaw: 0,
    pitch: 0,
    roll: 0,
    gaze: [0, 0, 1],
    mood: { ...MOODS.calm },
    blink: 0,
    lean: 0,
    shades: undefined,
    ring: 0,
    says: undefined,
    speed: { yaw: 0, pitch: 0, lean: 0 },
    focus: 'viewer',
    turns: 0,
    blinks: 0.6 + i * 0.37,
    blinked: -9,
    flicks: 0,
    flick: [0, 0],
    lag: 0.03 + 0.11 * ((i * 0.618) % 1),
    reaction: undefined,
    reacted: 0,
    side: 1,
    reactions: temper.first,
    given: undefined,
    until: 0,
    blessed: 0,
  }));

  let time = 0;
  /** The pointer in pixels, when it last moved, and whether it is a reader's. */
  const pointer = { x: 0, y: 0, moved: -99, held: false, real: false };
  const cursor = { x: 0, y: 0, shown: 0 };
  /** When this round of the script began, and how many there have been. */
  let began = 0;
  let round = 0;
  let burst = false;
  let hovered = -1;
  const trail = new Float32Array(TRAIL * 3).fill(-99);
  let head = 0;
  const seen = { x: 0, y: 0 };
  const wall = { x: 0, y: 0 };

  /** Where the pointer was `lag` seconds ago. */
  const lagged = (lag: number) => {
    let i = head;
    for (let k = 0; k < TRAIL; k++) {
      i = (head - k + TRAIL) % TRAIL;
      if (trail[i * 3 + 2]! <= time - lag) break;
    }
    seen.x = trail[i * 3]!;
    seen.y = trail[i * 3 + 1]!;
  };

  const react = (index: number, reaction?: Reaction) => {
    const m = members[index]!;
    if (m.reaction && time - m.reacted < 1) return;
    m.reaction = reaction ?? REACTIONS[m.reactions++ % REACTIONS.length]!;
    m.reacted = time;
    m.side = m.yaw > 0 ? -1 : 1;
    events.tap?.(index, m.reaction);
  };

  const give = (m: Member, mood: MoodName, seconds: number) => {
    m.given = mood;
    m.until = time + seconds;
  };

  /** Picks something else to look at, when nothing on the wall asks for it. */
  const wander = (m: Member, index: number, columns: number) => {
    const roll = random();
    m.turns = time + between(0.7, 2.3);
    if (roll < 0.62) {
      const [dx, dy] = [between(-1, 1) > 0 ? 1 : -1, random() < 0.3 ? 1 : 0];
      const column = (index % columns) + dx;
      const row = (Math.floor(index / columns) + dy) % Math.ceil(members.length / columns);
      const other = row * columns + clamp(column, 0, columns - 1);
      m.focus = other === index ? 'viewer' : other;
      const them = members[other];
      if (them && them !== m && them.focus === index) {
        // Caught staring: one of them has to look away
        give(m, 'doubt', 1.1);
        give(them, 'startled', 0.5);
        them.turns = time + 0.45;
      } else if (random() < 0.4) {
        give(m, random() < 0.6 ? 'doubt' : 'amused', between(0.8, 1.6));
      }
    } else if (roll < 0.76) {
      m.focus = 'viewer';
    } else {
      m.focus = 'floor';
    }
  };

  const update = (dt: number, layout: Layout, width: number, height: number) => {
    time += dt;
    const { spots, unit, columns } = layout;
    const idle = time - pointer.moved;
    const real = pointer.real && (pointer.held || idle < ALONE);
    if (!real && pointer.real) {
      pointer.real = false;
      began = time;
      burst = false;
    }

    // The wall's own cursor, and the member it picks on this round
    const stars = [5, 4, 7, 6];
    const star = stars[round % stars.length]!;
    let t = time - began;
    if (!real && t > ROUND) {
      began += ROUND;
      round++;
      t -= ROUND;
      burst = false;
    }
    const scripted = !real;
    if (scripted) {
      const at = spots[star]!;
      cursorAt(t, [(at.x + unit * 0.85) / width, (at.y + unit * 0.75) / height], wall);
      pointer.x = wall.x * width;
      pointer.y = wall.y * height;
      if (!burst && t > OUTBURST) {
        burst = true;
        react((star + 3) % members.length, round % 2 ? 'shades' : 'sneeze');
      }
    }
    cursor.x = pointer.x;
    cursor.y = pointer.y;
    cursor.shown = scripted && within(t, SHOWN) ? 1 : 0;

    head = (head + 1) % TRAIL;
    trail[head * 3] = pointer.x;
    trail[head * 3 + 1] = pointer.y;
    trail[head * 3 + 2] = time;

    const watched = scripted ? within(t, SHOWN) : idle < BORED || pointer.held;
    hovered = -1;
    if (real && watched) {
      spots.forEach((spot, i) => {
        if (Math.hypot(spot.x - pointer.x, spot.y - pointer.y) < unit * 1.32) hovered = i;
      });
    } else if (scripted && within(t, [2.6, 5.4])) {
      hovered = star;
    }
    const looming = scripted ? within(t, LOOM) : false;

    members.forEach((m, i) => {
      const { temper, speed, gaze } = m;
      const spot = spots[i]!;

      // Whom it watches
      const drawn = watched && (!temper.aloof || hovered === i);
      if (drawn) {
        if (m.focus !== 'pointer') {
          m.focus = 'pointer';
          if (random() < 0.6) m.blinks = Math.min(m.blinks, time + between(0.02, 0.25));
        }
        m.turns = time + between(0, 0.9);
      } else if (scripted && (t < SHOWN[0] || t > STARE)) {
        m.focus = 'viewer';
        m.turns = time + between(0, 0.6);
      } else if (temper.aloof && watched) {
        m.focus = 'viewer';
      } else if (time > m.turns) {
        wander(m, i, columns);
      }
      if (hovered >= 0 && hovered !== i && looming && within(t, [LOOM[0], LOOM[0] + 1.6])) {
        const near = Math.hypot(spots[hovered]!.x - spot.x, spots[hovered]!.y - spot.y) < unit * 4.2;
        if (near) give(m, 'startled', 0.4);
      }

      // The way there, in head units, from between the eyes
      let dx = 0;
      let dy = 0;
      let dz = 1;
      if (m.focus === 'pointer') {
        lagged(m.lag);
        dx = (seen.x - spot.x) / unit;
        dy = -(seen.y - spot.y) / unit - 0.3;
        dz = NEAR;
        if (looming && hovered === i) dx = dy = 0;
      } else if (m.focus === 'floor') {
        dx = 0.35 * m.side;
        dy = -0.6;
      } else if (typeof m.focus === 'number') {
        dx = (spots[m.focus]!.x - spot.x) / unit;
        dy = -(spots[m.focus]!.y - spot.y) / unit;
        dz = 0.9;
      }

      dx = clamp(dx, -ASIDE * dz, ASIDE * dz);

      // What it is doing about the last tap
      let doing = m.reaction && act(m.reaction, time - m.reacted, m.side);
      if (m.reaction) {
        const before = time - dt - m.reacted;
        const now = time - m.reacted;
        if (m.reaction === 'sneeze' && before < SNEEZE_AT && now >= SNEEZE_AT) {
          speed.pitch += 9;
          events.sneeze?.(i);
          members.forEach((other, j) => {
            if (other === m) return;
            const away = Math.hypot(spots[j]!.x - spot.x, spots[j]!.y - spot.y) / unit;
            give(other, away < 4.4 ? 'startled' : 'doubt', between(0.9, 1.6));
            other.focus = i;
            if (away < 4.4) other.blessed = time + 1.8;
            other.turns = time + between(1.1, 2);
            if (away < 4.4) other.speed.yaw += (spots[j]!.x > spot.x ? 1 : -1) * 3;
          });
        }
        if (m.reaction === 'shades' && before < LANDED && now >= LANDED) {
          speed.pitch += 3.2;
          events.land?.(i);
        }
        if (!doing) m.reaction = undefined;
      }
      m.shades = doing?.shades;
      m.says = doing?.says ?? (time < m.blessed ? 'bless you' : undefined);

      // The head swings after what it watches, on a spring as heavy as it is
      const flat = Math.hypot(dx, dz);
      const wantYaw = doing?.turn ? doing.turn[0] : clamp(Math.atan2(dx, dz) * SHARE * 1.1, -YAW, YAW);
      const wantPitch = doing?.turn
        ? doing.turn[1]
        : clamp(-Math.atan2(dy, flat) * SHARE, PITCH[0], PITCH[1]);
      const stiff = 150 - 95 * temper.weight;
      const drag = 2 * Math.sqrt(stiff) * (0.66 - 0.16 * temper.weight);
      // Small steps keep the spring steady when a frame is long
      const steps = Math.max(1, Math.ceil(dt / 0.01));
      for (let k = 0; k < steps; k++) {
        const h = dt / steps;
        speed.yaw += (stiff * (wantYaw - m.yaw) - drag * speed.yaw) * h;
        speed.pitch += (stiff * (wantPitch - m.pitch) - drag * speed.pitch) * h;
        m.yaw += speed.yaw * h;
        m.pitch += speed.pitch * h;
        const out = hovered === i ? (scripted ? (looming ? 1 : 0.12) : 0.62) : 0;
        speed.lean += (46 * (out - m.lean) - 10.5 * speed.lean) * h;
        m.lean += speed.lean * h;
      }
      const breath = Math.sin(time * 1.3 + i * 1.7);
      const tilt = -0.1 * m.yaw - 0.03 * clamp(speed.yaw, -4, 4) + 0.02 * breath;
      m.roll += (tilt - m.roll) * (1 - Math.exp(-9 * dt));

      // The eyes get there first, and hold on while the head catches up
      if (time > m.flicks) {
        m.flicks = time + between(0.35, 1.4);
        m.flick[0] = between(-0.045, 0.045);
        m.flick[1] = between(-0.03, 0.03);
      }
      if (doing?.away) {
        dx = Math.sin(m.yaw + 0.25 * m.side);
        dy = -0.2;
        dz = Math.cos(m.yaw);
      }
      const [cy, sy] = [Math.cos(m.yaw), Math.sin(m.yaw)];
      const [cp, sp] = [Math.cos(m.pitch), Math.sin(m.pitch)];
      const length = Math.hypot(dx, dy, dz);
      let ex = (cy * dx - sy * dz) / length;
      let ey = (sp * sy * dx + cp * dy + sp * cy * dz) / length;
      const ez = (cp * sy * dx - sp * dy + cp * cy * dz) / length;
      const { side, down, up } = EYES;
      const reach = Math.hypot(ex / side, ey / (ey > 0 ? up : down));
      const kept = 1 / Math.max(reach, ez > 0 ? 1 : 0.001);
      ex = ex * kept + m.flick[0];
      ey = ey * kept + m.flick[1];
      const snap = 1 - Math.exp(-34 * dt);
      gaze[0] += (ex - gaze[0]) * snap;
      gaze[1] += (ey - gaze[1]) * snap;
      gaze[2] = Math.sqrt(Math.max(1 - gaze[0] ** 2 - gaze[1] ** 2, 0.1));

      // Blinks
      if (time > m.blinks) {
        m.blinked = time;
        m.blinks = time + (random() < 0.15 ? 0.3 : between(2, 6));
      }
      const shut = (time - m.blinked) / BLINK;
      m.blink = shut < 1 ? Math.sin(Math.min(shut * 1.6, 1) * Math.PI * 0.5) * (shut < 0.62 ? 1 : (1 - shut) / 0.38) : 0;

      // The face
      if (time > m.until) m.given = undefined;
      const doubting = scripted && star === i && within(t, DOUBT);
      const name = doing?.mood ?? (doubting ? 'doubt' : m.given) ?? (hovered === i ? 'doubt' : 'calm');
      const want = MOODS[name];
      const ease = 1 - Math.exp(-(name === 'sneezing' || name === 'startled' ? 26 : 9) * dt);
      for (const key of Object.keys(want) as (keyof Mood)[]) {
        m.mood[key] += (want[key] - m.mood[key]) * ease;
      }
      m.ring += ((hovered === i ? 1 : 0) - m.ring) * (1 - Math.exp(-11 * dt));
    });
  };

  return {
    members: members as readonly (Pose & { readonly focus: Focus; readonly temper: Temper })[],
    cursor: cursor as { readonly x: number; readonly y: number; readonly shown: number },
    react,
    update,
    /** The member the pointer is on, or -1. */
    get hovered() {
      return hovered;
    },
    /** Whether a reader's pointer has their attention. */
    get attended() {
      return pointer.real && (pointer.held || time - pointer.moved < BORED);
    },
    /** How many have their eyes on the pointer. */
    get watching() {
      return members.filter(({ focus }) => focus === 'pointer').length;
    },
    /** The pointer moved, in pixels. */
    point(x: number, y: number) {
      if (!pointer.real) events.notice?.();
      pointer.x = x;
      pointer.y = y;
      pointer.moved = time;
      pointer.real = true;
    },
    hold(held: boolean) {
      pointer.held = held;
      pointer.moved = time;
    },
    /** The pointer is gone: they give it a moment, then turn to each other. */
    leave() {
      pointer.held = false;
      pointer.moved = Math.min(pointer.moved, time - BORED + 0.6);
    },
  };
}
