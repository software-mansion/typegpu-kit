// The conversation: where its messages lie on the beach, and what happens when. No GPU here

import { d } from 'typegpu';
import { SLOPE, type Plan } from './beach.ts';
import { widthOf, write, type Stroke } from './glyphs.ts';
import { KIND, type Mark } from './strokes.ts';

/** What each day's thread says, with the line breaks for either shape of picture. */
const DAYS = [
  {
    asked: { wide: 'you never write.', tall: 'you never\nwrite.' },
    reply: { wide: 'i do.\nevery day.', tall: 'i do.\nevery\nday.' },
  },
  {
    asked: { wide: 'come home.', tall: 'come\nhome.' },
    reply: { wide: 'wait\nfor me.', tall: 'wait\nfor\nme.' },
  },
  {
    asked: { wide: 'i kept your room.', tall: 'i kept\nyour room.' },
    reply: { wide: 'i know.\ni know.', tall: 'i know.\ni know.' },
  },
  {
    asked: { wide: 'did you eat?', tall: 'did you\neat?' },
    reply: { wide: 'yes\nmum.', tall: 'yes\nmum.' },
  },
] as const;

/** Height of a small letter, in metres, the most it grows to on a tall picture, and distance between lines. */
const SMALL = { theirs: 0.062, mine: 0.105 };
const LARGEST = 1.35;
const LEADING = 2.28;
/** Metres of pad round a message, beside it and over and under it. */
const PADDING = { theirs: [0.055, 0.045], mine: [0.085, 0.06] } as const;
/** Metres from the still sea to the thread's top on a wide picture, that waves are given for. */
const FARTHEST = 1.1;
/** Metres from a pad to the picture's edge, which its tail and moat reach into. */
const EDGE = 0.135;
/** How far down a picture its header reaches, in shares of its height, or of its width if narrow. */
const HEADER = { stacked: 0.19, narrow: 0.245, beside: 0.1 };
/** Width over height under which messages break into more lines, and the header into two rows. */
const TALL = 0.85;
export const STACKED = 1.1;
/** How far a pad stands over the beach. */
const RAISED = 0.006;
/** Metres a second the finger runs, and metres it loses each time it lifts. */
const PEN = { theirs: 3.4, mine: 1.95, lift: 0.035 };

/** When each thing happens, in seconds from the start of a telling. */
const SCRIPT = {
  theirs: 0.2,
  /** One foot, then the other. */
  feet: [1.1, 1.4],
  mine: 1.5,
  /** Where the first telling starts, with everything before it in the sand and a wave on its way. */
  opening: 3.6,
  waves: [
    { at: 3.45, reach: 0.44 },
    { at: 7.1, reach: 0.7 },
    { at: 9.7, reach: 1.35 },
  ],
  crab: 11.5,
  /** The next question is written behind the crab's back. */
  end: 14,
};
/** The most that a story takes longer on a tall picture, whose waves run farther. */
const SLOWEST = 1.18;
/** Seconds a pad takes to be smoothed out. */
const SMOOTHING = 0.34;
/** Seconds without a touch until the story starts over, and the visitor's own waves. */
const PATIENCE = 9.6;
/** Seconds without a touch until a wave clears the visitor's beach for it. */
const CLEARING = 5;
/** Seconds that wave takes to sweep it clean. */
const SWEEPING = 1.8;
/** And until the crab comes for the shell it leaves. */
const PICKUP = 7;
const VISITOR = { every: 3.9, reaches: [0.17, 0.5, 0.9] };

interface Bubble {
  readonly middle: readonly [number, number];
  readonly half: readonly [number, number];
  readonly radius: number;
  readonly tail: -1 | 1;
  /** How far it is levelled, as a height gained per metre down the beach. */
  readonly lean: number;
}

interface Written extends Bubble {
  readonly strokes: readonly Stroke[];
  readonly small: number;
  /** Where its last full stop goes, which is a shell. */
  readonly stop: readonly [number, number];
}

/** Lays one message out against the left or right edge, with its pad's top at `top`. */
function layMessage(
  plan: Plan,
  message: string,
  side: 'theirs' | 'mine',
  top: number,
  scale: number,
): Written {
  const [padX, padY] = PADDING[side];
  const rows = message.split('\n').length;
  const room = 2 * (plan.halfWidthAt(top - 0.3) - EDGE);
  const most = SMALL[side] * (plan.aspect < TALL ? LARGEST : 1);
  const small = scale * Math.min(most, (room - 2 * padX) / widthOf(message));
  const width = widthOf(message) * small;
  // From the top of the tall letters to the foot of the hanging ones
  const height = (1.75 + 0.62 + (rows - 1) * LEADING) * small;
  const half = [width / 2 + padX, height / 2 + padY] as const;
  const y = top - half[1];
  const edge = Math.min(plan.halfWidthAt(top - 2 * half[1]) - EDGE, 0.98);
  const x = side === 'mine' ? edge - half[0] : half[0] - edge;
  const start = [x - width / 2, y + height / 2 - 1.75 * small] as const;
  const strokes = write(message, start, small, LEADING);
  const [stopX, stopY] = strokes.at(-1)!.points[0]!;
  return {
    middle: [x, y],
    half,
    radius: Math.min(0.1, half[1] * 0.8),
    tail: side === 'mine' ? 1 : -1,
    // A tall pad levelled as far would hold a pond at its top
    lean: SLOPE * Math.min(0.55, 0.23 / half[1]),
    strokes: side === 'mine' ? strokes.slice(0, -1) : strokes,
    small,
    stop: [stopX, stopY + 0.004],
  };
}

/** Both messages with their letters at `scale` of their full size. */
function layAt(plan: Plan, day: number, scale: number) {
  const shape = plan.aspect < TALL ? 'tall' : 'wide';
  const { asked: question, reply } = DAYS[day % DAYS.length]!;
  // The reply stands just over the reach of the still sea, and their question over it
  const near = plan.shore + 0.7;
  const measured = layMessage(plan, reply[shape], 'mine', near, scale);
  const top = plan.shore + 0.215 + measured.half[1] * 2;
  const asked = layMessage(plan, question[shape], 'theirs', near, scale);
  const over = top + (plan.aspect < STACKED ? 0.135 : 0.055) + asked.half[1] * 2;
  return {
    mine: layMessage(plan, reply[shape], 'mine', top, scale),
    theirs: layMessage(plan, question[shape], 'theirs', over, scale),
    over,
    /** How much farther than on a wide picture a wave runs to cover it all. */
    farther: Math.max(1, (over - plan.shore) / FARTHEST) ** 1.2,
  };
}

/** Where both messages of a day lie for a picture's shape, as large as fits under its header. */
export function layThread(plan: Plan, day: number) {
  const header =
    plan.aspect < STACKED ? Math.min(HEADER.stacked, HEADER.narrow * plan.aspect) : HEADER.beside;
  let scale = 1;
  let laid = layAt(plan, day, scale);
  while (plan.pictureAt(0, laid.over + 0.03)[1] < header && scale > 0.4) {
    scale -= 0.04;
    laid = layAt(plan, day, scale);
  }
  return laid;
}

export type Thread = ReturnType<typeof layThread>;

/** Writes strokes at a steady hand's pace, as the capsules each step adds. */
function pen(written: Written, side: 'theirs' | 'mine') {
  const radius = written.small * (side === 'mine' ? 0.098 : 0.125);
  const depth = side === 'mine' ? 0.0132 : 0.0092;
  // Larger letters take as long as small ones
  const stride = PEN[side] * (written.small / SMALL[side]);
  let stroke = 0;
  let point = 0;
  let along = 0;
  let rest = 0;
  return {
    /** Runs the finger on for `dt` seconds, and returns whether it has more to write. */
    run(dt: number, press: (mark: Mark) => void) {
      let left = stride * dt;
      while (left > 0 && stroke < written.strokes.length) {
        if (rest > 0) {
          const used = Math.min(rest, left);
          rest -= used;
          left -= used;
          continue;
        }
        const { points } = written.strokes[stroke]!;
        const [a, b] = [points[point]!, points[point + 1]!];
        const length = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1e-6;
        const to = Math.min(length, along + left);
        const at = (far: number) =>
          d.vec2f(a[0] + ((b[0] - a[0]) * far) / length, a[1] + ((b[1] - a[1]) * far) / length);
        press({
          a: at(along),
          b: at(to),
          radius,
          depth,
          level: RAISED + (written.middle[1] - a[1]) * written.lean,
          kind: KIND.groove,
          lean: 0,
          tail: 0,
        });
        left -= to - along;
        along = to;
        if (along >= length) {
          along = 0;
          point++;
          if (point + 1 >= points.length) {
            point = 0;
            stroke++;
            rest = PEN.lift;
          }
        }
      }
      return stroke < written.strokes.length;
    },
  };
}

const pad = (bubble: Bubble, grown: number): Mark => {
  const eased = 1 - (1 - grown) ** 3;
  const width = bubble.radius + (bubble.half[0] - bubble.radius) * eased;
  // Smoothed out from the side it is said from
  const x = bubble.middle[0] + bubble.tail * (bubble.half[0] - width);
  return {
    a: d.vec2f(x, bubble.middle[1]),
    b: d.vec2f(width, bubble.half[1]),
    radius: bubble.radius,
    // The groove round it comes once it is flat
    depth: grown === 1 ? 1 : 0,
    level: RAISED,
    kind: KIND.pad,
    lean: bubble.lean,
    tail: bubble.tail,
  };
};

/** A small bare foot, -1 for the left, facing up the beach: the question was read. */
function foot(at: readonly [number, number], size: number, side: number): Mark[] {
  const marks: Mark[] = [];
  const dent = (x: number, y: number, x2: number, y2: number, radius: number, depth: number) =>
    marks.push({
      a: d.vec2f(at[0] + side * (0.62 + x) * size, at[1] + (y + side * 0.28) * size),
      b: d.vec2f(at[0] + side * (0.62 + x2) * size, at[1] + (y2 + side * 0.28) * size),
      radius: radius * size,
      depth,
      level: 0,
      kind: KIND.dent,
      lean: 0,
      tail: 0,
    });
  dent(0.02, -0.95, 0, -0.8, 0.3, 0.0062);
  dent(0.12, -0.5, 0.1, 0.1, 0.22, 0.004);
  dent(-0.1, 0.35, 0.18, 0.28, 0.33, 0.0062);
  dent(-0.24, 0.92, -0.24, 0.98, 0.17, 0.006);
  dent(-0.02, 1.02, -0.02, 1.03, 0.115, 0.0052);
  dent(0.17, 0.96, 0.17, 0.97, 0.105, 0.005);
  dent(0.33, 0.85, 0.33, 0.86, 0.095, 0.0048);
  dent(0.46, 0.7, 0.46, 0.71, 0.085, 0.0045);
  return marks;
}

export interface Events {
  press(mark: Mark): void;
  /** Sends a wave that runs `reach` metres up from the still sea, the story's own or a visitor's. */
  wave(reach: number, told: boolean): void;
  /** The finger moved over the sand, for the sound of it. */
  scratch(speed: number): void;
  /** The reply is written, down to its full stop. */
  written(): void;
  crab(): void;
  /** A visitor took over from the story. */
  visit(): void;
  /** A telling began, the first or the next day's. */
  day(first: boolean): void;
}

/** Tells the story over and over, and steps aside for a visitor. */
export function createTeller(thread: () => Thread, events: Events) {
  let time = 0;
  let theirs: ReturnType<typeof pen> | undefined;
  let mine: ReturnType<typeof pen> | undefined;
  let idle = Infinity;
  let visitorNext = 0;
  let visitorWave = 0;

  const passed = (at: number, dt: number) => time - dt < at && time >= at;

  /** Runs on the messages being written. */
  const follow = (dt: number, silent: boolean) => {
    if (theirs && !theirs.run(dt, events.press)) theirs = undefined;
    if (mine) {
      if (!silent) events.scratch(1);
      if (!mine.run(dt, events.press)) {
        mine = undefined;
        events.written();
      }
    }
  };

  const tell = (dt: number, silent: boolean) => {
    const { theirs: asked, mine: said } = thread();
    for (const [bubble, at] of [
      [asked, SCRIPT.theirs],
      [said, SCRIPT.mine],
    ] as const) {
      // Silently, all of it lands in one frame, where only the finished pad belongs
      const grown = Math.min(1, (time - at) / SMOOTHING);
      if (time >= at && time - dt < at + SMOOTHING && (grown === 1 || !silent)) {
        events.press(pad(bubble, grown));
      }
    }
    if (passed(SCRIPT.theirs + SMOOTHING, dt)) theirs = pen(asked, 'theirs');
    if (passed(SCRIPT.mine + SMOOTHING, dt)) mine = pen(said, 'mine');
    follow(dt, silent);
    for (const [i, at] of SCRIPT.feet.entries()) {
      if (!passed(at, dt)) continue;
      const { middle, half } = asked;
      const size = 0.05;
      const spot = [middle[0] + half[0] + 0.15, middle[1] - half[1] + 0.085] as const;
      for (const mark of foot(spot, size, i * 2 - 1)) events.press(mark);
    }
  };

  const restart = () => {
    time = 0;
    theirs = mine = undefined;
  };

  return {
    /** A visitor touched the sand: the story waits. */
    touch() {
      const swept = idle >= CLEARING + SWEEPING && idle < PATIENCE;
      if (swept) {
        // Someone who plays on gets a thread to save
        restart();
        events.day(false);
      }
      if (swept || idle >= PATIENCE) {
        visitorNext = swept ? VISITOR.every : Math.min(2.2, visitorNext);
        visitorWave = 0;
        events.visit();
      }
      idle = 0;
    },

    /** Starts over on a smooth beach, with the first message written and the reply half done. */
    open() {
      restart();
      idle = Infinity;
      events.day(true);
      const dt = 1 / 60;
      while (time < SCRIPT.opening) {
        time += dt;
        tell(dt, true);
        for (const { at, reach } of SCRIPT.waves) if (passed(at, dt)) events.wave(reach, true);
      }
    },

    step(dt: number) {
      if (idle < PATIENCE) {
        // A thread begun is finished, for the visitor to save
        if (time <= SCRIPT.mine + SMOOTHING + dt) {
          time += dt;
          tell(dt, false);
        } else follow(dt, false);
        const before = idle;
        idle += dt;
        visitorNext -= dt;
        if (visitorNext <= 0 && idle < CLEARING - 1.5) {
          events.wave(VISITOR.reaches[visitorWave++ % VISITOR.reaches.length]!, false);
          visitorNext = VISITOR.every;
        }
        if (before < CLEARING && idle >= CLEARING) events.wave(SCRIPT.waves.at(-1)!.reach, true);
        if (before < PICKUP && idle >= PICKUP) events.crab();
        if (idle >= PATIENCE) {
          restart();
          events.day(false);
        }
        return;
      }
      time += dt;
      tell(dt, false);
      // Waves that run farther take longer to come and go
      const pace = Math.min(SLOWEST, Math.sqrt(thread().farther));
      const paced = (at: number) => SCRIPT.opening + (at - SCRIPT.opening) * pace;
      for (const { at, reach } of SCRIPT.waves) if (passed(paced(at), dt)) events.wave(reach, true);
      if (passed(paced(SCRIPT.crab), dt)) events.crab();
      if (time >= paced(SCRIPT.end)) {
        restart();
        events.day(false);
      }
      visitorNext = VISITOR.every;
    },
  };
}
