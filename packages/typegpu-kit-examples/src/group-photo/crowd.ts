import { clock } from '@typegpu/kit';
import {
  apply,
  carry,
  inverse,
  middleAt,
  moved,
  START,
  translation,
  type Isometry,
  type Point,
} from './disk.ts';
import { MOODS, type Mood } from './moods.ts';
import { WAVES } from './photo.ts';

/** Farthest from the middle a finger holds the photo, where a pixel is already a long way. */
const REACH = 0.93;
/** Seconds without a touch until the photo moves by itself again. */
const REST = 3;
/** The idle loop: a mood every so many seconds, and the order they come in. */
const EVERY = 4.2;
const ORDER: readonly Mood[] = ['yawn', 'laugh', 'love', 'gasp'];
/** Seconds into the first yawn that the scene opens. */
const OPENING = 0.65;
/** Seconds until the second mood, sooner than the rest, to show how one overruns another. */
const SECOND = 2.6;
/** Seconds into a mood that the photo lunges on to new faces, for how long and how much faster. */
const LUNGE = { after: 2.1, lasts: 1.2, faster: 3.2 };
/** Hyperbolic distance after which a mood has passed everyone in sight. */
const PASSED = 11;
/** Seconds the bee hops for when a mood starts, and how high. */
const HOP = { lasts: 0.32, high: 0.09 };
/** How far above the pointer the bee hovers, so that neither hides a face. */
const ABOVE = 0.19;
/** Hyperbolic distance a second the photo drifts, and how fast a throw dies down, per second. */
const DRIFT = 0.34;
const DRAG = 2.1;

interface Wave {
  /** In the middle tile's own disk. */
  at: Point;
  age: number;
  readonly speed: number;
  readonly mood: number;
}

const within = ([x, y]: Point, most: number): Point => {
  const far = Math.hypot(x, y);
  return far > most ? [(x / far) * most, (y / far) * most] : [x, y];
};

/** The photo's place in the endless crowd, the moods going round it, and what they look at. */
export function createCrowd(values: { readonly drift: number; readonly contagion: number }) {
  let place = START;
  let waves: Wave[] = [];
  let time = 0;
  let touched = -REST - 1;
  let next = SECOND;
  /** The last frame's length in seconds. */
  let frame = 1 / 60;
  let turn = 0;
  let held: Point | undefined;
  /** A throw: where it was let go, and its speed there. */
  let thrown: { at: Point; speed: Point } | undefined;
  let speed: Point = [0, 0];
  /** How far the hand went since the last frame, as a hyperbolic distance each way. */
  let gone: Point = [0, 0];
  let pointer: Point | undefined;
  const gaze = { x: 0.06, y: 0.34 };

  const move = (by: Isometry) => {
    place = moved(place, by, (turned) => {
      for (const wave of waves) wave.at = apply(turned, wave.at);
    });
  };

  const start = (mood: Mood, at: Point) => {
    if (waves.length === WAVES) waves.shift();
    waves.push({
      at: apply(place.view, middleAt(place, at)),
      age: 0,
      speed: values.contagion,
      mood: MOODS.indexOf(mood),
    });
  };
  /** Eases the hand's speed toward how far it went in `dt` seconds, if it moved. */
  const sample = (dt: number) => {
    if (dt <= 0) return;
    const fresh = clock.ease(dt, 18);
    speed = [
      speed[0] + (gone[0] / dt - speed[0]) * fresh,
      speed[1] + (gone[1] / dt - speed[1]) * fresh,
    ];
    gone = [0, 0];
  };
  const following = () => ORDER[turn++ % ORDER.length]!;

  /** Someone in sight starts the next mood by themselves. */
  const begin = () => {
    const angle = 0.5 + turn * 2.4;
    start(following(), [Math.cos(angle) * 0.42, Math.sin(angle) * 0.42]);
  };
  // The face in the middle opens with a yawn, for all to see
  start(following(), [0, 0]);
  waves[0]!.age = OPENING;

  return {
    get place() {
      return place;
    },
    /** The mood going round. */
    get mood(): Mood {
      const last = waves.at(-1);
      return last && last.age * last.speed < PASSED ? MOODS[last.mood]! : 'calm';
    },
    /** Where everyone looks, on the disk. */
    gaze,
    /** How high the bee is in the hop it does as a mood starts. */
    get hop() {
      const into = (waves.at(-1)?.age ?? HOP.lasts) / HOP.lasts;
      return into < 1 ? HOP.high * Math.sin(into * Math.PI) : 0;
    },
    /** The waves, oldest first, with their sources on the screen's disk. */
    waves: () => {
      const back = inverse(place.view);
      return waves.map((wave) => ({ ...wave, at: apply(back, wave.at) }));
    },

    /** Someone at `at` starts a mood, `mood` or the next one round. Returns it, if they're there. */
    tap(at: Point, mood?: Mood) {
      // A tap ends as a drag does, and the little it moved is no throw
      thrown = undefined;
      held = undefined;
      if (Math.hypot(...at) > 0.985) return undefined;
      touched = time;
      const started = mood ?? following();
      start(started, at);
      return started;
    },
    look(at: Point | undefined) {
      pointer = at && within([at[0], at[1] + ABOVE], 0.97);
      if (at) touched = time;
    },
    grab(at: Point) {
      if (Math.hypot(...at) > 1) return;
      held = within(at, REACH);
      thrown = undefined;
      speed = [0, 0];
      gone = [0, 0];
      touched = time;
    },
    /** Carries what was under the finger to `at`, along the hyperbolic line between them. */
    drag(at: Point) {
      if (!held) return;
      const to = within(at, REACH);
      move(carry(held, to));
      const size = 1 - to[0] * to[0] - to[1] * to[1];
      gone = [gone[0] + ((to[0] - held[0]) * 2) / size, gone[1] + ((to[1] - held[1]) * 2) / size];
      held = to;
      touched = time;
    },
    release() {
      // What the hand did since the last frame, too
      if (Math.hypot(...gone) > 0) sample(frame);
      if (held && Math.hypot(...speed) > 0.1) thrown = { at: held, speed: within(speed, 7) };
      held = undefined;
      touched = time;
    },

    update(dt: number) {
      time += dt;
      if (dt > 0) frame = dt;
      for (const wave of waves) wave.age += dt;
      if (held) {
        touched = time;
        sample(dt);
      }
      const rested = time - touched - REST;
      const idle = rested >= 0;
      const last = waves.at(-1);
      if (thrown) {
        const step = within([thrown.speed[0] * dt * 0.5, thrown.speed[1] * dt * 0.5], 0.5);
        const there = translation(thrown.at);
        move(carry(thrown.at, apply(there, step)));
        const kept = Math.exp(-DRAG * dt);
        thrown.speed = [thrown.speed[0] * kept, thrown.speed[1] * kept];
        if (Math.hypot(...thrown.speed) < 0.05) thrown = undefined;
      } else if (idle) {
        const heading = 2.6 + 0.55 * Math.sin(time * 0.31);
        const into = last ? (last.age - LUNGE.after) / LUNGE.lasts : 0;
        const lunge = into > 0 && into < 1 ? LUNGE.faster * Math.sin(into * Math.PI) ** 2 : 0;
        const pace = values.drift * DRIFT * (1 + lunge) * Math.min(rested, 1) * dt * 0.5;
        move(translation([Math.cos(heading) * pace, Math.sin(heading) * pace]));
      }

      if (!idle) next = touched + REST + 0.8;
      else if (time >= next) {
        next = time + EVERY;
        begin();
      }
      // Whoever starts a mood is stared at first; then the bee wanders on
      const newest = waves.at(-1);
      let goal: Point;
      if (pointer && !idle) goal = pointer;
      else if (newest && newest.age < 1.5) {
        // On their hair rather than on their nose
        goal = apply(translation(apply(inverse(place.view), newest.at)), [0.02, 0.27]);
      } else {
        const t = time * 0.9;
        goal = [0.62 * Math.sin(t * 1.1 + 0.6), 0.55 * Math.sin(t * 0.83 + 1.9)];
      }
      const eased = clock.ease(dt, pointer && !idle ? 18 : 5);
      gaze.x += (goal[0] - gaze.x) * eased;
      gaze.y += (goal[1] - gaze.y) * eased;
    },
  };
}
