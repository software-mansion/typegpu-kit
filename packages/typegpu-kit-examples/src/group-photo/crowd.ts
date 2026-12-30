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

/** Moods in flight at once. The oldest has long passed everyone in sight when a new one needs its place. */
export const WAVES = 4;
/** Farthest from the middle a finger holds the photo, where a pixel is already a long way. */
const REACH = 0.93;
/** Seconds without a touch until the photo moves by itself again. */
const REST = 3;
/** The idle loop: a mood every so many seconds, and the order they come in. */
const EVERY = 4.2;
const FIRST = 0.9;
const ORDER: readonly Mood[] = ['yawn', 'laugh', 'gasp', 'love', 'sulk'];
/** Hyperbolic distance a second the photo drifts, and how fast a throw dies down, per second. */
const DRIFT = 0.34;
const DRAG = 2.1;

interface Wave {
  /** In the middle tile's own disk. */
  at: Point;
  age: number;
  mood: number;
}

const within = ([x, y]: Point, most: number): Point => {
  const far = Math.hypot(x, y);
  return far > most ? [(x / far) * most, (y / far) * most] : [x, y];
};

/** The photo's place in the endless crowd, the moods going round it, and what they look at. */
export function createCrowd(values: { drift: number }) {
  let place = START;
  let waves: Wave[] = [];
  /** The mood everyone was in before the oldest wave. */
  let before = 0;
  let time = 0;
  let touched = -REST;
  let next = FIRST;
  let turn = 0;
  let held: Point | undefined;
  /** A throw: where it was let go, and its speed there. */
  let thrown: { at: Point; speed: Point } | undefined;
  let speed: Point = [0, 0];
  let since = 0;
  let pointer: Point | undefined;
  let target: Point = [0.35, 0.25];
  const gaze = { x: 0.2, y: 0.5 };

  const move = (by: Isometry) => {
    place = moved(place, by, (turned) => {
      for (const wave of waves) wave.at = apply(turned, wave.at);
    });
  };

  const start = (mood: Mood, at: Point) => {
    if (waves.length === WAVES) before = waves.shift()!.mood;
    waves.push({ at: apply(place.view, middleAt(place, at)), age: 0, mood: MOODS.indexOf(mood) });
  };
  const following = () => ORDER[turn++ % ORDER.length]!;

  return {
    get place() {
      return place;
    },
    get before() {
      return before;
    },
    get mood() {
      return MOODS[waves.at(-1)?.mood ?? before]!;
    },
    /** Where everyone looks, on the disk. */
    gaze,
    /** Whether the photo runs by itself. */
    get idle() {
      return time - touched >= REST;
    },
    /** The waves, oldest first, with their sources on the screen's disk. */
    waves: () => {
      const back = inverse(place.view);
      return waves.map(({ at, age, mood }) => ({ at: apply(back, at), age, mood }));
    },

    /** Someone at `at` starts a mood, `mood` or the next one round. */
    tap(at: Point, mood?: Mood) {
      touched = time;
      thrown = undefined;
      if (Math.hypot(...at) < 0.985) start(mood ?? following(), at);
    },
    look(at: Point | undefined) {
      pointer = at && within(at, 0.97);
      if (at) touched = time;
    },
    grab(at: Point) {
      held = within(at, REACH);
      thrown = undefined;
      speed = [0, 0];
      since = time;
      touched = time;
    },
    /** Carries what was under the finger to `at`, along the hyperbolic line between them. */
    drag(at: Point) {
      if (!held) return;
      const to = within(at, REACH);
      move(carry(held, to));
      const dt = Math.max(time - since, 1 / 120);
      const fresh = Math.min(dt * 14, 1);
      const size = 1 - to[0] * to[0] - to[1] * to[1];
      // Hyperbolic speed, the same wherever the finger is
      const x = ((to[0] - held[0]) * 2) / size / dt;
      const y = ((to[1] - held[1]) * 2) / size / dt;
      speed = [speed[0] + (x - speed[0]) * fresh, speed[1] + (y - speed[1]) * fresh];
      held = to;
      since = time;
      touched = time;
    },
    release() {
      if (held && time - since < 0.1) thrown = { at: held, speed: within(speed, 7) };
      held = undefined;
      touched = time;
    },

    update(dt: number) {
      time += dt;
      for (const wave of waves) wave.age += dt;
      const idle = time - touched >= REST;
      if (thrown) {
        const step = within([thrown.speed[0] * dt * 0.5, thrown.speed[1] * dt * 0.5], 0.5);
        const there = translation(thrown.at);
        move(carry(thrown.at, apply(there, step)));
        const kept = Math.exp(-DRAG * dt);
        thrown.speed = [thrown.speed[0] * kept, thrown.speed[1] * kept];
        if (Math.hypot(...thrown.speed) < 0.05) thrown = undefined;
      } else if (idle && !held) {
        const heading = 2.6 + 0.55 * Math.sin(time * 0.31);
        // Quick at first, so the first second shows that there is no end to them
        const pace = values.drift * DRIFT * (1 + 2.2 * Math.exp(-time * 1.4)) * dt * 0.5;
        move(translation([Math.cos(heading) * pace, Math.sin(heading) * pace]));
      }

      if (time >= next && !held) {
        next = time + EVERY;
        if (idle) {
          const angle = 0.5 + turn * 2.4;
          const at = middleAt(place, [Math.cos(angle) * 0.42, Math.sin(angle) * 0.42]);
          start(following(), at);
          target = apply(translation(at), [0.02, 0.27]);
        }
      }
      // Whoever starts a mood is stared at first; then the bee wanders on
      const last = waves.at(-1);
      let goal: Point;
      if (pointer) goal = pointer;
      else if (last && last.age < 1.5) goal = target;
      else {
        const t = time * 0.9;
        goal = [0.62 * Math.sin(t * 1.1 + 0.6), 0.55 * Math.sin(t * 0.83 + 1.9)];
      }
      if (!pointer && last && last.age < 1.5) {
        // On their hair rather than on their nose
        target = apply(translation(apply(inverse(place.view), last.at)), [0.02, 0.27]);
      }
      const eased = clock.ease(dt, pointer ? 18 : 5);
      gaze.x += (goal[0] - gaze.x) * eased;
      gaze.y += (goal[1] - gaze.y) * eased;
    },
  };
}
