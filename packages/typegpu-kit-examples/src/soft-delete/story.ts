import type { cameras } from '@typegpu/kit';
import type { Desk } from './desk.ts';
import { COWARD, HEAVY, HERO, MIDST } from './files.ts';
import type { Hands } from './hands.ts';
import { BOTTOM, BUTTON_Y, BUTTONS, cellAt, WINDOW, type ButtonName } from './layout.ts';

type Vec3 = readonly [number, number, number];

/** Where a shot looks, from how far, and by how much it is turned. */
interface Shot {
  /** A place, or a step from the file it follows. */
  readonly target: Vec3;
  readonly file?: number;
  readonly distance: number;
  readonly yaw: number;
  readonly pitch: number;
  /** How far a tall picture looks to the left, where the window is. */
  readonly aside?: number;
  /** Width over height that a tall picture shows of it. */
  readonly tall?: number;
}

/** The window and the bin under it, seen a little from the side in a tall picture. */
const HOME: Shot = {
  target: [0.2, 30.85, 8],
  distance: 28.4,
  yaw: 0,
  pitch: 0.18,
  aside: 7,
  tall: 0.78,
};
const SNAP: Shot = { file: HERO, target: [0.5, 1.1, 0], distance: 15.5, yaw: 0.05, pitch: 0.04 };
const PLUMMET: Shot = { file: HEAVY, target: [0.8, 1.9, 0], distance: 15, yaw: 0.3, pitch: 0.24 };
const WIDE: Shot = {
  target: [0, 32, 0],
  distance: 50,
  yaw: -0.06,
  pitch: -0.12,
  aside: 6.2,
  tall: 0.62,
};
const DRIFT: Shot = {
  target: [1.5, 23.5, -14],
  distance: 62,
  yaw: 0.02,
  pitch: -0.05,
  aside: 5.2,
  tall: 0.62,
};
/** Among the crowd, by a file in the middle of it. */
const FLOCK: Shot = { file: MIDST, target: [1.5, 1.5, 0], distance: 17, yaw: 0.12, pitch: 0.06 };
const LEDGE: Shot = { target: [1.9, 32.1, 9], distance: 11.5, yaw: -0.42, pitch: 0.42, aside: 2.8 };
const PLUNGE: Shot = { file: COWARD, target: [0.3, 2, 0], distance: 14.5, yaw: -0.1, pitch: 0.1 };
const LANDING: Shot = {
  target: [6, 14, -26],
  distance: 58,
  yaw: 0.08,
  pitch: 0.06,
  aside: 5.2,
  tall: 0.62,
};

/** Each shot, when the camera starts for it, and how quickly it gets there. */
const SHOTS: readonly (readonly [at: number, shot: Shot, rate: number])[] = [
  [0, HOME, 3.6],
  [0.36, SNAP, 4],
  [2.4, HOME, 3.6],
  [3.25, PLUMMET, 6],
  [5.85, HOME, 5.5],
  [8, WIDE, 1.25],
  [10.5, DRIFT, 0.9],
  [13.4, FLOCK, 2.6],
  [15.6, LEDGE, 2.8],
  [18.8, PLUNGE, 3.4],
  [24.2, LANDING, 1.6],
  [25.7, HOME, 3],
];
const END = 30.4;
/** When the show goes on after a person leaves: it puts back what is out. */
const AGAIN = 26.3;
/** Seconds a person's own crowd is seen from below before the view sinks with it. */
const CROWD = 4;
/** When the show waits for the heavy one to hit the ground, how long it lies there, and the longest wait. */
const IMPACT = { at: 5.6, lies: 1, most: 2.5 };

const button = (name: ButtonName): readonly [number, number] => [
  WINDOW.x + (BUTTONS[name][0] + BUTTONS[name][1]) / 2 + 0.3,
  WINDOW.y + BUTTON_Y - 0.1,
];
const [HERO_X, HERO_Y] = cellAt(HERO);
const [BIG_X, BIG_Y] = cellAt(HEAVY);
const [SHY_X, SHY_Y] = cellAt(COWARD);

/** When it pinches the coward's canopy, and where it shakes it from where that was. */
const PINCH = { comes: 20.3, takes: 20.9, lets: 22.7, goes: 23.2 } as const;
const SHAKE: readonly (readonly [at: number, x: number, y: number])[] = [
  [PINCH.comes, 5, 3],
  [PINCH.takes, 0, 0.4],
  [21.25, 3.4, -0.8],
  [21.7, -2.8, -1.6],
  [22.15, 2.6, 0.2],
  [22.5, -1.2, -0.8],
  [PINCH.lets, -0.6, -0.6],
  [PINCH.goes, 3, 2.5],
];

/** What the cursor does, and when: it lets go, takes hold, presses and pushes. */
const CUES = {
  drop: 0.42,
  take: 2.5,
  heave: 3.3,
  all: 6.95,
  bin: 7.55,
  lets: PINCH.lets,
  undo: 27.1,
  redo: 28.75,
} as const;
/** When it pushes the coward, when that jumps back at it, and the last push. */
const PUSH = [16.85, 17.12, 17.85] as const;

/** Where the cursor is on the window's plane, and when. */
const PATH: readonly (readonly [at: number, x: number, y: number])[] = [
  [0, HERO_X + 0.3, HERO_Y + 0.7],
  [0.05, HERO_X + 0.3, HERO_Y + 0.7],
  [0.78, 5.4, 34.9],
  [1.8, BIG_X + 4, BIG_Y + 2],
  [2.4, BIG_X + 0.2, BIG_Y + 0.4],
  [2.5, BIG_X + 0.2, BIG_Y + 0.4],
  [3.25, BIG_X + 1.6, 27.6],
  [3.7, BIG_X + 2.6, 28.2],
  [5.8, 0, 38],
  [6.7, ...button('all')],
  [7.1, ...button('all')],
  [7.45, ...button('bin')],
  [7.85, ...button('bin')],
  [8.7, 3.4, 39],
  [15.9, -4, 36],
  [16.65, SHY_X - 2.2, SHY_Y - 0.2],
  [17, SHY_X - 0.55, SHY_Y - 0.2],
  [17.12, SHY_X - 0.6, SHY_Y - 0.2],
  [17.3, SHY_X - 2.1, SHY_Y - 0.2],
  [17.8, SHY_X - 2.2, SHY_Y - 0.2],
  [18.12, SHY_X + 0.9, SHY_Y - 0.2],
  [18.3, SHY_X + 1, SHY_Y - 0.2],
  [19.3, SHY_X + 3, SHY_Y + 1.5],
  [26.3, 3, 37],
  [26.95, ...button('bin')],
  [28.9, ...button('bin')],
  [29.8, HERO_X, HERO_Y],
  [END, HERO_X + 0.3, HERO_Y + 0.7],
];
/** When the cursor is out of the picture. */
const AWAY = [
  [0.95, 1.8],
  [3.9, 5.7],
  [8.5, 15.9],
  [19.1, 20.2],
  [23.1, 26.3],
] as const;

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const ease = (t: number) => t * t * (3 - 2 * t);

/** Plays the show while nobody touches the screen: one file, a heavy one, then all, then back. */
export function createStory(
  view: Pick<cameras.OrbitCamera, 'goal' | 'damping' | 'projectAt'>,
  desk: Desk,
  hands: Hands,
  act: { push(name: ButtonName): void; undo(): void },
) {
  let t = 0;
  let playing = true;
  /** Seconds that a crowd has been in the air. */
  let crowded = 0;
  let waited = 0;
  const done = new Set<string>();
  const point = [0, 0, 0];
  const pinched: [number, number, number] = [0, 0, 0];
  let focus = -1;
  const cursor = { x: 0.5, y: 0.5, pressed: 0, shown: 1 };

  /** Runs `then` once as the show passes a cue. */
  const cue = (name: keyof typeof CUES, then: () => void) => {
    if (t < CUES[name] || done.has(name)) return;
    done.add(name);
    then();
  };

  /** Where a path is now, with a stop at each of its places. */
  const along = (path: typeof PATH): readonly [number, number] => {
    const next = path.findIndex(([at]) => at > t);
    if (next <= 0) return [path.at(-1)![1], path.at(-1)![2]];
    const [a, ax, ay] = path[next - 1]!;
    const [b, bx, by] = path[next]!;
    const s = ease((t - a) / (b - a));
    return [mix(ax, bx, s), mix(ay, by, s)];
  };
  /** The place in the world the cursor pinches at, or where it is over the window. */
  const place = (): readonly [number, number, number] => {
    const body = t > PINCH.comes && t < PINCH.goes ? desk.body(COWARD) : undefined;
    if (!body) return [...along(PATH), WINDOW.z + 0.4];
    if (t < PINCH.takes) for (const k of [0, 1, 2] as const) pinched[k] = body.centre[k]!;
    const [x, y] = along(SHAKE);
    return [pinched[0] + x, pinched[1] + y, pinched[2]];
  };

  const film = (shot: Shot, aspect: number) => {
    // A narrow picture centres the window and steps back until its width fits
    const narrow = Math.min(Math.max((1.35 - aspect) / 0.75, 0), 1);
    const wide = Math.min(1, aspect / mix(1.45, shot.tall ?? 0.86, narrow));
    const body = shot.file === undefined ? undefined : desk.body(shot.file);
    if (shot.file !== undefined && !body) return;
    const step = body ? 1 - narrow * 0.7 : 1;
    focus = shot === FLOCK ? -1 : (shot.file ?? -1);
    const { target } = view.goal;
    for (const k of [0, 1, 2] as const) {
      const from = body ? (body.at[0]![k]! + body.at[1]![k]! + body.at[2]![k]!) / 3 : 0;
      target[k] = from + shot.target[k] * step;
    }
    target[0] -= narrow * (shot.aside ?? 0);
    if (shot === HOME) target[1] -= narrow * 2.6;
    view.goal.distance = shot.distance / wide;
    view.goal.yaw = shot.yaw - (shot === HOME ? narrow * 0.22 : 0);
    view.goal.pitch = shot.pitch + narrow * 0.05;
  };

  return {
    cursor,
    /** The file a shot follows, or -1. */
    get focus() {
      return playing ? focus : -1;
    },
    get playing() {
      return playing;
    },
    /** Hands the desktop to a person. */
    stop() {
      if (!playing) return;
      playing = false;
      hands.let(HERO);
      hands.let(HEAVY);
      hands.release();
      desk.coward.goal = 0;
      cursor.shown = 0;
    },
    /** Takes it back, starting from putting back what is out. */
    resume() {
      playing = true;
      done.clear();
      for (const name of ['drop', 'take', 'heave', 'all', 'bin', 'lets']) done.add(name);
      t = AGAIN;
      if (desk.away) return;
      desk.undo();
      t = CUES.redo;
      done.add('undo').add('redo');
    },
    /** Moves the show on by `dt` seconds and turns the view's goal to its shot. */
    update(dt: number, aspect: number) {
      if (!playing) {
        crowded = desk.out > 7 ? crowded + dt : 0;
        const body = desk.body(HEAVY);
        // The heavy one is worth watching, unless a hand is busy elsewhere
        const drops =
          crowded === 0 &&
          !hands.busy &&
          desk.files[HEAVY]!.place === 'air' &&
          body !== undefined &&
          body.at[2]!.y < BOTTOM &&
          body.landed < IMPACT.lies;
        film(drops ? PLUMMET : crowded === 0 ? HOME : crowded < CROWD ? WIDE : DRIFT, aspect);
        view.damping = crowded === 0 ? 5 : 1.8;
        return;
      }
      // The heavy one is watched until it has hit the ground, however long it falls
      const lies = desk.body(HEAVY)?.landed ?? 0;
      const waits =
        t >= IMPACT.at && !done.has('all') && lies < IMPACT.lies && waited < IMPACT.most;
      if (waits) waited += dt;
      else {
        t += dt;
        if (t < IMPACT.at) waited = 0;
      }
      if (t >= END) {
        t -= END;
        done.clear();
      }
      const [x, y, z] = place();
      let shot = SHOTS[0]!;
      for (const each of SHOTS) if (t >= each[0]) shot = each;
      film(shot[1], aspect);
      view.damping = shot[2];
      // Hang in the air rather than stop
      view.goal.yaw += Math.sin(t * 0.5) * 0.03;

      if (t < CUES.drop) hands.carry(HERO, x, y);
      cue('drop', () => hands.let(HERO));
      if (t > CUES.take && t < CUES.heave) hands.carry(HEAVY, x, y);
      cue('heave', () => hands.let(HEAVY));
      cue('all', () => act.push('all'));
      cue('bin', () => act.push('bin'));
      const { coward } = desk;
      if (t > PUSH[0] && t < PUSH[2] + 1 && desk.files[COWARD]!.place === 'window') {
        // It gives a little, jumps back at the cursor, and goes only at the second push
        const back = t > PUSH[1] && t < PUSH[2];
        coward.goal = back ? -0.75 : Math.max(coward.goal, x - SHY_X + 0.95, 0);
      }
      const pinches = t > PINCH.takes && t < PINCH.lets && desk.files[COWARD]!.open;
      if (pinches) hands.pinch(COWARD, [x, y, z]);
      cue('lets', hands.release);
      cue('undo', act.undo);
      cue('redo', act.undo);
      // At the cursor, down at the drop, and at the cursor again
      const down = t < 16.7 || (t > PUSH[1] + 0.12 && t < PUSH[2] - 0.28) || t > PUSH[2] + 0.4;
      coward.look = down ? [0.45, -0.9] : [-0.9, 0.1];

      const clicks = [CUES.all, CUES.bin, CUES.undo, CUES.redo].some(
        (at) => t > at - 0.06 && t < at + 0.14,
      );
      const holds = pinches || t < CUES.drop || (t > CUES.take && t < CUES.heave);
      cursor.pressed += ((clicks || holds ? 1 : 0) - cursor.pressed) * (1 - Math.exp(-dt * 40));
      const away = AWAY.some(([start, end]) => t > start && t < end);
      cursor.shown += ((away ? 0 : 1) - cursor.shown) * (1 - Math.exp(-dt * 9));
    },
    /** Finds the cursor in the picture, once the view has moved. */
    point() {
      if (!playing) return;
      const [x, y, z] = place();
      point[0] = x;
      point[1] = y;
      point[2] = z;
      if (!view.projectAt(point, point)) return;
      cursor.x = point[0]!;
      cursor.y = point[1]!;
    },
  };
}
