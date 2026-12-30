import type { cameras } from '@typegpu/kit';
import type { Desk } from './desk.ts';
import { COWARD, HEAVY, HERO, MIDST } from './files.ts';
import type { Hands } from './hands.ts';
import { BUTTON_Y, BUTTONS, cellAt, WINDOW, type ButtonName } from './layout.ts';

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
const GRASP: Shot = { target: [1.6, 34.1, 8], distance: 20.5, yaw: 0.03, pitch: 0.1 };
const SNAP: Shot = { file: HERO, target: [0.5, 1.1, 0], distance: 15.5, yaw: 0.05, pitch: 0.04 };
const PLUMMET: Shot = { file: HEAVY, target: [0.8, 1.6, 0], distance: 18, yaw: 0.3, pitch: 0.24 };
const WIDE: Shot = {
  target: [0, 30.5, 0],
  distance: 50,
  yaw: -0.06,
  pitch: -0.12,
  aside: 5.2,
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
  [0, GRASP, 3],
  [0.75, SNAP, 3.6],
  [2.9, HOME, 3.6],
  [3.75, PLUMMET, 6],
  [6.35, HOME, 5.5],
  [8.5, WIDE, 1.25],
  [11, DRIFT, 0.9],
  [13.9, FLOCK, 2.6],
  [16.1, LEDGE, 2.8],
  [19.3, PLUNGE, 3.4],
  [22.6, LANDING, 1.6],
  [24.1, HOME, 3],
];
const END = 27.8;
/** When the show goes on after a person leaves: it puts back what is out. */
const AGAIN = 24.7;
/** Seconds a person's own crowd is seen from below before the view sinks with it. */
const CROWD = 4;
/** When the show waits for the heavy one to hit the ground, how long it lies there, and the longest wait. */
const IMPACT = { at: 6.1, lies: 0.75, most: 2.5 };

const button = (name: ButtonName): readonly [number, number] => [
  WINDOW.x + (BUTTONS[name][0] + BUTTONS[name][1]) / 2 + 0.3,
  WINDOW.y + BUTTON_Y - 0.1,
];
const [HERO_X, HERO_Y] = cellAt(HERO);
const [BIG_X, BIG_Y] = cellAt(HEAVY);
const [SHY_X, SHY_Y] = cellAt(COWARD);

/** What the cursor does, and when: it lets go, takes hold, presses and pushes. */
const CUES = { drop: 0.66, take: 3, heave: 3.8, all: 7.45, bin: 8.05, undo: 25.5 } as const;
/** When it pushes the coward, when that jumps back at it, and the last push. */
const PUSH = [17.35, 17.62, 18.35] as const;

/** Where the cursor is on the window's plane, and when. */
const PATH: readonly (readonly [at: number, x: number, y: number])[] = [
  [0, HERO_X + 0.3, HERO_Y + 0.7],
  [0.12, HERO_X + 0.4, HERO_Y + 0.9],
  [0.55, 3.5, 35.1],
  [0.66, 3.5, 35],
  [0.95, 4.1, 34.2],
  [2.3, BIG_X + 4, BIG_Y + 2],
  [2.9, BIG_X + 0.2, BIG_Y + 0.4],
  [3, BIG_X + 0.2, BIG_Y + 0.4],
  [3.75, BIG_X + 1.6, 27.6],
  [4.2, BIG_X + 2.6, 28.2],
  [6.3, 0, 38],
  [7.2, ...button('all')],
  [7.6, ...button('all')],
  [7.95, ...button('bin')],
  [8.35, ...button('bin')],
  [9.2, 3.4, 39],
  [16.4, -4, 36],
  [17.15, SHY_X - 2.2, SHY_Y - 0.2],
  [17.5, SHY_X - 0.55, SHY_Y - 0.2],
  [17.62, SHY_X - 0.6, SHY_Y - 0.2],
  [17.8, SHY_X - 2.1, SHY_Y - 0.2],
  [18.3, SHY_X - 2.2, SHY_Y - 0.2],
  [18.62, SHY_X + 0.9, SHY_Y - 0.2],
  [18.8, SHY_X + 1, SHY_Y - 0.2],
  [19.8, SHY_X + 3, SHY_Y + 1.5],
  [24.7, 3, 37],
  [25.35, ...button('bin')],
  [26, ...button('bin')],
  [27.2, HERO_X, HERO_Y],
  [END, HERO_X + 0.3, HERO_Y + 0.7],
];
/** When the cursor is out of the picture. */
const AWAY = [
  [1.2, 2.3],
  [4.4, 6.2],
  [9, 16.4],
  [19.6, 24.7],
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
  let focus = -1;
  const cursor = { x: 0.5, y: 0.5, pressed: 0, shown: 1 };

  /** Runs `then` once as the show passes a cue. */
  const cue = (name: keyof typeof CUES, then: () => void) => {
    if (t < CUES[name] || done.has(name)) return;
    done.add(name);
    then();
  };

  const place = (): readonly [number, number] => {
    const next = PATH.findIndex(([at]) => at > t);
    if (next <= 0) return [PATH.at(-1)![1], PATH.at(-1)![2]];
    const [a, ax, ay] = PATH[next - 1]!;
    const [b, bx, by] = PATH[next]!;
    const s = ease((t - a) / (b - a));
    return [mix(ax, bx, s), mix(ay, by, s)];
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
      desk.coward.goal = 0;
      cursor.shown = 0;
    },
    /** Takes it back, starting from putting back what is out. */
    resume() {
      playing = true;
      done.clear();
      t = AGAIN;
      for (const name of ['drop', 'take', 'heave', 'all', 'bin']) done.add(name);
    },
    /** Moves the show on by `dt` seconds and turns the view's goal to its shot. */
    update(dt: number, aspect: number) {
      if (!playing) {
        crowded = desk.out > 7 ? crowded + dt : 0;
        film(crowded === 0 ? HOME : crowded < CROWD ? WIDE : DRIFT, aspect);
        view.damping = 1.8;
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
      const [x, y] = place();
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
      cue('undo', act.undo);
      // At the cursor, down at the drop, and at the cursor again
      const down = t < 16.7 || (t > PUSH[1] + 0.12 && t < PUSH[2] - 0.28) || t > PUSH[2] + 0.4;
      coward.look = down ? [0.45, -0.9] : [-0.9, 0.1];

      const clicks = [CUES.all, CUES.bin, CUES.undo].some((at) => t > at - 0.06 && t < at + 0.14);
      const holds = t < CUES.drop || (t > CUES.take && t < CUES.heave);
      cursor.pressed += ((clicks || holds ? 1 : 0) - cursor.pressed) * (1 - Math.exp(-dt * 40));
      const away = AWAY.some(([start, end]) => t > start && t < end);
      cursor.shown += ((away ? 0 : 1) - cursor.shown) * (1 - Math.exp(-dt * 9));
    },
    /** Finds the cursor in the picture, once the view has moved. */
    point() {
      if (!playing) return;
      const [x, y] = place();
      point[0] = x;
      point[1] = y;
      point[2] = WINDOW.z + 0.4;
      if (!view.projectAt(point, point)) return;
      cursor.x = point[0]!;
      cursor.y = point[1]!;
    },
  };
}
