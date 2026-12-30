import type { cameras } from '@typegpu/kit';
import type { Desk } from './desk.ts';
import { COWARD, HERO } from './files.ts';
import type { Hands } from './hands.ts';
import { BUTTON_Y, BUTTONS, cellAt, WINDOW, type ButtonName } from './layout.ts';

type Vec3 = readonly [number, number, number];

/** Where a shot looks, from how far, and by how much it is turned. */
interface Shot {
  readonly target: Vec3;
  readonly distance: number;
  readonly yaw: number;
  readonly pitch: number;
}

const HOME: Shot = { target: [0.2, 30.85, 8], distance: 28.4, yaw: 0, pitch: 0.18 };
const CLOSE: Shot = { target: [4.4, 29.2, 7.5], distance: 16.5, yaw: 0.05, pitch: 0.02 };
const WIDE: Shot = { target: [4, 30.5, 0], distance: 56, yaw: -0.06, pitch: -0.12 };
const DRIFT: Shot = { target: [6, 23, -14], distance: 62, yaw: 0.02, pitch: -0.05 };
const LEDGE: Shot = { target: [-1.2, 32.3, 9], distance: 10, yaw: -0.16, pitch: 0.02 };
const BULLSEYE: Shot = { target: [11, 8.5, -30], distance: 27, yaw: 0.16, pitch: 0.2 };
const LANDING: Shot = { target: [6, 14, -26], distance: 58, yaw: 0.08, pitch: 0.06 };

/** Each shot, when the camera starts for it, and how quickly it gets there. */
const SHOTS: readonly (readonly [at: number, shot: Shot, rate: number])[] = [
  [0, HOME, 9],
  [0.32, CLOSE, 2.5],
  [2.75, HOME, 3.2],
  [4.4, WIDE, 1.7],
  [7.2, DRIFT, 0.9],
  [10.9, LEDGE, 2.4],
  [14.1, BULLSEYE, 1.7],
  [16.5, LANDING, 1.6],
  [18.4, HOME, 2.4],
];
const END = 21.4;
/** Seconds a person's own crowd is seen from below before the view sinks with it. */
const CROWD = 4;

const button = (name: ButtonName): readonly [number, number] => [
  WINDOW.x + (BUTTONS[name][0] + BUTTONS[name][1]) / 2 + 0.3,
  WINDOW.y + BUTTON_Y - 0.1,
];
const [HERO_X, HERO_Y] = cellAt(HERO);
const [SHY_X, SHY_Y] = cellAt(COWARD);

/** Where the cursor is on the window's plane, and when. */
const PATH: readonly (readonly [at: number, x: number, y: number])[] = [
  [0, -0.6, 34.6],
  [0.16, 0.9, 35],
  [0.38, 3.1, 34.7],
  [0.6, 3.6, 34],
  [1.6, 3, 36],
  [2.7, 0, 38],
  [3.1, ...button('all')],
  [3.45, ...button('all')],
  [3.7, ...button('bin')],
  [4.3, ...button('bin')],
  [5.2, 3.4, 39],
  [11.2, -4, 36],
  [11.9, SHY_X - 2.2, SHY_Y - 0.2],
  [12.15, SHY_X - 0.7, SHY_Y - 0.2],
  [12.5, SHY_X - 1.3, SHY_Y - 0.2],
  [12.75, SHY_X, SHY_Y - 0.2],
  [13.1, SHY_X - 0.5, SHY_Y - 0.2],
  [13.4, SHY_X + 1.9, SHY_Y - 0.2],
  [14.6, SHY_X + 3, SHY_Y + 1.5],
  [18.4, 3, 37],
  [18.95, ...button('bin')],
  [19.6, ...button('bin')],
  [20.8, HERO_X, HERO_Y],
  [END, -0.6, 34.6],
];

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const ease = (t: number) => t * t * (3 - 2 * t);

/** Plays the show while nobody touches the screen: one file, then all of them, then back. */
export function createStory(
  view: Pick<cameras.OrbitCamera, 'goal' | 'damping' | 'projectAt'>,
  desk: Desk,
  hands: Hands,
  push: (name: ButtonName) => void,
) {
  let t = 0;
  let playing = true;
  /** Seconds that a crowd has been in the air. */
  let crowded = 0;
  const done = new Set<string>();
  const point = [0, 0, 0];
  const cursor = { x: 0.5, y: 0.5, pressed: 0, shown: 1 };

  /** Runs `act` once as the show passes `at`. */
  const cue = (at: number, name: string, act: () => void) => {
    if (t < at || done.has(name)) return;
    done.add(name);
    act();
  };

  const place = (): readonly [number, number] => {
    const next = PATH.findIndex(([at]) => at > t);
    if (next <= 0) return [PATH.at(-1)![1], PATH.at(-1)![2]];
    const [a, ax, ay] = PATH[next - 1]!;
    const [b, bx, by] = PATH[next]!;
    const s = t < 0.4 ? (t - a) / (b - a) : ease((t - a) / (b - a));
    return [mix(ax, bx, s), mix(ay, by, s)];
  };

  const film = (shot: Shot, aspect: number) => {
    // A narrow picture centres the window and steps back until its width fits
    const narrow = Math.min(Math.max((1.35 - aspect) / 0.75, 0), 1);
    const crowd = shot === WIDE || shot === DRIFT;
    const wide = Math.min(1, aspect / mix(1.45, crowd ? 0.62 : 0.86, narrow));
    view.goal.target[0] = shot.target[0] - narrow * (shot === CLOSE || shot === LEDGE ? 0.6 : 5.2);
    view.goal.target[1] = shot.target[1] - narrow * (shot === HOME ? 2.6 : 0);
    view.goal.target[2] = shot.target[2];
    view.goal.distance = shot.distance / wide;
    view.goal.yaw = shot.yaw;
    view.goal.pitch = shot.pitch + narrow * 0.05;
  };

  return {
    cursor,
    get playing() {
      return playing;
    },
    get time() {
      return t;
    },
    /** Hands the desktop to a person. */
    stop() {
      if (!playing) return;
      playing = false;
      hands.let(HERO);
      cursor.shown = 0;
    },
    /** Takes it back, starting from putting back what is out. */
    resume() {
      playing = true;
      done.clear();
      t = 18.4;
      for (const name of ['lift', 'let', 'all', 'bin', 'shy']) done.add(name);
    },
    update(dt: number, aspect: number) {
      if (!playing) {
        crowded = desk.out > 7 ? crowded + dt : 0;
        film(crowded === 0 ? HOME : crowded < CROWD ? WIDE : DRIFT, aspect);
        view.damping = 1.8;
        return;
      }
      t += dt;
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

      if (t < 0.38) hands.carry(HERO, x, y);
      cue(0.38, 'let', () => hands.let(HERO));
      cue(3.2, 'all', () => push('all'));
      cue(3.85, 'bin', () => push('bin'));
      if (t > 12 && t < 13.5 && desk.files[COWARD]!.place === 'window') {
        desk.coward.goal = Math.max(desk.coward.goal * 0.94, x - SHY_X + 0.95, 0);
      }
      cue(19.1, 'undo', () => push('bin'));

      desk.coward.look = t > 11.2 && t < 13.4 ? [-0.9, 0.1] : [0.5, -0.9];
      point[0] = x;
      point[1] = y;
      point[2] = WINDOW.z + 0.4;
      view.projectAt(point, point);
      cursor.x = point[0]!;
      cursor.y = point[1]!;
      const clicks = [3.2, 3.85, 19.1].some((at) => t > at - 0.06 && t < at + 0.14);
      cursor.pressed += ((clicks || t < 0.38 ? 1 : 0) - cursor.pressed) * (1 - Math.exp(-dt * 40));
      const away = (t > 0.9 && t < 2.6) || (t > 4.9 && t < 11.1) || (t > 14.2 && t < 18.3);
      cursor.shown += ((away ? 0 : 1) - cursor.shown) * (1 - Math.exp(-dt * 9));
    },
  };
}
