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

const HOME: Shot = { target: [0.2, 14.2, 8], distance: 28.4, yaw: 0, pitch: 0.18 };
const CLOSE: Shot = { target: [4.6, 12.4, 7], distance: 16.5, yaw: 0.06, pitch: 0.06 };
const WIDE: Shot = { target: [1.5, 11.6, -6], distance: 47, yaw: -0.05, pitch: 0.035 };
const LEDGE: Shot = { target: [-7.6, 19.4, 9], distance: 17.5, yaw: -0.16, pitch: 0.03 };
const LANDING: Shot = { target: [1, 7.5, -4], distance: 40, yaw: 0.1, pitch: 0.13 };

/** Each shot, when the camera starts for it, and how quickly it gets there. */
const SHOTS: readonly (readonly [at: number, shot: Shot, rate: number])[] = [
  [0, HOME, 9],
  [0.32, CLOSE, 2.5],
  [2.75, HOME, 3.2],
  [4.5, WIDE, 1.5],
  [10.4, LEDGE, 2.2],
  [13.6, LANDING, 1.5],
  [18.2, HOME, 2.4],
];
const END = 21.4;

const button = (name: ButtonName): readonly [number, number] => [
  WINDOW.x + (BUTTONS[name][0] + BUTTONS[name][1]) / 2 + 0.3,
  WINDOW.y + BUTTON_Y - 0.1,
];
const [HERO_X, HERO_Y] = cellAt(HERO);
const [SHY_X, SHY_Y] = cellAt(COWARD);

/** Where the cursor is on the window's plane, and when. */
const PATH: readonly (readonly [at: number, x: number, y: number])[] = [
  [0, -0.6, 17.9],
  [0.16, 0.9, 18.3],
  [0.38, 3.1, 18],
  [0.6, 3.6, 17.4],
  [1.6, 3, 19],
  [2.7, 0, 21],
  [3.1, ...button('all')],
  [3.45, ...button('all')],
  [3.7, ...button('bin')],
  [4.3, ...button('bin')],
  [5.2, 3.4, 22],
  [10.6, 0, 19],
  [11.3, SHY_X - 2.2, SHY_Y - 0.2],
  [11.55, SHY_X - 0.7, SHY_Y - 0.2],
  [11.9, SHY_X - 1.3, SHY_Y - 0.2],
  [12.15, SHY_X, SHY_Y - 0.2],
  [12.5, SHY_X - 0.5, SHY_Y - 0.2],
  [12.8, SHY_X + 1.9, SHY_Y - 0.2],
  [14, SHY_X + 3, SHY_Y - 1.5],
  [18.4, 3, 20],
  [18.95, ...button('bin')],
  [19.6, ...button('bin')],
  [20.8, HERO_X, HERO_Y],
  [END, -0.6, 17.9],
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
    const wide = Math.min(1, aspect / mix(1.45, 0.86, narrow));
    view.goal.target[0] = shot.target[0] - narrow * (shot === CLOSE ? 0.6 : 5.2);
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
        film(desk.out > 7 ? WIDE : HOME, aspect);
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
      if (t > 11.4 && t < 12.9 && desk.files[COWARD]!.place === 'window') {
        desk.coward.goal = Math.max(desk.coward.goal * 0.94, x - SHY_X + 0.95, 0);
      }
      cue(19.1, 'undo', () => push('bin'));

      desk.coward.look = t > 10.6 && t < 12.8 ? [-0.9, 0.1] : [0.5, -0.9];
      point[0] = x;
      point[1] = y;
      point[2] = WINDOW.z + 0.4;
      view.projectAt(point, point);
      cursor.x = point[0]!;
      cursor.y = point[1]!;
      const clicks = [3.2, 3.85, 19.1].some((at) => t > at - 0.06 && t < at + 0.14);
      cursor.pressed += ((clicks || t < 0.38 ? 1 : 0) - cursor.pressed) * (1 - Math.exp(-dt * 40));
      const away = (t > 0.9 && t < 2.6) || (t > 4.9 && t < 10.5) || (t > 13.6 && t < 18.3);
      cursor.shown += ((away ? 0 : 1) - cursor.shown) * (1 - Math.exp(-dt * 9));
    },
  };
}
