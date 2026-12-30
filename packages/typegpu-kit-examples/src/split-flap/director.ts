import type { cameras, Frame, Surface } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Sound } from './audio.ts';
import type { SplitFlaps } from './board.ts';
import { FACE, FLIGHTS, PLANE, WHALE } from './flights.ts';
import { DROP, SIGN } from './hall.ts';
import { PITCH } from './reel.ts';
import { LASTS, type Shows } from './shows.ts';

/** The clip a visitor sees with their hands off: how long the flights stay before each scene. */
const PROGRAMME = [
  { show: WHALE, after: 0.7 },
  { show: PLANE, after: 3.2 },
  { show: FACE, after: 3.2 },
  { show: WHALE, after: 3.2 },
] as const;
/** Seconds without a touch until the programme goes on. */
const PATIENCE = 6;
/** World units across the opening shot, close enough to read. */
const CLOSE = 31;

interface Parts {
  readonly board: SplitFlaps;
  readonly shows: Shows;
  readonly view: cameras.OrbitCamera;
  readonly surface: Surface;
  readonly sound: Sound;
}

/** Runs the show: which scene departs when, the camera, and what the pointer does. */
export function createDirector({ board, shows, view, surface, sound }: Parts) {
  let time = 0;
  let turn = 0;
  let showing: number = FLIGHTS;
  let began = 0;
  let touched = -Infinity;
  let zoomed = 1;
  /** How far the camera has pulled back, from the opening shot, 0, to the hall, 1. */
  let back = 0;
  let sign = 1;
  const pointer = { x: 0.5, y: 0.5, over: false, speed: 0, at: [0, 0] as [number, number] };
  const parallax = { x: 0, y: 0 };
  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };

  /** The point of the board under a point of the surface. */
  const onBoard = (x: number, y: number): [number, number] => {
    view.rayAt(x, y, ray);
    const [ox, oy, oz] = ray.origin as [number, number, number];
    const [dx, dy, dz] = ray.direction as [number, number, number];
    const reach = -oz / Math.min(dz, -1e-3);
    return [ox + dx * reach, oy + dy * reach];
  };

  const spot = (which: number): [number, number] => {
    const { columns, rows } = board.grid;
    const place = board.places.find(({ flight }) => flight.show === which);
    const [column, row] = place ? [place.column + 7, place.row] : [columns / 2, rows / 2];
    return [(column + 0.5 - columns / 2) * PITCH.x, rows / 2 - row - 0.5];
  };

  const depart = (which: number, [x, y]: readonly [number, number]) => {
    board.send(x, y, which);
    if (which !== FLIGHTS) shows.start(which, time);
    showing = which;
    began = time;
    sign = 1.7;
    sound.call(which !== FLIGHTS);
  };

  /** The next scene of the programme, from the row of its flight. */
  const next = (from?: readonly [number, number]) => {
    const { show } = PROGRAMME[turn % PROGRAMME.length]!;
    turn++;
    depart(show, from ?? spot(show));
  };

  const touch = () => {
    touched = time;
    sound.wake();
  };

  const hover = (x: number, y: number) => {
    const at = onBoard(x, y);
    const moved = Math.hypot(at[0] - pointer.at[0], at[1] - pointer.at[1]);
    if (pointer.over) pointer.speed = Math.min(pointer.speed + moved * 0.35, 1.6);
    Object.assign(pointer, { x, y, over: true, at });
    touched = time;
  };

  return {
    get sign() {
      return sign;
    },

    /** Opens on the flights again, after the board changed shape. */
    lay() {
      showing = FLIGHTS;
      began = time;
      back = 0;
      this.frameUp(0);
      view.jump();
    },

    frameUp(dt: number) {
      const { columns, rows } = board.grid;
      const wide = columns * PITCH.x;
      const aspect = surface.width / surface.height;
      const tan = Math.tan(view.goal.fov / 2) * 2;
      const [x, y] = spot(WHALE);
      const far = Math.max((wide * 1.09) / (tan * aspect), (rows + DROP + SIGN.height + 7.4) / tan);
      const close = Math.min(CLOSE, wide * 1.02);
      const near = close / (tan * aspect);
      const pulled = back * back * (3 - 2 * back);
      parallax.x += ((pointer.over ? pointer.x - 0.5 : 0) - parallax.x) * Math.min(dt * 3, 1);
      parallax.y += ((pointer.over ? pointer.y - 0.5 : 0) - parallax.y) * Math.min(dt * 3, 1);
      const { goal } = view;
      const mix = (a: number, b: number) => a + (b - a) * pulled;
      goal.distance = Math.exp(mix(Math.log(near), Math.log(far))) * zoomed;
      goal.target[0] = mix(close < CLOSE ? 0 : x + 9.5, 0);
      goal.target[1] = mix(y - 0.5, (SIGN.up + SIGN.height / 2 - DROP) / 2 - 1.8);
      goal.yaw = mix(-0.3, 0.05 * Math.sin(time * 0.21)) + parallax.x * 0.16;
      goal.pitch = mix(-0.1, -0.015) + parallax.y * 0.08;
    },

    update(frame: Frame, { draught }: { readonly draught: number }) {
      const { dt } = frame;
      time = frame.time;
      const idle = time - touched > PATIENCE;
      const since = time - began;
      if (showing === FLIGHTS) {
        const { after } = PROGRAMME[turn % PROGRAMME.length]!;
        if (idle && since > after) next();
      } else if (since > LASTS[showing]!) {
        if (showing === FACE) depart(FLIGHTS, [0, 0]);
        showing = FLIGHTS;
        began = time;
      }

      const wanted = showing === FLIGHTS && idle && since > 0.6 ? 0 : 1;
      back = Math.min(
        Math.max(back + (dt * (wanted === 1 ? 1 : -1)) / (wanted === 1 ? 1.5 : 2.4), 0),
        1,
      );
      if (idle) zoomed += (1 - zoomed) * Math.min(dt * 1.5, 1);
      this.frameUp(dt);

      pointer.speed *= Math.exp(-dt * 4);
      board.breath.at = d.vec2f(...pointer.at);
      board.breath.strength = pointer.over ? pointer.speed * draught : 0;

      // The face looks at the pointer, or searches the timetable for its gate
      const searching = Math.floor(time * 0.42);
      const wander = [
        Math.sin(searching * 2.4) > 0 ? 0.85 : -0.85,
        Math.sin(searching * 1.7 + 1) * 0.5,
      ];
      const [gx, gy] = pointer.over
        ? [pointer.at[0] / 14, pointer.at[1] / 12]
        : (wander as [number, number]);
      const ease = Math.min(dt * 7, 1);
      shows.look.x += (Math.max(-1, Math.min(1, gx)) - shows.look.x) * ease;
      shows.look.y += (Math.max(-1, Math.min(1, gy)) - shows.look.y) * ease;

      sign += (1 - sign) * Math.min(dt * 2.5, 1);
      const heard = board.heard.take();
      if (heard) {
        const falls = heard.falls ?? 0;
        sound.hear(falls, falls > 0 ? (heard.across ?? 0) / falls / 50 - 1 : 0);
      }
    },

    next: () => {
      touch();
      next();
    },
    move: hover,
    drag(x: number, y: number, start: boolean) {
      if (start) {
        pointer.over = false;
        touch();
      }
      hover(x, y);
      pointer.speed = Math.max(pointer.speed, 0.7);
    },
    leave() {
      pointer.over = false;
    },
    /** A tap on a flight departs it; elsewhere it calls the next. */
    press(x: number, y: number) {
      touch();
      const at = onBoard(x, y);
      const { columns, rows } = board.grid;
      const row = rows / 2 - at[1];
      const near = board.places.find((place) => Math.abs(place.row + 0.5 - row) < 1);
      const inside = Math.abs(at[0]) < (columns * PITCH.x) / 2;
      const show = showing === FLIGHTS && inside ? near?.flight.show : undefined;
      if (show === undefined) next(at);
      else depart(show, at);
    },
    zoom(by: number) {
      touch();
      zoomed = Math.min(Math.max(zoomed * by, 0.12), 1.2);
    },
  };
}
