import type { cameras, Frame, Surface } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Sound } from './audio.ts';
import type { SplitFlaps } from './board.ts';
import { FACE, FLIGHTS, PLANE, WHALE } from './flights.ts';
import { DROP, SIGN } from './hall.ts';
import { PITCH } from './reel.ts';
import { LASTS, type Shows } from './shows.ts';

/** What departs in turn with hands off. */
const PROGRAMME = [WHALE, PLANE, FACE];
/** Seconds the flights stay before the first departure, and before every other. */
const FIRST = 0.55;
const BETWEEN = 3.8;
/** Seconds without a touch until the programme goes on. */
const PATIENCE = 6;
/** World units across the close shot of a flight, which fits its destination and state. */
const CLOSE = 25.5;
/** Seconds that shot holds after a flight departs, for its row to be seen falling. */
const HOLD = 0.6;
/** How fast time passes on the board in that shot, for its hinges to be seen. */
const SLOW = 0.42;
/** Seconds after the pointer last moved that the face still follows it. */
const FOLLOWS = 2.5;

/**
 * What the face does, by the second: where it looks, and how startled it is. It reads up the
 * destinations, finds its flight, looks again, and looks at the visitor.
 */
const READING = [
  { until: 2.9, look: [-1, -0.45], startled: 0 },
  { until: 3.9, look: [-1, 0], startled: 0 },
  { until: 5.4, look: [-1, 0.4], startled: 0.35 },
  { until: Infinity, look: [0, 0], startled: 1 },
] as const;
/** The step of it in which it finds its flight, and when it blinks. */
const FINDS = 2;
const BLINKS = [6.7, 7.2] as const;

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
  let departed = false;
  /** The scene whose flight the close shot frames. */
  let framed = WHALE;
  let showing: number = FLIGHTS;
  let began = 0;
  let touched = -Infinity;
  let zoomed = 1;
  /** How far the camera has pulled back, from the opening shot, 0, to the hall, 1. */
  let back = 0;
  let sign = 1;
  /** When its falls were last heard, unless nobody listened. */
  let heardAt: number | undefined;
  let awe = 0;
  let tempo = 1;
  let found = false;
  const pointer = {
    x: 0.5,
    y: 0.5,
    over: false,
    moved: -Infinity,
    speed: 0,
    at: [0, 0] as [number, number],
  };
  /** The point of the board a zoom closes in on. */
  let focus: readonly [number, number] = [0, 0];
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
    board.depart(which);
    if (which !== FLIGHTS) {
      shows.start(which, time);
      departed = true;
      turn = PROGRAMME.indexOf(which) + 1;
    }
    showing = which;
    found = false;
    began = time;
    sign = 1.7;
    sound.call(which !== FLIGHTS);
  };

  const upcoming = () => PROGRAMME[turn % PROGRAMME.length]!;

  /** The next scene of the programme, from the row of its flight. */
  const next = (from?: readonly [number, number]) => {
    const show = upcoming();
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
    Object.assign(pointer, { x, y, over: true, moved: time, at });
  };

  /** Aims the camera: at a row of flights, or at the whole hall. */
  const frameUp = (dt: number) => {
    const { columns, rows } = board.grid;
    const wide = columns * PITCH.x;
    const aspect = surface.width / surface.height;
    const tan = Math.tan(view.goal.fov / 2) * 2;
    const [x, y] = spot(framed);
    const far = Math.max((wide * 1.09) / (tan * aspect), (rows + DROP + SIGN.height + 10.6) / tan);
    const narrow = wide < CLOSE * 1.5;
    const close = narrow ? wide * 1.02 : CLOSE;
    const near = close / (tan * aspect);
    const pulled = back * back * (3 - 2 * back);
    parallax.x += ((pointer.over ? pointer.x - 0.5 : 0) - parallax.x) * Math.min(dt * 3, 1);
    parallax.y += ((pointer.over ? pointer.y - 0.5 : 0) - parallax.y) * Math.min(dt * 3, 1);
    const { goal } = view;
    const mix = (a: number, b: number) => a + (b - a) * pulled;
    goal.distance = Math.exp(mix(Math.log(near), Math.log(far))) * zoomed;
    // A zoom keeps the point under the pointer where it is
    const closer = Math.max(1 - zoomed, 0);
    const across = mix(narrow ? 0 : Math.max(x + 6.7, (close - wide) / 2), 0);
    const up = mix(
      Math.min(y - 4, rows / 2 + SIGN.up + 3 - (near * tan) / 2),
      (SIGN.up + SIGN.height / 2 - DROP) / 2 - 3.3,
    );
    goal.target[0] = across + (focus[0] - across) * closer;
    goal.target[1] = up + (focus[1] - up) * closer;
    goal.yaw = mix(-0.16, 0.05 * Math.sin(time * 0.21)) + parallax.x * 0.16;
    goal.pitch = mix(-0.1, -0.015) + parallax.y * 0.08;
  };

  return {
    get sign() {
      return sign;
    },
    /** How struck the people before the board are, from 0 to 1. */
    get awe() {
      return awe;
    },
    /** How fast time passes on the board. */
    get tempo() {
      return tempo;
    },

    /** Opens on the flights again, after the board changed shape. */
    lay() {
      showing = FLIGHTS;
      began = time;
      back = 0;
      framed = upcoming();
      frameUp(0);
      view.jump();
    },

    update(frame: Frame, { draught }: { readonly draught: number }) {
      const { dt } = frame;
      time = frame.time;
      const idle = time - touched > PATIENCE;
      const since = time - began;
      if (showing === FLIGHTS) {
        if (idle && since > (departed ? BETWEEN : FIRST)) next();
      } else if (since > LASTS[showing]!) {
        depart(FLIGHTS, shows.noseOf(showing));
        framed = upcoming();
      }

      let pulling = 0;
      if (showing !== FLIGHTS) pulling = since > HOLD ? 1 / 1.1 : 0;
      else if (!idle) pulling = 1 / 1.4;
      else if (since > 1.5) pulling = -1 / 2;
      back = Math.min(Math.max(back + dt * pulling, 0), 1);
      if (idle) zoomed += (1 - zoomed) * Math.min(dt * 1.5, 1);
      frameUp(dt);
      tempo = showing === FLIGHTS ? 1 : SLOW + (1 - SLOW) * back;
      awe += ((showing !== FLIGHTS && since > 1.6 ? 1 : 0) - awe) * Math.min(dt * 3.2, 1);

      pointer.speed *= Math.exp(-dt * 4);
      board.breath.at = d.vec2f(...pointer.at);
      board.breath.breadth = 1.2 + view.goal.distance * (showing === FACE ? 0.03 : 0.055);
      board.breath.strength = pointer.over ? pointer.speed * draught : 0;

      // The face follows the pointer while it moves
      const reading = READING.findIndex(({ until }) => since < until);
      const { look, startled } = READING[reading]!;
      if (showing === FACE && reading >= FINDS && !found) {
        found = true;
        board.find();
      }
      const [fx, fy] = shows.noseOf(FACE);
      const [gx, gy] =
        pointer.over && time - pointer.moved < FOLLOWS
          ? [(pointer.at[0] - fx) / 14, (pointer.at[1] - fy) / 12]
          : look;
      const { face } = shows;
      const ease = Math.min(dt * 12, 1);
      face.look.x += (Math.max(-1, Math.min(1, gx)) - face.look.x) * ease;
      face.look.y += (Math.max(-1, Math.min(1, gy)) - face.look.y) * ease;
      face.startled += (startled - face.startled) * ease;
      face.shut = showing === FACE && since > BLINKS[0] && since < BLINKS[1] ? 1 : 0;

      sign += (1 - sign) * Math.min(dt * 2.5, 1);
      const heard = sound.listening ? board.heard.take() : undefined;
      if (!sound.listening) heardAt = undefined;
      if (heard) {
        // The first count holds what fell while nobody listened
        const { falls, across } = heard;
        if (heardAt !== undefined && falls > 0) {
          sound.hear(falls, Math.max(time - heardAt, 1 / 240), across / falls / 50 - 1);
        }
        heardAt = time;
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
      const near = board.places.find(
        (place) => row > place.row - 0.5 && row < place.row + place.lines + 0.5,
      );
      const inside = Math.abs(at[0]) < (columns * PITCH.x) / 2;
      const show = showing === FLIGHTS && inside ? near?.flight.show : undefined;
      if (show === undefined) next(at);
      else depart(show, at);
    },
    zoom(by: number) {
      touch();
      focus = pointer.at;
      zoomed = Math.min(Math.max(zoomed * by, 0.12), 1.2);
    },
  };
}
