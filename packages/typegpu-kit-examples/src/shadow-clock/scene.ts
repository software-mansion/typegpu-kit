import {
  cameras,
  clock,
  passes,
  targets,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { hexToRgb } from '@typegpu/color';

import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { arrange } from './arrange.ts';
import { createAudio } from './audio.ts';
import { piecesOf, sizeOf } from './digits.ts';
import { FORMS, type Form } from './forms.ts';
import { FOV, LAYOUTS, PITCH, YAW, type Layout } from './layout.ts';
import { createLight, Look } from './light.ts';
import { createRoom } from './room.ts';
import { createSculpture } from './sculpture.ts';
import { createRay } from './ray.ts';
import type { Vec3 } from './stones.ts';
import { createSun } from './sun.ts';

/** Paper, ink and the sun, as hex colours. */
const PALETTES = {
  plaster: ['#f3e9d8', '#1c1722', '#ff4a26'],
  rosa: ['#f7a9a0', '#2a0f33', '#ffe352'],
  ochre: ['#f2b53a', '#1d1430', '#fff4dc'],
  lagoon: ['#a9dccb', '#14213f', '#ff5a3c'],
  night: ['#8c9af2', '#0d0f2e', '#fff0c2'],
} as const;
type Palette = keyof typeof PALETTES;
/** The palette from each hour on. */
const HOURS: readonly (readonly [hour: number, palette: Palette])[] = [
  [0, 'night'],
  [5, 'lagoon'],
  [8, 'rosa'],
  [12, 'ochre'],
  [17, 'plaster'],
  [20, 'night'],
];

/** Farthest the view turns from the middle, so it never sees behind the wall. */
const TURN = 0.95;
/** Pixels of the picture's height at which the dots have the spacing the setting says. */
const HIGH = 800;

export interface Options {
  /** The time the clock starts at, as `HH:MM:SS`. Default the device's. */
  readonly start?: string;
}

/** Seconds since midnight. */
const secondsNow = () => {
  const now = new Date();
  return (
    now.getHours() * 3600 + now.getMinutes() * 60 + now.getSeconds() + now.getMilliseconds() / 1000
  );
};
const secondsOf = (time: string) =>
  time.split(':').reduce((sum, part, i) => sum + Number(part) * 60 ** (2 - i), 0);

const two = (value: number) => String(value).padStart(2, '0');

const ease = (t: number) => {
  const x = Math.min(Math.max(t, 0), 1);
  return x * x * (3 - 2 * x);
};

/**
 * The idle round, in seconds. The sun leaves and comes home while the stones fly to a new place.
 * Then the camera swings round and stands, the stones slide down their rays and back over a shadow
 * that stands still, the camera swings back, and one stone is taken out of the time and let go.
 */
const ROUND = {
  leaves: 0.7,
  /** The stones fly as the sun is out: at each tenth second of the clock, so with each minute. */
  out: 0.6,
  waits: 0.8,
  home: 0.24,
  turns: [2.95, 1.05],
  slides: 4.2,
  /** The stones slide back out of the time's way. */
  clears: 5.5,
  returns: [6.2, 1.1],
  steals: 7.3,
  lets: 8.15,
  ends: 10,
} as const;
/** The forms the stones slide into. They fly into a burst. */
const SLIDES: readonly Form[] = ['split', 'spiral', 'ribbon'];
/** Seconds the time stays in full after a hand lets go, before the round goes on. */
const STAYS = 1.4;
/** How far a finger goes before the sun follows it, as a share of the picture. */
const SLOP = 0.012;
/** How far the camera swings round in the idle round, and sways at rest, in radians. */
const ROUNDABOUT = -0.55;
const SWAY = 0.03;

export async function createScene(root: Scope, surface: Surface, options: Options = {}) {
  const values = {
    dots: 7.5,
    grow: 1,
    drift: 1,
    form: 'changing' as Form | 'changing',
    /** `hour` prints each part of the day in its own colours. */
    palette: 'hour' as Palette | 'hour',
    sound: true,
  };

  const screen = targets.create(root, surface, {
    color: { format: surface.format, samples: 4, transient: true },
    depth: { format: 'depth24plus', samples: 4, transient: true },
  });
  const view = cameras.orbit(root, {
    size: surface,
    target: [...LAYOUTS.wide.target],
    distance: 16,
    yaw: YAW,
    pitch: PITCH,
    fov: FOV,
    near: 0.5,
    far: 120,
    pitchRange: [-0.16, 0.7],
    floor: () => 0.1,
    distanceRange: [7, 40],
    damping: 9,
  });

  const look = root.createUniform(Look);
  const light = createLight(root, look);
  const audio = createAudio();
  const sculpture = createSculpture(root, look, light.print, (stone) => {
    if (values.sound) audio.clack(((stone * 7) % 11) / 11, (stone / 20 - 1) * 0.8);
  });
  const sun = createSun(root, look, () => {
    sculpture.jolt();
    if (values.sound) audio.tock();
  });

  const beam = createRay(root, look);

  light.pass.add(sculpture.casting);
  const scene = passes.create(root, {
    color: screen.color,
    resolve: surface,
    depth: screen.depth,
    camera: view,
    shared: light.shared,
  });
  scene.add(
    sculpture.drawing,
    sculpture.outline,
    createRoom(light.print),
    beam.drawing,
    sun.drawing,
  );
  await root.compile();

  const start = options.start === undefined ? undefined : secondsOf(options.start);
  let ran = 0;
  const clockNow = () => (start === undefined ? secondsNow() : (start + ran) % 86_400);

  let layout: Layout | undefined;
  let shown = -1;
  let seed = 1;
  /** The turn of the view that no hand made. */
  let last = 0;
  let height = 0;
  let aspect = 0;

  /** Cuts the stones for the time and moves them into the next form, also `across` it. */
  const rebuild = (move: 'fly' | 'slide' | 'now', across = false) => {
    if (!layout) return;
    const { face, home } = layout;
    const [wide] = sizeOf(face.stacked);
    const minutes = Math.floor(clockNow() / 60);
    // Stones slide only over the time they already show
    const how = move === 'slide' && minutes !== shown ? 'fly' : move;
    shown = minutes;
    const next = how === 'slide' ? SLIDES[seed % SLIDES.length]! : 'burst';
    const pieces = piecesOf(Math.floor(minutes / 60) % 24, minutes % 60, face);
    const form = values.form === 'changing' ? next : values.form;
    sculpture.build(pieces, arrange(pieces, layout, form, ROUNDABOUT, across), {
      home,
      across: [face.center[0], (wide * face.scale) / 2],
      seed,
      move: how,
    });
    seed++;
  };

  const paletteNow = () => {
    if (values.palette !== 'hour') return values.palette;
    const hour = clockNow() / 3600;
    return HOURS.filter(([from]) => from <= hour).at(-1)![1];
  };
  const write = () => {
    const [paper, ink, accent] = PALETTES[paletteNow()].map((hex) => hexToRgb(hex));
    look.write({
      paper: paper!,
      ink: ink!,
      accent: accent!,
      spacing: (values.dots * Math.min(surface.height, surface.width * 1.6)) / HIGH,
      grow: values.grow,
    });
  };

  /** Fits the layout, the camera and the dots to the surface. */
  const fit = () => {
    if (surface.height === height && surface.width / surface.height === aspect) return;
    height = surface.height;
    aspect = surface.width / surface.height;
    const next = aspect < 0.95 ? LAYOUTS.tall : LAYOUTS.wide;
    const { goal } = view;
    const [wide, high] = next.frame;
    goal.distance = Math.max(high, wide / aspect) / 2 / Math.tan(FOV / 2);
    if (next !== layout) {
      const first = !layout;
      layout = next;
      goal.target.splice(0, 3, ...next.target);
      sun.hang(next.home, next.limits);
      rebuild(first ? 'now' : 'fly');
    }
    view.jump();
    write();
  };

  /** Seconds until the idle round may go on, or undefined while a hand is on the scene. */
  let stays: number | undefined = 0;
  /** It joins the clock wherever that is, once. */
  let fresh = true;
  /** How far the round was, or undefined where it stands still. */
  let round: number | undefined;
  /** Where the stone hung that the round takes out. */
  let stolen: Vec3 | undefined;
  /** How far round the camera should be by itself. */
  let turned = 0;
  const idle = (dt: number) => {
    if (stays === undefined) return;
    stays -= dt;
    const { leaves, out, waits, home, turns, returns, slides, clears, steals, lets, ends } = ROUND;
    const now = (clockNow() + leaves + out) % ends;
    // It goes on only where the sun hangs at home and the camera stands in the middle
    const midway = now > leaves && now < steals;
    if (round === undefined && !fresh && (stays > 0 || midway)) return;
    fresh = false;
    const before = round ?? now;
    round = now;
    const back = leaves + out + waits;
    // It drops home faster and faster, so the time comes at a stroke
    const drops = Math.min(Math.max((now - back) / home, 0), 1) ** 2;
    sun.swing((ease((now - leaves) / out) - drops) * layout!.swing);
    turned =
      ROUNDABOUT * (ease((now - turns[0]) / turns[1]) - ease((now - returns[0]) / returns[1]));
    const comes = (at: number) => before < at && now >= at;
    if (comes(slides)) rebuild('slide', true);
    if (comes(clears)) rebuild('slide');
    if (now < before) sculpture.hold(undefined);
    if (comes(steals)) {
      const stone = sculpture.first();
      stolen = sculpture.placeOf(stone).map((value) => value) as [number, number, number];
      sculpture.hold(stone);
    }
    if (stolen && now >= steals && now < lets) {
      const [x, y, z] = stolen;
      // As far as its shadow should go, and a little to and fro
      const goes = (1 - z / layout!.home[2]) * (1 + 0.16 * Math.sin((now - steals) * 7));
      sculpture.pull(x + layout!.steal[0] * goes, y + layout!.steal[1] * goes, z);
    }
    if (comes(lets)) sculpture.hold(undefined);
  };
  /** Stops the idle round, for `seconds` if given, with the time in full. */
  const rest = (seconds?: number) => {
    sun.swing(0);
    sculpture.hold(undefined);
    turned = 0;
    round = undefined;
    stolen = undefined;
    stays = seconds;
  };

  const ray = { origin: [0, 0, 0], direction: [0, 0, 1] };
  /** Where the pointer's ray meets the plane at `z`. */
  const pointAt = (x: number, y: number, z: number): [number, number] => {
    view.rayAt(x, y, ray);
    const far = (z - ray.origin[2]!) / ray.direction[2]!;
    return [ray.origin[0]! + ray.direction[0]! * far, ray.origin[1]! + ray.direction[1]! * far];
  };

  /** The finger's place, and where it went down. */
  const finger = { x: 0, y: 0, fromX: 0, fromY: 0 };
  /** The stone in hand, and its middle from the point under the finger. */
  let grabbed:
    | { readonly stone: number; readonly x: number; readonly y: number; readonly z: number }
    | undefined;
  let leads = false;

  const pointing = {
    press() {
      audio.wake();
      rest(STAYS);
      rebuild('fly');
    },
    drag(x, y, starts) {
      audio.wake();
      finger.x = x;
      finger.y = y;
      if (starts) {
        rest();
        finger.fromX = x;
        finger.fromY = y;
        leads = false;
        view.rayAt(x, y, ray);
        const stone = sun.hit(ray) ? undefined : sculpture.pick(ray);
        if (stone !== undefined) {
          sculpture.hold(stone);
          const [sx, sy, z] = sculpture.placeOf(stone);
          const [px, py] = pointAt(x, y, z);
          grabbed = { stone, x: sx - px, y: sy - py, z };
        }
      }
      leads ||= !grabbed && Math.hypot(x - finger.fromX, y - finger.fromY) > SLOP;
    },
    end() {
      grabbed = undefined;
      leads = false;
      rest(STAYS);
    },
  } satisfies Pointing;

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      dots: { label: 'dot spacing', min: 3, max: 14, step: 0.1 },
      grow: { label: 'shrink dots with light', min: 0, max: 1, step: 0.01 },
      drift: { label: 'drift', min: 0, max: 1.3, step: 0.01 },
      form: { options: ['changing', ...(Object.keys(FORMS) as Form[])] },
      palette: { options: ['hour', ...(Object.keys(PALETTES) as Palette[])] },
      sound: {},
    },
    write(key) {
      if (key === 'form') rebuild('slide');
      if (key !== 'sound' && height) write();
    },
    actions: { shuffle: () => rebuild('fly') },
    readouts: {
      time: () => {
        const minutes = Math.floor(clockNow() / 60);
        return `${two(Math.floor(minutes / 60))}:${two(minutes % 60)}`;
      },
    },
  };

  /** The tenth second of the clock that the stones last flew at. */
  let tenth = Math.floor(clockNow() / ROUND.ends);
  let turning = 0;
  return {
    view,
    settings,
    pointing,

    frame(frame: Frame) {
      const { dt } = frame;
      ran += dt;
      fit();
      idle(dt);
      const next = Math.floor(clockNow() / ROUND.ends);
      const flips = Math.floor(clockNow() / 60) !== shown;
      if (flips || (round !== undefined && next !== tenth)) rebuild('fly');
      if (flips) write();
      tenth = next;

      // The view turns by itself on top of the turns a hand makes
      turning += (turned - turning) * clock.ease(dt, 9);
      const sway = turning + SWAY * Math.sin(ran * 0.6) * (1 - turning / ROUNDABOUT);
      const { goal } = view;
      const hand = Math.min(Math.max(goal.yaw - last, -TURN), TURN);
      goal.yaw = Math.min(Math.max(hand + sway, -TURN), TURN);
      last = goal.yaw - hand;
      view.update(dt);
      if (grabbed) {
        const [px, py] = pointAt(finger.x, finger.y, grabbed.z);
        sculpture.pull(px + grabbed.x, py + grabbed.y, grabbed.z);
      } else if (leads) {
        sun.lead(...pointAt(finger.x, finger.y, layout!.home[2]));
      }

      sun.update(dt);
      const [hx, hy, hz] = layout!.home;
      const { center } = layout!.face;
      light.place(sun.position, Math.hypot(center[0] - hx, center[1] - hy, hz), layout!.wall);
      sculpture.update(dt, clockNow(), values.drift);
      beam.place(sun.position, sculpture.inHand());

      light.record(frame);
      scene.record(frame);
    },

    destroy: () => audio.destroy(),
  };
}
