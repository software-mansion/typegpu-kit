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
import { createAudio } from './audio.ts';
import { piecesOf, sizeOf, type Face } from './digits.ts';
import { FORMS, type Form } from './forms.ts';
import { createLight, Look } from './light.ts';
import { createRoom } from './room.ts';
import { createSculpture } from './sculpture.ts';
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

interface Layout {
  readonly face: Face;
  /** Where the sun hangs when the shadow tells the time. */
  readonly home: Vec3;
  /** The shares of the way from the sun to the wall the stones hang between. */
  readonly reach: readonly [near: number, far: number];
  readonly limits: { left: number; right: number; low: number; high: number };
  /** What the camera looks at, and the width and height of the wall it keeps in view. */
  readonly target: Vec3;
  readonly frame: readonly [width: number, height: number];
  readonly yaw: number;
  /** Radians the sun swings by itself. */
  readonly swing: number;
}

/** The time in one row, and for a narrow screen in two. */
const LAYOUTS: { readonly wide: Layout; readonly tall: Layout } = {
  wide: {
    face: { center: [0.95, 1.95], scale: 1.16, stacked: false },
    home: [-2.5, 4.9, 5.8],
    reach: [0.25, 0.6],
    limits: { left: -4, right: 4, low: 0.6, high: 5.8 },
    target: [0.25, 3.35, 0],
    frame: [11.8, 7.8],
    yaw: 0.06,
    swing: 0.36,
  },
  tall: {
    face: { center: [0.1, 4.2], scale: 1.28, stacked: true },
    home: [-1.2, 10.3, 5.8],
    reach: [0.18, 0.5],
    limits: { left: -2, right: 2, low: 1, high: 11 },
    target: [0, 5.9, 0],
    frame: [5.6, 13],
    yaw: 0.06,
    swing: 0.2,
  },
};

const FOV = 0.5;
const PITCH = -0.06;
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
 * The idle round, in seconds. The sun leaves, waits and comes home. Then the camera swings round
 * while the stones slide into another form over a shadow that stands still, and back.
 */
const ROUND = {
  leaves: 0.7,
  out: 0.6,
  waits: 0.35,
  home: 0.7,
  slides: [2.9, 5.5],
  turns: [2.7, 1.9],
  returns: [5.4, 1.9],
  ends: 8.4,
} as const;
/** How far the camera swings round in the idle round, and sways at rest, in radians. */
const ROUNDABOUT = -0.42;
const SWAY = 0.03;

/** World units the stones keep above the time, as the camera sees them at rest. */
const GAP = 0.44;
/** Returns the shares of the way to the wall that stones may hang at, clear of the time below. */
function reachOf({ home, face, target, frame, reach: [near, far] }: Layout) {
  const distance = frame[1] / 2 / Math.tan(FOV / 2);
  const eye = target[1] + Math.sin(PITCH) * distance;
  const top = face.center[1] + (sizeOf(face.stacked)[1] * face.scale) / 2 + GAP;
  return (y: number) => {
    /** Height on the wall that the eye sees a stone in front of. */
    const seen = (share: number) =>
      eye +
      ((home[1] + (y - home[1]) * share - eye) * distance) / (distance - home[2] * (1 - share));
    let most = far;
    while (most > near + 0.05 && seen(most) < top) most -= 0.01;
    return [near, most] as const;
  };
}

export async function createScene(root: Scope, surface: Surface, options: Options = {}) {
  const values = {
    dots: 5,
    grow: 0.4,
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
    yaw: LAYOUTS.wide.yaw,
    pitch: PITCH,
    fov: FOV,
    near: 0.5,
    far: 120,
    pitchRange: [-0.16, 0.7],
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

  light.pass.add(sculpture.casting);
  const scene = passes.create(root, {
    color: screen.color,
    resolve: surface,
    depth: screen.depth,
    camera: view,
    shared: light.shared,
  });
  scene.add(sculpture.drawing, sculpture.outline, createRoom(light.print), sun.drawing);
  await root.compile();

  const start = options.start === undefined ? undefined : secondsOf(options.start);
  let ran = 0;
  const clockNow = () => (start === undefined ? secondsNow() : (start + ran) % 86_400);

  let layout: Layout | undefined;
  let shown = -1;
  let seed = 1;
  const forms = Object.keys(FORMS) as Form[];
  let height = 0;
  let aspect = 0;

  const formNow = (): Form =>
    values.form === 'changing' ? forms[seed % forms.length]! : values.form;

  /** Cuts the stones for the time and moves them into the next form. */
  const rebuild = (move: 'fly' | 'slide' | 'now') => {
    const { face, home } = layout!;
    const [wide, high] = sizeOf(face.stacked);
    const minutes = Math.floor(clockNow() / 60);
    // Stones slide only over the time they already show
    const how = move === 'slide' && minutes !== shown ? 'fly' : move;
    shown = minutes;
    sculpture.build(piecesOf(Math.floor(minutes / 60) % 24, minutes % 60, face), {
      home,
      reach: reachOf(layout!),
      at: [...face.center, (wide * face.scale) / 2, (high * face.scale) / 2],
      form: formNow(),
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
      goal.yaw = next.yaw;
      sun.hang(next.home, next.limits);
      rebuild(first ? 'now' : 'fly');
    }
    view.jump();
    write();
  };

  /** Seconds into the idle round, or undefined while a hand is on the scene. */
  let round: number | undefined = 0;
  /** How far round the camera should be by itself. */
  let turned = 0;
  const idle = (dt: number) => {
    if (round === undefined) return;
    const before = round;
    round += dt;
    const { leaves, out, waits, home, slides, turns, returns, ends } = ROUND;
    const back = leaves + out + waits;
    const away = ease((round - leaves) / out) - ease((round - back) / home);
    sun.swing(away * layout!.swing);
    turned =
      ROUNDABOUT * (ease((round - turns[0]) / turns[1]) - ease((round - returns[0]) / returns[1]));
    if (slides.some((at) => before < at && round! >= at)) rebuild('slide');
    if (round > ends) round = 0;
  };
  /** Starts the idle round again, with the time in full first. */
  const rest = () => {
    sun.swing(0);
    round = 0;
  };

  const ray = { origin: [0, 0, 0], direction: [0, 0, 1] };
  /** Where the pointer's ray meets the plane at `z`. */
  const pointAt = (x: number, y: number, z: number): [number, number] => {
    view.rayAt(x, y, ray);
    const far = (z - ray.origin[2]!) / ray.direction[2]!;
    return [ray.origin[0]! + ray.direction[0]! * far, ray.origin[1]! + ray.direction[1]! * far];
  };

  /** The stone in hand, and where the hand took it. */
  let grabbed:
    | { readonly stone: number; readonly x: number; readonly y: number; readonly z: number }
    | undefined;

  const pointing = {
    press() {
      audio.wake();
      rebuild('fly');
      rest();
    },
    drag(x, y, starts) {
      audio.wake();
      round = undefined;
      turned = 0;
      if (starts) {
        view.rayAt(x, y, ray);
        const stone = sculpture.pick(ray);
        if (stone !== undefined) {
          const z = sculpture.depthOf(stone);
          const [px, py] = pointAt(x, y, z);
          grabbed = { stone, x: px, y: py, z };
          sculpture.hold(stone);
          sun.swing(0);
        }
      }
      if (grabbed) {
        const [px, py] = pointAt(x, y, grabbed.z);
        sculpture.pull(px - grabbed.x, py - grabbed.y, 0);
      } else {
        sun.lead(...pointAt(x, y, layout!.home[2]));
      }
    },
    end() {
      grabbed = undefined;
      sculpture.hold(undefined);
      rest();
    },
  } satisfies Pointing;

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      dots: { label: 'dot spacing', min: 3, max: 14, step: 0.1 },
      grow: { label: 'shrink dots with light', min: 0, max: 1, step: 0.01 },
      drift: { label: 'drift', min: 0, max: 1.3, step: 0.01 },
      form: { options: ['changing', ...forms] },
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

  let turning = 0;
  let last = 0;
  return {
    view,
    settings,
    pointing,

    frame(frame: Frame) {
      const { dt } = frame;
      ran += dt;
      fit();
      idle(dt);
      if (Math.floor(clockNow() / 60) !== shown) {
        rebuild('fly');
        write();
      }

      // The view turns by itself on top of the turns a hand makes
      turning += (turned - turning) * clock.ease(dt, 5);
      const sway = turning + SWAY * Math.sin(ran * 0.6);
      const { goal } = view;
      goal.yaw = Math.min(Math.max(goal.yaw + sway - last, -TURN), TURN);
      last = sway;
      view.update(dt);

      sun.update(dt);
      const [hx, hy, hz] = layout!.home;
      const { center } = layout!.face;
      light.place(sun.position, Math.hypot(center[0] - hx, center[1] - hy, hz));
      sculpture.update(dt, clockNow(), values.drift);

      light.record(frame);
      scene.record(frame);
    },

    destroy: () => audio.destroy(),
  };
}
