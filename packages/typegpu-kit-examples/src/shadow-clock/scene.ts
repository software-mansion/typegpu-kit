import { cameras, passes, targets, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { hexToRgb } from '@typegpu/color';

import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { piecesOf, sizeOf, type Face } from './digits.ts';
import { FORMS, type Form, type Reach } from './forms.ts';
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
  /** How far along their rays the stones may hang. */
  readonly reach: Reach;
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
    home: [-2.55, 5.0, 5.8],
    reach: { near: 0.26, far: 0.54, lower: 0.15 },
    limits: { left: -4, right: 4, low: 0.6, high: 5.8 },
    target: [0.25, 3.25, 0],
    frame: [11.6, 7.6],
    yaw: 0.06,
    swing: 0.5,
  },
  tall: {
    face: { center: [0.1, 4.2], scale: 1.28, stacked: true },
    home: [-1.2, 10.3, 5.8],
    reach: { near: 0.2, far: 0.38, lower: 0.12 },
    limits: { left: -2, right: 2, low: 1, high: 11 },
    target: [0, 5.9, 0],
    frame: [5.6, 13],
    yaw: 0.06,
    swing: 0.24,
  },
};

const FOV = 0.5;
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

/** The idle round, in seconds: when the sun leaves, is farthest, and is on its way home again. */
const ROUND = { length: 11, first: 0.8, leaves: 0.75, back: 1.5, out: 0.7, home: 0.9 };

export async function createScene(root: Scope, surface: Surface, options: Options = {}) {
  const values = {
    dots: 4.6,
    grow: 0.35,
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
    pitch: -0.06,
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

  /** Cuts the stones for the time and sends them there. */
  const rebuild = (now = false) => {
    const { face, home, reach } = layout!;
    const [wide, high] = sizeOf(face.stacked);
    const minutes = Math.floor(clockNow() / 60);
    shown = minutes;
    sculpture.build(piecesOf(Math.floor(minutes / 60) % 24, minutes % 60, face), {
      home,
      reach,
      at: [...face.center, (wide * face.scale) / 2, (high * face.scale) / 2],
      form: formNow(),
      seed,
      now,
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
      rebuild(first);
    }
    view.jump();
    write();
  };

  /** Seconds into the idle round, or undefined while a hand is on the scene. */
  let round: number | undefined = 0;
  let shuffled = false;
  const idle = (dt: number) => {
    if (round === undefined) return;
    const before = round;
    round += dt;
    const { first, out, leaves, back, home, length } = ROUND;
    const t = round - first;
    if (t >= 0) {
      const away = ease(t / out) * (1 - ease((t - leaves - 0.4) / home));
      sun.swing(t < leaves + 0.4 + home ? away * layout!.swing : 0);
      if (!shuffled && t > 0.45 && before - first <= 0.45 + dt) {
        rebuild();
        shuffled = true;
      }
    } else {
      sun.swing(0);
    }
    if (round > length + back) {
      round = 0;
      shuffled = false;
    }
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
      rebuild();
      sun.swing(0);
      round = 0;
      shuffled = false;
    },
    drag(x, y, starts) {
      audio.wake();
      round = undefined;
      if (starts) {
        view.rayAt(x, y, ray);
        const stone = sculpture.pick(ray);
        if (stone !== undefined) {
          const z = sculpture.centerOf(stone)[2];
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
      sun.swing(0);
      round = 0;
      shuffled = false;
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
      if (key === 'form') rebuild();
      if (key !== 'sound' && height) write();
    },
    actions: { shuffle: () => rebuild() },
    readouts: {
      time: () => {
        const minutes = Math.floor(clockNow() / 60);
        return `${two(Math.floor(minutes / 60))}:${two(minutes % 60)}`;
      },
    },
  };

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
        rebuild();
        write();
      }

      // The view sways a little by itself, on top of the turns a hand makes
      const sway = 0.05 * Math.sin(ran * 0.35);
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
