import {
  bloom,
  finish,
  targets,
  text,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createSound } from './audio.ts';
import { createBowl, DROPS, FEEDERS } from './bowl.ts';
import { createFeeding } from './feeding.ts';
import { createTag } from './tag.ts';
import {
  apply,
  bearing,
  carry,
  CORNER,
  lane,
  inverse,
  settle,
  SIDE,
  slide,
  chain,
  type Complex,
  type Move,
  type Tile,
} from './plane.ts';

const HDR = 'rgba16float';
/** The bowl's radius as a share of the surface's shorter side. */
const FILL = 0.45;
/** Seconds from one meal to the next, and how fast and long the bowl rushes along before each. */
const ROUND = 7;
const DASH = { speed: 2.6, seconds: 1.9 };
/** Seconds after a touch until the bowl drifts and feeds itself again. */
const REST = 3.5;
/** A whole number of every fin's strokes, so the count can start over. */
const BEATS = 20 * Math.PI;
const packed = ({ a, b }: Move) => d.vec4f(a[0], a[1], b[0], b[1]);

export interface SceneOptions {
  /** The tag's font. */
  readonly font: Baked;
}

/** A goldfish bowl with a hyperbolic plane of goldfish in it. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const values = { speed: 0.42, drift: 0.36, lanes: 0.6, meals: true, sound: true };
  const screen = targets.create(root, surface, { hdr: { format: HDR, sampled: true } });
  const tag = createTag(root, text.font(root, options.font));
  const bowl = createBowl(root, { format: HDR, tag });
  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.1, knee: 0.4 } });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    settings: { glowIntensity: 0.07, vignette: 0.22 },
  });
  const sound = root.add(createSound());
  const feeding = createFeeding({ fish: FEEDERS, drops: DROPS });
  await root.compile();

  let radius = 1;
  let centre: Complex = [0, 0];
  const fit = () => {
    const { width, height } = screen;
    radius = Math.min(width, height) * FILL;
    const wide = width / height > 1.45;
    const tall = height / width > 1.35;
    // The tag lies beside the bowl on a wide surface, below it on a tall one
    centre = [width * (wide ? 0.595 : 0.5), height * (tall ? 0.44 : 0.5)];
    const free = (wide ? centre[0] : height - centre[1]) / radius - 1.07;
    const half = wide ? Math.min(free * 0.47, 0.52) : Math.min(free * 0.6, 0.52);
    const at = wide ? d.vec2f(-1.06 - free / 2, -0.5) : d.vec2f(-0.35, -1.16 - free / 2);
    bowl.layout.write({
      size: d.vec2f(width, height),
      centre: d.vec2f(...centre),
      radius,
      tag: d.vec3f(at, wide || tall ? half : 0),
    });
  };
  fit();

  // Opens where the red-capped lane crosses the gold one, and swims along with the red caps
  const corner = (5 * Math.PI) / 6;
  let tile: Tile = {
    move: slide([CORNER * Math.cos(corner), CORNER * Math.sin(corner)]),
    sides: 0,
  };
  /** Where the water drifts, on the disk. A straight line there is a geodesic of the water. */
  let course = bearing(lane(tile, 3)) + Math.PI;
  let time = 0;
  let beat = 0;
  let swum = 0;
  let rested = REST;
  let meal = 1.7;
  let held: Complex | undefined;
  /** How far a released drag still carries the water, a second. */
  let coast: Complex = [0, 0];

  const glide = (move: Move) => {
    tile = settle({ move: chain(inverse(move), tile.move), sides: tile.sides }, [0, 0]);
    feeding.carry(move);
  };

  /** A point of the surface on the disk, held inside the rim. */
  const diskAt = (x: number, y: number): Complex => {
    const at: Complex = [
      (x * screen.width - centre[0]) / radius,
      (centre[1] - y * screen.height) / radius,
    ];
    const far = Math.hypot(...at);
    const most = Math.min(1, 0.94 / Math.max(far, 1e-6));
    return [at[0] * most, at[1] * most];
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      speed: { label: 'swimming', min: 0, max: 1.2, step: 0.01 },
      drift: { min: 0, max: 0.6, step: 0.01 },
      lanes: { min: 0, max: 1, step: 0.01 },
      meals: { label: 'feeds itself' },
      sound: {},
    },
    actions: { feed: () => feeding.drop([0, 0], tile, swum, beat) },
  };

  let pulled: Complex = [0, 0];
  const pointing: Pointing = {
    press(x, y) {
      rested = 0;
      coast = [0, 0];
      if (values.sound) sound.plop();
      feeding.drop(diskAt(x, y), tile, swum, beat);
    },
    drag(x, y, start) {
      const to = diskAt(x, y);
      if (!start && held) {
        const move = carry(held, to);
        const middle = apply(move, [0, 0]);
        glide(move);
        pulled = [pulled[0] + middle[0], pulled[1] + middle[1]];
      }
      held = to;
      rested = 0;
    },
    end() {
      held = undefined;
      if (Math.hypot(...coast) > 0.1) course = Math.atan2(coast[1], coast[0]);
    },
  };

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      if (screen.fit()) fit();
      const { dt } = frame;
      time += dt;
      beat = (beat + dt * (4 + values.speed * 12)) % BEATS;
      swum = (swum + dt * values.speed) % SIDE;
      if (feeding.update(dt, dt * values.speed) && values.sound) sound.nibble();

      if (held || pulled[0] !== 0 || pulled[1] !== 0) {
        if (dt > 0) {
          const ease = 1 - Math.exp(-dt * 14);
          coast = [
            coast[0] + (pulled[0] / dt - coast[0]) * ease,
            coast[1] + (pulled[1] / dt - coast[1]) * ease,
          ];
        }
        pulled = [0, 0];
      } else {
        rested += dt;
        const slow = Math.exp(-dt * 2.2);
        coast = [coast[0] * slow, coast[1] * slow];
        const wake = Math.min(1, Math.max(0, rested - REST * 0.4));
        // It rushes along the lane before a meal, then goes with the fish
        const dash = Math.min(1, Math.max(0, 1 - Math.max(0, meal) / DASH.seconds));
        const rush = values.drift * (1 + DASH.speed * 2 * Math.sin(dash * Math.PI) ** 2);
        const go: Complex = [
          (coast[0] + (Math.cos(course) * rush * wake) / 2) * dt,
          (coast[1] + (Math.sin(course) * rush * wake) / 2) * dt,
        ];
        const most = Math.min(1, 0.2 / Math.max(Math.hypot(...go), 1e-9));
        glide(slide([go[0] * most, go[1] * most]));
        meal -= dt;
        if (rested > REST && meal < 0 && values.meals) {
          meal = ROUND;
          const at = time * 2.4;
          feeding.drop([0.2 * Math.cos(at), 0.2 * Math.sin(at)], tile, swum, beat);
        }
      }

      const blank = { now: d.vec4f(), home: d.vec4f(), name: 0, beat: 0 };
      bowl.water.write({
        view: packed(tile.move),
        sides: tile.sides,
        feeders: feeding.fish.length,
        swum,
        beat,
        time,
        lanes: values.lanes,
        drops: Array.from({ length: DROPS }, (_, i) => {
          const drop = feeding.drops[i];
          return drop ? d.vec4f(drop.at[0], drop.at[1], drop.age, drop.size) : d.vec4f(0, 0, 99, 0);
        }),
        fish: Array.from({ length: FEEDERS }, (_, i) => {
          const one = feeding.fish[i];
          if (!one) return blank;
          const { name, now } = one;
          return { now: packed(now), home: packed(feeding.home(one)), name, beat: one.beat };
        }),
      });

      tag.record(frame);
      const pass = frame.encoder.beginRenderPass({ colorAttachments: { view: screen.hdr.view } });
      bowl.draw(pass);
      pass.end();
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
