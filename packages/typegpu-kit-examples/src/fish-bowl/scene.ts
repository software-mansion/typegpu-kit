import { bloom, finish, targets, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createBowl, DROPS, FEEDERS } from './bowl.ts';
import { createFeeding } from './feeding.ts';
import { carry, inverse, settle, SIDE, slide, STILL, chain, type Complex, type Move, type Tile } from './plane.ts';

const HDR = 'rgba16float';
/** The bowl's radius as a share of the surface's shorter side. */
const FILL = 0.435;
/** Seconds after a touch until the bowl drifts and feeds itself again. */
const REST = 3.5;
const packed = ({ a, b }: Move) => d.vec4f(a[0], a[1], b[0], b[1]);

/** A goldfish bowl with a hyperbolic plane of goldfish in it. */
export async function createScene(root: Scope, surface: Surface) {
  const values = { speed: 0.3, drift: 0.16, lanes: 0.35, meals: true };
  const screen = targets.create(root, surface, { hdr: { format: HDR, sampled: true } });
  const bowl = createBowl(root, { format: HDR });
  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.1, knee: 0.4 } });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    settings: { glowIntensity: 0.07, vignette: 0.22 },
  });
  const feeding = createFeeding({ fish: FEEDERS, drops: DROPS });
  await root.compile();

  let radius = 1;
  let centre: Complex = [0, 0];
  const fit = () => {
    const { width, height } = screen;
    radius = Math.min(width, height) * FILL;
    centre = [width / 2, height / 2];
    bowl.layout.write({ size: d.vec2f(width, height), centre: d.vec2f(...centre), radius });
  };
  fit();

  let tile: Tile = { move: STILL, sides: 0 };
  let time = 0;
  let beat = 0;
  let swum = 0;
  let rested = REST;
  let meal = 1.1;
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
    },
    actions: { feed: () => feeding.drop([0, 0], tile, swum, beat) },
  };

  let pulled: Complex = [0, 0];
  const pointing: Pointing = {
    press(x, y) {
      rested = 0;
      coast = [0, 0];
      feeding.drop(diskAt(x, y), tile, swum, beat);
    },
    drag(x, y, start) {
      const to = diskAt(x, y);
      if (!start && held) {
        glide(carry(held, to));
        pulled = [pulled[0] + to[0] - held[0], pulled[1] + to[1] - held[1]];
      }
      held = to;
      rested = 0;
    },
    end() {
      held = undefined;
    },
  };

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      if (screen.fit()) fit();
      const { dt } = frame;
      time += dt;
      beat += dt * (4 + values.speed * 12);
      swum = (swum + dt * values.speed) % SIDE;

      if (held) {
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
        const angle = -0.6 + time * 0.11;
        const go: Complex = [
          (coast[0] + Math.cos(angle) * values.drift * wake) * dt,
          (coast[1] + Math.sin(angle) * values.drift * wake) * dt,
        ];
        const most = Math.min(1, 0.2 / Math.max(Math.hypot(...go), 1e-9));
        glide(slide([go[0] * most, go[1] * most]));
        meal -= dt;
        if (rested > REST && meal < 0 && values.meals) {
          meal = 6.5;
          const at = time * 2.4;
          feeding.drop([0.2 * Math.cos(at), 0.2 * Math.sin(at)], tile, swum, beat);
        }
      }
      feeding.update(dt, dt * values.speed);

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

      const pass = frame.encoder.beginRenderPass({ colorAttachments: { view: screen.hdr.view } });
      bowl.draw(pass);
      pass.end();
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
