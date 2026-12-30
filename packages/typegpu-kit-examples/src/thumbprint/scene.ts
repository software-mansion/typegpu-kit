import {
  bloom,
  cameras,
  clock,
  finish,
  passes,
  targets,
  text,
  tone,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d } from 'typegpu';
import type { Loaded } from '../assets.ts';
import type { Settings } from '../settings.ts';
import type { assets } from './assets.ts';
import { createSound } from './audio.ts';
import { createDay, lightAt } from './day.ts';
import { clamp, fly, smooth } from './flight.ts';
import { createGauge } from './gauge.ts';
import { createGrain } from './grain.ts';
import { CORE, PERIOD } from './grid.ts';
import { createLabels } from './labels.ts';
import { createPrint, kinds, type Kind } from './print.ts';
import { createProps } from './props.ts';
import { createStory } from './story.ts';
import { createSurface } from './surface.ts';
import { createTerrain } from './terrain.ts';
import { createWater, DAM, STEP } from './water.ts';

/** Depth of water in the last ring that unlocks. */
const FULL = 0.24;
/** Rounds of combing a second while a print grows, and to grow the first. */
const COMB = { rate: 1 / 180, first: 60 };
/** The width a finger digs, in world units. */
const DIG = 0.17;
/**
 * The dam gives way once this much water has leaned on it for `holds` seconds, or after `patience`
 * for a flood that found no way in. The breach opens to its width in `opens` seconds.
 */
const BURST = { depth: 0.13, holds: 0.55, patience: 8.5, opens: 0.7, width: 0.34 };

export async function createScene(root: Scope, surface: Surface, options: Loaded<typeof assets>) {
  const values = { print: 'surprise' as Kind | 'surprise', flood: 1, hills: 1, sound: 0.6 };

  const print = createPrint(root);
  const water = createWater(root, print);
  const day = createDay(root);
  const grain = createGrain(root);
  const land = createSurface(root, water, print, day);
  const props = createProps(root, { print, surface: land, day });
  const gauge = createGauge(root, land);
  const labels = createLabels(root, text.font(root, options.font));
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 0, 0],
    distance: 20,
    near: 0.2,
    far: 160,
    pitchRange: [-1.58, 1.58],
    distanceRange: [0.5, 100],
  });

  const screen = targets.create(root, surface, {
    color: { format: 'rgba16float', samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
    hdr: { format: 'rgba16float', sampled: true },
  });
  const scene = passes.create(root, {
    label: 'country',
    color: screen.color,
    resolve: screen.hdr,
    depth: screen.depth,
    camera: view,
  });
  scene.add(...createTerrain({ day, surface: land, grain }).drawings);
  scene.add(...props.drawings, labels.drawing);
  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.05 } });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    tone: tone.aces,
    settings: { vignette: 0.3, exposure: 0.86, glowIntensity: 0.12 },
  });
  await root.compile();

  const story = createStory();
  const sound = createSound();
  const steps = clock.fixedStep({ step: STEP, maxSteps: 40 });
  const combs = clock.fixedStep({ step: COMB.rate, maxSteps: 12 });
  let time = 0;
  let seed = 1;
  let fresh = true;
  let turn = 0;
  let open = 0;
  /** Seconds the flood has leaned on the dam. */
  let strain = 0;

  /** The finger on the surface, and where it last touched the land. */
  const finger = { x: 0.5, y: 0.6, down: false, moved: false };
  let touched: readonly [number, number] | undefined;
  let touch: readonly [number, number] = [0, 1];
  const lean: [number, number] = [0, 0];
  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
  const under = [0, 0, 0];
  const landAt = (height: number): readonly [number, number] | undefined => {
    view.rayAt(finger.x, finger.y, ray);
    const hit = cameras.hitHeight(ray, height, under);
    return hit ? [under[0]!, under[2]!] : undefined;
  };

  const choose = () => {
    seed = 1 + Math.random() * 90;
    turn++;
    const kind = values.print === 'surprise' ? kinds[turn % kinds.length]! : values.print;
    print.choose(kind, seed, Math.random, touch[0], touch[1]);
    combs.reset();
    gauge.reset();
    open = 0;
    strain = 0;
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      print: { label: 'print', options: ['surprise', ...kinds] },
      flood: { label: 'flood speed', min: 0.4, max: 1.8, step: 0.1 },
      hills: { label: 'hills', min: 0.4, max: 1.5, step: 0.05 },
      sound: { label: 'sound', min: 0, max: 1, step: 0.05 },
    },
    write() {
      sound.volume = values.sound;
    },
  };

  return {
    view,
    settings,
    pointing: {
      drag(x: number, y: number, start: boolean) {
        Object.assign(finger, { x, y, down: true, moved: !start });
        if (!start) return;
        touched = undefined;
        sound.press();
        const at = story.dive < 0.05 ? landAt(0) : undefined;
        touch = at ?? [0, 0];
        story.press();
      },
      end() {
        finger.down = false;
        story.release();
      },
    },

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 1 / 15);
      time += dt;
      story.update(dt);
      const { latest } = gauge;
      if (story.phase === 'held' && story.held > 2 && latest.depth > FULL) {
        story.unlock();
        sound.unlock();
      }
      const pass = frame.encoder.beginComputePass({ label: 'ridges, water and light' });
      if (fresh) {
        grain.bake(pass);
        print.choose('whorl', seed, Math.random, 0, 0);
        print.spread(100, 0.8);
        print.grow(pass, COMB.first);
        water.flow.write({ gate: 0, open: 0, drain: 0, plug: 0, stroke: d.vec4f(), dig: 0, seed, laid: 100, fill: 1, touch: d.vec2f() });
        water.lay(pass);
      }

      if (story.takePress()) choose();
      const growing = story.growing;
      if (growing) {
        print.spread(story.spread, story.held < 0.12 ? 0.35 : 0);
        print.grow(pass, combs.update(dt));
      }

      // Digging follows the finger over the land, once the view has come down to it
      let dig = 0;
      let stroke = d.vec4f();
      if (finger.down && finger.moved && story.phase === 'held' && story.dive > 0.85) {
        const at = landAt(-0.05);
        if (at && touched) {
          stroke = d.vec4f(touched[0], touched[1], at[0], at[1]);
          dig = DIG;
        }
        touched = at;
        finger.moved = false;
      } else if (story.phase === 'held') {
        const leaning = latest.outside > BURST.depth || story.held > BURST.patience;
        strain += leaning ? dt : 0;
        const breach = (strain - BURST.holds) / BURST.opens;
        if (breach > 0 && breach < 1.2) {
          const [x, z] = [Math.cos(DAM.angle) * PERIOD, Math.sin(DAM.angle) * PERIOD];
          stroke = d.vec4f(CORE.x + x * 0.8, CORE.y + z * 0.8, CORE.x + x * 1.6, CORE.y + z * 1.6);
          dig = BURST.width * (0.2 + 0.8 * clamp(breach));
        }
      }
      open = story.flooding ? open + dt : 0;
      water.flow.write({
        gate: story.flooding ? 6 : 0,
        open: 0.35 + open * 3,
        drain: story.draining ? 0.07 : 0,
        plug: story.draining ? 0.5 : 0,
        stroke,
        dig,
        seed,
        laid: fresh ? 100 : story.spread - 0.6,
        fill: fresh ? 1 : 0,
        touch: d.vec2f(touch[0], touch[1]),
      });
      if (growing) water.lay(pass);
      if (dig > 0) water.dig(pass);
      water.step(pass, steps.update(dt * 1.35 * values.flood));

      const unlocked = story.unlocked;
      const hour = lightAt(story.hour);
      const beam = clamp(unlocked / 0.3) * clamp(story.dive * 2.5) * (0.12 + 0.88 * hour.night);
      day.uniform.write({
        ...hour,
        time,
        swept: Math.max(0, unlocked - 0.15) * 3.6,
        beam,
        touch: d.vec2f(touch[0], touch[1]),
        front: story.front,
        relief: story.relief,
        hills: values.hills,
        glyph: 1,
        pulse: story.pulse,
        kindled: smooth((0.86 - story.dive) / 0.5) * hour.night,
      });
      land.record(pass, dt);
      if (growing || fresh) props.place(pass, seed);
      else props.record(pass, dt);
      gauge.record(pass);
      pass.end();
      gauge.capture(frame);
      fresh = false;

      const [towardsX, towardsY] = finger.down ? [finger.x * 2 - 1, finger.y * 2 - 1] : [0, 0];
      const ease = clock.ease(dt, 2.5);
      lean[0] += (towardsX - lean[0]) * ease;
      lean[1] += (towardsY - lean[1]) * ease;
      fly(view.goal, story.held, story.dive, view.aspect, lean);
      view.jump();
      labels.write({ clock: story.clock, hint: story.hint, alpha: clamp(1 - story.dive * 3.4) });
      sound.update(
        story.flooding || story.draining ? clamp(latest.speed * 1.1) * clamp(story.dive) : 0,
        story.phase === 'held' ? Math.sin(Math.PI * clamp(story.held / 2)) : 0,
      );

      scene.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
    destroy: () => sound.destroy(),
  };
}
