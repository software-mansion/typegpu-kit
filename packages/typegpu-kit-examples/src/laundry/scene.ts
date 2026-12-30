import {
  bloom,
  cameras,
  clock,
  finish,
  lighting,
  meshPool,
  passes,
  shading,
  targets,
  text,
  tone,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAnimals } from './animals.ts';
import { createSound } from './audio.ts';
import { createCloth, STEP } from './cloth.ts';
import { createDay } from './day.ts';
import { createDrops } from './drops.ts';
import { createFabric } from './fabric.ts';
import { createFittings } from './fittings.ts';
import { layoutFor, type Layout } from './layout.ts';
import { PIECES } from './pieces.ts';
import { createPrints } from './prints.ts';
import { airOf, createSky, SUN } from './sky.ts';
import { createStreet } from './street.ts';
import { NONE, tailor } from './tailor.ts';
import { createTown } from './town.ts';
import { createWashing } from './washing.ts';
import { createWind } from './wind.ts';

const LIGHT = {
  sunDirection: SUN,
  sunIntensity: 7,
  sunColor: [1, 0.76, 0.47],
  skyTop: [0.5, 0.68, 1],
  skyBottom: [0.86, 0.56, 0.4],
  skyIntensity: 0.43,
  fogDensity: 0.006,
  fogFalloff: 0.05,
  fogStart: 6,
} as const;
/** Steps run before the first picture, so the washing already hangs. */
const SETTLED = 90;

/** The windows washing comes out of, one for each of the two front lines. */
const doorsOf = ({ ropes }: Layout) => ropes.slice(0, 2).map(({ y, z }) => [y - 0.5, z] as const);

/** Notifications pegged out as washing across a street, each a cloth the wind can take. */
export async function createScene(
  root: Scope,
  surface: Surface,
  options: { readonly font: text.Baked },
) {
  const values = {
    /** The breeze and the gusts, against an ordinary day's. */
    wind: 1,
    /** Do not disturb: the washing is taken in. */
    quiet: false,
    sound: true,
  };
  const pattern = tailor(PIECES);
  let layout = layoutFor(surface.width / surface.height);
  const noise = perlin2d.staticCache({ root, size: d.vec2u(128) });
  const wind = createWind(root);
  const cloth = createCloth(root, { pieces: PIECES, pattern, wind });
  const sound = root.add(createSound());
  const washing = createWashing({ cloth, pattern, layout, events: sound });
  const font = text.font(root, options.font);
  const prints = createPrints(root, font);
  const fabric = createFabric(root, { cloth, pattern, prints, washing });
  const drops = createDrops(root, cloth, STEP);
  const day = createDay({ washing, wind, sound, values });

  const view = cameras.orbit(root, {
    size: surface,
    target: [...layout.shots.open.target],
    distance: layout.shots.open.distance,
    yaw: layout.shots.open.yaw,
    pitch: layout.shots.open.pitch,
    fov: 0.72,
    far: 80,
    damping: 2.6,
  });
  const light = lighting.create(root, {
    shadow: { extent: 11, center: [0, 0.8, -1.2], size: 2048, reach: 16, filter: 9 },
    shading: { fog: shading.fogIn(airOf) },
    settings: LIGHT,
  });
  const pool = meshPool.create(root);
  const street = createStreet(root, { pool, doors: doorsOf(layout) });
  createTown(pool, street);
  const animals = createAnimals(pool, street);
  const signs = [
    { words: 'DO NOT\nDISTURB', side: -1, width: 0.62, height: 0.34 },
    { words: 'CLEAR ALL', side: 1, width: 0.88, height: 0.3 },
  ] as const;
  const fittings = createFittings(root, {
    pool,
    street,
    washing,
    font,
    signs,
    light: light.inject(),
  });

  const screen = targets.create(root, surface, {
    color: { format: 'rgba16float', samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
    hdr: { format: 'rgba16float', sampled: true },
  });
  const scene = passes
    .create(root, {
      color: screen.color,
      resolve: screen.hdr,
      depth: screen.depth,
      camera: view,
    })
    .pipe(light.inject())
    .pipe(noise.inject());
  scene.add(
    street.renderer,
    fabric.drawing,
    createSky(fabric.seconds),
    fittings.cords,
    fittings.lettering,
    drops.drawing,
  );
  light.shadow.add(street.renderer, fabric.caster);
  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.1 } });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    tone: tone.aces,
    settings: { vignette: 0.28, glowIntensity: 0.1, exposure: 0.95 },
  });

  const arrange = () => {
    street.arrange(layout.walls, doorsOf(layout));
    fittings.arrange(layout);
  };
  arrange();
  day.begin();
  await root.compile();
  const setup = root.createCommandEncoder();
  prints.record(setup);
  setup.submit();
  prints.shrink();

  const sim = clock.fixedStep({ step: STEP });
  const eye = d.vec3f();
  let stirred = 0;
  const shut = { doors: 0, rest: 0 };
  let time = 0;
  let settled = false;
  let grasping = false;

  const aimAt = (px: number, py: number) => view.rayAt(px, py, day.ray);
  /** Whether the pointer's ray meets a plate `width` by `height` around a point. */
  const hits = (at: readonly [number, number, number], width: number, height: number) => {
    const { origin, direction } = day.ray;
    const t = (at[2] - origin[2]!) / direction[2]!;
    const dx = origin[0]! + direction[0]! * t - at[0];
    const dy = origin[1]! + direction[1]! * t - at[1];
    return Math.abs(dx) < width / 2 && Math.abs(dy) < height / 2;
  };
  const catAt = () => {
    const { rope, x: along } = layout.cat;
    const line = washing.ropes.at(rope, along);
    return [line.x, line.y - 0.015, line.z] as const;
  };

  const pointing = {
    press(px, py) {
      day.touch();
      aimAt(px, py);
      const [shush, clear] = signs;
      const bird = day.mood.bird;
      const onSign = ({ side, width, height }: (typeof signs)[number]) => {
        const { x, y, z } = layout.signs;
        return hits([side * x, y, z], width + 0.1, height + 0.1);
      };
      if (onSign(clear)) {
        day.clearAll();
      } else if (onSign(shush)) {
        values.quiet = !values.quiet;
      } else if (hits(catAt(), 1.05, 0.6)) {
        day.wakeCat();
      } else if (bird.away === 0 && hits([bird.x, bird.y + 0.15, bird.z], 0.5, 0.4)) {
        day.startle();
      } else day.puff();
    },
    drag(px, py, start) {
      day.touch();
      aimAt(px, py);
      if (start) grasping = day.grab();
    },
    end() {
      day.release();
    },
  } satisfies Pointing;

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      wind: { min: 0, max: 2, step: 0.05 },
      quiet: { label: 'do not disturb', live: true },
      sound: {},
    },
    write(key) {
      if (key) day.touch();
      sound.setOn(values.sound);
    },
    actions: {
      'clear all': () => {
        day.touch();
        day.clearAll();
      },
    },
  };

  const pose = (frame: Frame) => {
    const { target, distance, yaw, pitch } = day.shot;
    const drift = Math.sin(time * 0.31);
    view.goal.target = [target[0] + drift * 0.05, target[1], target[2]];
    view.goal.distance = distance;
    view.goal.yaw = yaw + drift * 0.03;
    view.goal.pitch = pitch + Math.sin(time * 0.23) * 0.01;
    view.update(frame.dt);
    const { pose: now } = view;
    eye.x = now.target[0] + now.distance * Math.sin(now.yaw) * Math.cos(now.pitch);
    eye.y = now.target[1] + now.distance * Math.sin(now.pitch);
    eye.z = now.target[2] + now.distance * Math.cos(now.yaw) * Math.cos(now.pitch);
  };

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      time += frame.dt;
      const next = layoutFor(surface.width / surface.height);
      if (next !== layout) {
        layout = next;
        washing.arrange(next, !values.quiet && !day.emptied);
        if (values.quiet) washing.takeIn();
        settled = false;
        arrange();
      }
      pose(frame);

      const steps = settled ? sim.update(frame.dt) : SETTLED;
      const settling = !settled;
      settled = true;
      day.move(frame.dt);
      for (let i = 0; i < steps; i++) {
        day.step(STEP, settling);
        washing.step(STEP, day.blowing, day.held);
      }
      day.listen();
      stirred += (day.blowing - stirred) * Math.min(frame.dt * 6, 1);
      const swing = Math.min(frame.dt * 3, 1);
      const empty = washing.garments.every((g) => g.state === 'away');
      shut.rest += ((values.quiet ? 1 : 0) - shut.rest) * swing;
      shut.doors += ((values.quiet && empty ? 1 : 0) - shut.doors) * swing;
      street.shutter(shut);
      fittings.shush(values.quiet);
      wind.write(steps * STEP);
      const fresh = washing.write(eye, day.held);
      cloth.hand.write({
        at: day.hand,
        piece: day.held < 0 ? NONE : day.held,
        eye: d.vec3f(...(day.ray.origin as [number, number, number])),
        toward: d.vec3f(...(day.ray.direction as [number, number, number])),
        walls: layout.walls - 0.08,
      });
      fabric.write(time, day.mood.spinner);
      drops.write(washing.garments.map((g) => (g.state === 'hung' ? g.wet : 0)));
      fittings.write(day.gusting);
      const { bird, awake } = day.mood;
      animals.write(time, {
        cat: catAt(),
        awake,
        pigeon: [bird.x, bird.y, bird.z],
        facing: bird.facing,
        flying: bird.away > 0 ? 1 : 0,
        wind: stirred,
      });

      const compute = frame.encoder.beginComputePass();
      if (fresh) cloth.lay(compute);
      if (grasping) cloth.grasp(compute);
      grasping = false;
      drops.spawn(compute, frame);
      if (!settling) drops.drip(compute, steps);
      for (let i = 0; i < steps; i++) {
        cloth.step(compute);
        drops.step(compute);
      }
      drops.compact(compute, sim.ahead);
      compute.end();

      light.shadow.record(frame);
      scene.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
