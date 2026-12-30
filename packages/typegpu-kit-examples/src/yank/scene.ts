import {
  ao,
  bloom,
  cameras,
  clock,
  finish,
  passes,
  readback,
  targets,
  text,
  tone,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d, std } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createBodies, createSolver } from './bodies.ts';
import { createCloth, HANDLE } from './cloth.ts';
import { createDirector } from './director.ts';
import { createFaces } from './faces.ts';
import { createIcons } from './icons.ts';
import { createScreen } from './screen.ts';
import { COUNT, DOCK, PLAYERS, STEPS, type V3 } from './stage.ts';
import { createStudio } from './studio.ts';
import { createVeil } from './veil.ts';
import { createPrint, SETS, WALLPAPERS } from './wallpapers.ts';

export interface SceneOptions {
  /** The font of the labels and the score, as `text.font` takes it. */
  readonly font: Baked;
}

/** What each fabric rubs, folds and shines like. */
const FABRICS = {
  silk: { slip: 0.2, drape: 1, air: 7, rough: 0.42, sheen: 1, weave: 1 },
  cotton: { slip: 0.32, drape: 0.5, air: 5, rough: 0.72, sheen: 0.35, weave: 1.7 },
  velvet: { slip: 0.5, drape: 0.8, air: 6, rough: 0.9, sheen: 1.5, weave: 1.2 },
} as const;
type Fabric = keyof typeof FABRICS;

/** The camera at rest, and what a yank adds to it. */
const SHOT = {
  rest: { yaw: 0.4, pitch: 0.74, distance: 4.15 },
  yank: { yaw: 0.16, pitch: -0.3, distance: -0.55 },
  target: [0.02, -0.03, 0.06],
  fov: 0.52,
} as const;
/** Steps that settle the first cloth before the first picture. */
const SETTLE = 260;
/** A body leaning past this no longer stands: the cosine of its lean. */
const STANDS = 0.86;

/** The tablecloth trick: a phone's wallpaper as a real cloth, and its icons standing on it. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const values = {
    fabric: 'silk' as Fabric,
    /** Speed of the idle hand's yank, in metres per second. */
    pull: 7,
    /** How fast time runs during a yank. */
    slow: 0.1,
  };

  const view = cameras.orbit(root, {
    size: surface,
    ...SHOT.rest,
    target: [...SHOT.target],
    fov: SHOT.fov,
    near: 0.2,
    far: 40,
    pitchRange: [0.12, 1.45],
    distanceRange: [1.6, 12],
    damping: 5,
  });
  const screen = targets.create(root, surface, {
    color: { format: 'rgba16float', samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
    hdr: { format: 'rgba16float', sampled: true },
  });
  const early = targets.create(root, surface, {
    depth: { format: 'depth32float', scale: 0.5, sampled: true },
  });
  const prepass = passes.create(root, { camera: view, depth: early.depth, label: 'prepass' });
  const occlusion = ao.create(root, {
    camera: view,
    depth: early.depth,
    settings: { radius: 0.11, power: 1.9 },
  });

  const sans = text.font(root, options.font);
  const studio = createStudio(root);
  const bodies = createBodies(root);
  const cloth = createCloth(root, bodies);
  const solver = createSolver(root, bodies, cloth);
  const print = createPrint(root, sans);
  const faces = createFaces(root, sans);
  const glass = createScreen(root, sans);
  const veil = createVeil(root, cloth, studio, print);
  const icons = createIcons(root, { surface, bodies, faces, screen: glass });

  const under = passes
    .create(root, {
      color: icons.mirror.color,
      depth: icons.mirror.depth,
      camera: view,
      label: 'mirror',
      shared: [faces.sheet],
    })
    .pipe(studio.fill);
  under.add(icons.mirrored);
  const scene = passes
    .create(root, {
      camera: view,
      color: screen.color,
      depth: screen.depth,
      resolve: screen.hdr,
      shared: [occlusion, faces.sheet, print.sheet, glass.sheet, icons.mirror.color],
    })
    .pipe(studio.fill);
  scene.add(icons.drawing, veil.drawing, veil.handle, studio.floor, studio.backdrop);
  prepass.add(icons.drawing, veil.drawing, studio.floor);
  studio.light.shadow?.add(icons.drawing, veil.drawing, veil.handle);

  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.4, knee: 0.6 } });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    tone: tone.aces,
    settings: { exposure: 0.92, glowIntensity: 0.1, vignette: 0.32 },
  });

  const seen = readback.create(root, bodies.buffer, { hz: 60 });
  const sim = clock.fixedStep({ step: 1 / STEPS, maxSteps: 24 });
  const director = createDirector(values);
  await root.compile();

  let fresh = true;
  let standing: number = PLAYERS;
  let time = 0;
  let lit = 0;
  let wallpaper = 0;
  /** What the shot adds to the camera now, and what it added last frame. */
  let shot = 0;
  const gust = d.vec3f();

  const dress = () => {
    const name = WALLPAPERS[wallpaper % WALLPAPERS.length]!;
    const { rough, sheen, weave } = FABRICS[values.fabric];
    studio.set.write({ ...SETS[name], wallpaper: wallpaper % WALLPAPERS.length, rough, sheen, weave });
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      fabric: { options: ['silk', 'cotton', 'velvet'] },
      pull: { label: 'idle yank (m/s)', min: 0.5, max: 10, step: 0.1 },
      slow: { label: 'slow motion', min: 0.05, max: 1, step: 0.01 },
    },
    write() {
      dress();
    },
    actions: { 'next wallpaper': () => director.next() },
    readouts: {
      standing: () => `${standing} of ${PLAYERS}`,
      speed: () => `${director.speed.toFixed(1)} m/s`,
    },
  };

  const ray: { origin: V3; direction: V3 } = { origin: [0, 0, 0], direction: [0, 0, 1] };
  const grip: V3 = [0, 0, 0];
  /** Where the pointer's ray meets the glass, kept within reach. */
  const reach = (x: number, y: number) => {
    view.rayAt(x, y, ray);
    const found = cameras.hitHeight(ray, 0, grip, { grazing: 0.05 }) !== undefined;
    grip[0] = Math.min(Math.max(grip[0], -4), 4);
    grip[2] = Math.min(Math.max(grip[2], -4), 4);
    return found;
  };
  const pointing: Pointing = {
    press() {
      if (director.phase === 'after' || director.phase === 'slack') director.next();
    },
    drag(x, y, start) {
      if (!reach(x, y)) return;
      if (start) director.grab([...ray.origin], [...ray.direction], [...grip]);
      else director.drag(grip);
    },
    end() {
      director.letGo();
    },
  };

  /** Moves the camera down and in as the cloth goes, on top of the reader's own orbit. */
  const film = (dt: number) => {
    const { phase, since } = director;
    const near = phase === 'whip' || (phase === 'after' && since < 2.6) ? 1 : 0;
    const before = shot;
    shot += (near - shot) * clock.ease(dt, near ? 1.7 : 1.3);
    const step = shot - before;
    view.goal.yaw += SHOT.yank.yaw * step;
    view.goal.pitch += SHOT.yank.pitch * step;
    view.goal.distance += SHOT.yank.distance * step * fit;
  };
  /** How much farther the eye stands in a narrow picture. */
  let fit = 1;
  const frameUp = () => {
    const wanted = Math.max(1, 1.12 / (surface.width / surface.height));
    if (wanted === fit) return;
    view.goal.distance *= wanted / fit;
    fit = wanted;
    view.jump();
  };

  return {
    view,
    settings,
    pointing,

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 0.1);
      time += dt;
      frameUp();
      const { take, stack, turnedOver } = director.update(dt);
      if (turnedOver) {
        wallpaper++;
        dress();
      }
      film(dt);
      view.update(dt);

      const latest = seen.take();
      if (latest) {
        standing = 0;
        for (let k = 0; k < COUNT; k++) {
          const body = latest[k]!;
          if (k !== DOCK && body.upright > STANDS && body.position.y > -0.05) standing++;
        }
      }

      const steps = sim.update(dt);
      const dtStep = director.scale / STEPS;
      const span = Math.max(steps * dtStep, 1e-6);
      const { hand, goal } = director;
      const fabric = FABRICS[values.fabric];
      // Air rushes in under a sheet as it is laid
      gust.y = director.phase === 'lay' ? 0.5 : 0;
      cloth.moment.write({
        hand: d.vec3f(...hand),
        dt: fresh ? 1 / STEPS : dtStep,
        pull: d.vec3f(
          (goal[0] - hand[0]) / span,
          (goal[1] - hand[1]) / span,
          (goal[2] - hand[2]) / span,
        ),
        grip: director.grip,
        slip: fabric.slip,
        air: fabric.air,
        drape: fabric.drape,
        hover: director.hover,
        gust,
        time,
      });
      cloth.tick.write(0);

      const compute = frame.encoder.beginComputePass();
      if (fresh) {
        cloth.drape(compute);
        for (let k = 0; k < SETTLE; k++) cloth.step(compute, () => solver.step(compute));
      }
      if (stack) cloth.stack(compute);
      if (take) {
        cloth.take(compute, {
          origin: take.by === 'ray' ? d.vec3f(...take.origin) : d.vec3f(),
          direction: take.by === 'ray' ? d.vec3f(...take.direction) : d.vec3f(0, 0, 1),
          chosen: take.by === 'ray' ? -1 : HANDLE,
          wide: take.by === 'hem' ? 4 : 0.34,
          deep: take.by === 'hem' ? 0.05 : 0.12,
          hand: d.vec3f(...hand),
        });
      }
      for (let k = 0; k < steps; k++) cloth.step(compute, () => solver.step(compute));
      if (steps > 0) director.arrive();
      cloth.survey(compute);
      compute.end();
      fresh = false;

      const on = director.phase === 'lift' || director.phase === 'lay' ? 0.35 : 1;
      lit += (on - lit) * clock.ease(dt, 4);
      glass.reading.write({ speed: director.speed, lit, standing: standing / PLAYERS });
      glass.write(frame, standing, director.speed, 'still standing');

      print.print(frame);
      faces.bake(frame);
      studio.bake(frame);
      studio.light.shadow?.record(frame);
      prepass.record(frame);
      occlusion.record(frame);
      under.record(frame);
      scene.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
      seen.capture(frame);
    },
  };
}
void std;
