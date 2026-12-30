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
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { createSolver } from './bodies.ts';
import { createCloth } from './cloth.ts';
import { createDirector, type Phase } from './director.ts';
import { createFaces } from './faces.ts';
import { createIcons } from './icons.ts';
import { createLens } from './lens.ts';
import { createScreen } from './screen.ts';
import { COIN, COUNT, createBodies, DOCK, PARTICLES, PLAYERS, STEPS, type V3 } from './stage.ts';
import { createShot, PITCHES, REST, type Move } from './shot.ts';
import { createStudio } from './studio.ts';
import { createTouch } from './touch.ts';
import { createVeil } from './veil.ts';
import { HANDLE } from './weave.ts';
import { createVerdict } from './verdict.ts';
import { createPrint, WALLPAPERS } from './wallpapers.ts';

export interface SceneOptions {
  /** The font of the labels and the score, as `text.font` takes it. */
  readonly font: Baked;
}

/** What each fabric rubs, folds and shines like. */
const FABRICS = {
  silk: { slip: 0.42, body: 0.5, drape: 1, air: 7, rough: 0.56, sheen: 1, weave: 1 },
  cotton: { slip: 0.4, body: 0.5, drape: 0.5, air: 5, rough: 0.72, sheen: 0.35, weave: 1.7 },
  velvet: { slip: 0.55, body: 0.6, drape: 0.8, air: 6, rough: 0.9, sheen: 1.5, weave: 1.2 },
} as const;
type Fabric = keyof typeof FABRICS;

/** Steps that settle the first cloth before the first picture. */
const SETTLE = 60;
/** The share of the cloth on the glass under which it counts as bare. */
const BARE = 0.004;
/** A body leaning past this no longer stands: the cosine of its lean. */
const STANDS = 0.86;
/** The same for the coin, which leans as it spins. */
const LEANS = 0.2;

/** The tablecloth trick: a phone's wallpaper as a real cloth, and its icons standing on it. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const values = {
    fabric: 'silk' as Fabric,
    /** Speed of the idle hand's yank, in metres per second. */
    pull: 9.7,
    /** How fast time runs during a yank. */
    slow: 0.13,
    sound: 0.7,
  };

  const view = cameras.orbit(root, {
    size: surface,
    yaw: REST.yaw,
    pitch: REST.pitch,
    distance: REST.distance,
    target: REST.target,
    fov: 0.52,
    near: 0.2,
    far: 40,
    pitchRange: PITCHES,
    distanceRange: [1.6, 12],
    damping: 5,
  });
  const picture = targets.create(root, surface, {
    color: { format: 'rgba16float', samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
    hdr: { format: 'rgba16float', sampled: true },
  });
  const early = targets.create(root, surface, {
    depth: { format: 'depth32float', scale: 1, sampled: true },
  });
  const prepass = passes.create(root, { camera: view, depth: early.depth, label: 'prepass' });
  const occlusion = ao.create(root, {
    camera: view,
    depth: early.depth,
    slices: 3,
    settings: { radius: 0.11, power: 1.9 },
  });

  const sans = text.font(root, options.font);
  const verdict = createVerdict(root, sans);
  const studio = createStudio(root, verdict);
  const bodies = createBodies(root);
  const cloth = createCloth(root, bodies);
  const solver = createSolver(root, bodies, cloth);
  const print = createPrint(root, sans);
  const faces = createFaces(root, sans);
  const glass = createScreen(root, sans);
  const veil = createVeil(root, cloth, studio, print);
  const touch = createTouch(root, cloth);
  const shot = createShot(view);
  const icons = createIcons(root, { surface, bodies, faces, screen: glass });

  const under = passes
    .create(root, {
      color: icons.mirror.drawn,
      depth: icons.mirror.depth,
      resolve: icons.mirror.color,
      camera: view,
      label: 'mirror',
      shared: [faces.sheet],
    })
    .pipe(studio.fill);
  under.add(icons.mirrored);
  const scene = passes
    .create(root, {
      camera: view,
      color: picture.color,
      depth: picture.depth,
      resolve: picture.hdr,
      shared: [occlusion, faces.sheet, print.sheet, glass.sheet, verdict.sheet, icons.mirror.color],
    })
    .pipe(studio.fill);
  scene.add(icons.drawing, veil.drawing, veil.handle, studio.floor, studio.backdrop);
  scene.add(touch.drawing);
  prepass.add(icons.drawing, veil.drawing, studio.floor);
  studio.light.shadow?.add(icons.drawing, veil.drawing, veil.handle);

  const lens = createLens(root, { view, source: picture.hdr, depth: early.depth });
  const glow = bloom.create(root, { source: lens.blur, settings: { threshold: 1.4, knee: 0.6 } });
  const final = finish.create(root, {
    format: surface.format,
    source: lens.blur,
    glow,
    tone: tone.aces,
    settings: { exposure: 0.92, glowIntensity: 0.1, vignette: 0.32 },
  });

  const seen = readback.batch(
    root,
    { bodies: bodies.buffer, covering: cloth.covering.buffer },
    { hz: 60 },
  );
  const sim = clock.fixedStep({ step: 1 / STEPS, maxSteps: 24 });
  const director = createDirector(values);
  const audio = createAudio();
  root.add({ destroy: () => audio.close() });
  await root.compile();

  let fresh = true;
  /** What went on in the last frame. */
  let was: Phase = 'rest';
  /** Where the coin is on the phone. */
  const coinAt: V3 = [0, 0, 0];
  let bare = false;
  /** Whether the coin has come to lie flat. */
  let lies = false;
  /** The most things a yank of the reader's own left standing. */
  let best = 0;
  let standing: number = PLAYERS;
  let time = 0;
  let lit = 0;
  /** How much of the verdict shows. */
  let shown = 0;
  let wallpaper = 0;
  const gust = d.vec3f();

  const dress = () => {
    const { rough, sheen, weave } = FABRICS[values.fabric];
    studio.dress(wallpaper, { rough, sheen, weave });
  };
  dress();

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      fabric: { options: ['silk', 'cotton', 'velvet'] },
      pull: { label: 'idle yank (m/s)', min: 0.5, max: 14, step: 0.1 },
      slow: { label: 'slow motion', min: 0.05, max: 0.35, step: 0.01 },
      sound: { min: 0, max: 1, step: 0.05 },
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
      audio.wake();
      if (director.phase === 'after' || director.phase === 'slack') director.next();
    },
    drag(x, y, start) {
      if (start) audio.wake();
      if (!reach(x, y)) return;
      const { origin, direction } = ray;
      if (start) director.grab([...origin], [...direction], grip);
      else director.drag([...origin], [...direction], grip);
    },
    end() {
      director.letGo();
    },
  };

  /** The camera's move for what is going on. */
  const move = (): Move => {
    const { phase, since } = director;
    if (phase === 'lift' || phase === 'lay') return 'laying';
    if (phase === 'rest' || phase === 'drop') return 'still';
    if (director.spilt) return 'spill';
    if (standing < PLAYERS / 2 || director.slipping) return 'tumble';
    if (phase === 'after') return since > 0.4 ? 'coin' : 'yank';
    return phase === 'whip' ? 'yank' : 'still';
  };

  return {
    view,
    settings,
    pointing,

    frame(frame: Frame) {
      // Below 25 frames a second everything slows down together, the hand with the cloth
      const dt = Math.min(frame.dt, 1 / 25);
      time += dt;
      shot.frameUp(surface.width / surface.height);
      const steps = sim.update(dt);
      const { take, stack, turnedOver } = director.update(dt, steps / STEPS, bare, standing, lies);
      // A record stands once everything has stopped falling
      if (was === 'after' && director.phase !== was && director.mine && bare) {
        best = Math.max(best, standing);
      }
      was = director.phase;
      if (turnedOver) {
        standing = PLAYERS;
        wallpaper = (wallpaper + 1) % WALLPAPERS.length;
        dress();
      }
      studio.roll(dt);
      shot.film(move(), dt, coinAt);
      view.update(dt);

      const news = seen.take();
      const latest = news?.bodies;
      if (news) {
        bare = news.covering < PARTICLES * BARE;
        const { position } = news.bodies[COIN]!;
        coinAt[0] = position.x;
        coinAt[2] = position.z;
      }
      const { phase } = director;
      if (latest && phase !== 'rest' && phase !== 'lift' && phase !== 'lay' && phase !== 'drop') {
        let up = 0;
        for (let k = 0; k < COUNT; k++) {
          const body = latest[k]!;
          const least = k === COIN ? LEANS : STANDS;
          if (k !== DOCK && body.upright > least && body.position.y > -0.05) up++;
        }
        const coin = latest[COIN]!.upright;
        if (lies !== coin < 0.12) {
          lies = !lies;
          if (lies) audio.ring();
        }
        // What fell stays fallen
        standing = Math.min(standing, up);
      }

      if (latest) audio.knocks(latest, dt, director.scale);
      audio.cloth(director.running, director.scale, values.sound);

      const dtStep = director.scale / STEPS;
      const span = Math.max(steps * dtStep, 1e-6);
      const { hand, goal } = director;
      const fabric = FABRICS[values.fabric];
      // Air rushes in under a sheet as it is laid
      gust.y = director.phase === 'lay' ? 0.5 : 0;
      cloth.begin({
        hand: d.vec3f(...hand),
        dt: fresh ? 1 / STEPS : dtStep,
        // The steps that settle the first cloth would carry a moving hand too far
        pull: fresh
          ? d.vec3f()
          : d.vec3f(
              (goal[0] - hand[0]) / span,
              (goal[1] - hand[1]) / span,
              (goal[2] - hand[2]) / span,
            ),
        grip: director.grip,
        slip: fabric.slip,
        air: fabric.air,
        drape: fabric.drape,
        body: fabric.body * Math.min(1, 0.3 + director.scale),
        hover: director.hover,
        gust,
        cling: director.cling,
        calm: director.calm,
        twist: director.phase === 'whip' ? 1 : director.tiring ? -1 : 0,
        time,
      });

      const compute = frame.encoder.beginComputePass();
      if (fresh) {
        cloth.drape(compute);
        for (let k = 0; k < SETTLE; k++) cloth.step(compute, true, () => solver.step(compute));
      }
      if (stack) cloth.stack(compute);
      if (take) {
        cloth.take(compute, {
          origin: take.by === 'ray' ? d.vec3f(...take.origin) : d.vec3f(),
          direction: take.by === 'ray' ? d.vec3f(...take.direction) : d.vec3f(0, 0, 1),
          chosen: take.by === 'ray' ? -1 : HANDLE,
          // Two hands lay a cloth by its corners, a little slack between them
          wide: take.by === 'hem' ? 0.5 : 0.66,
          aside: take.by === 'hem' ? 0.32 : 0,
          apart: take.by === 'hem' ? 0.97 : 1,
          deep: 0.14,
          hand: d.vec3f(...hand),
        });
      }
      const folds = director.cling === 0;
      for (let k = 0; k < steps; k++) cloth.step(compute, folds, () => solver.step(compute));
      if (steps > 0) director.arrive();
      cloth.survey(compute);
      compute.end();

      const said = verdict.says(director, standing, best);
      lit += ((phase === 'lift' || phase === 'lay' ? 0.35 : 1) - lit) * clock.ease(dt, 4);
      shown += ((said ? 1 : 0) - shown) * clock.ease(dt, said ? 7 : 8);
      if (said) verdict.record(frame, said);
      verdict.show(shown, shot.tall);
      fresh = false;
      touch.show(
        director.grip > 0 && (phase === 'tug' || phase === 'held' || phase === 'whip'),
        clock.ease(dt, 14),
      );
      glass.reading.write({ speed: director.speed, lit, standing: standing / PLAYERS });
      glass.record(frame, standing, director.speed, 'still standing');

      print.print(frame);
      faces.bake(frame);
      studio.bake(frame);
      studio.light.shadow?.record(frame);
      prepass.record(frame);
      occlusion.record(frame);
      under.record(frame);
      scene.record(frame);
      lens.record(frame, latest?.[COIN]!.position, move() === 'coin', dt);
      glow.record(frame);
      final.record(frame, surface.view(frame));
      seen.capture(frame);
    },
  };
}
