import {
  bloom,
  cameras,
  clock,
  dof,
  finish,
  lighting,
  meshPool,
  passes,
  shading,
  taa,
  targets,
  text,
  tone,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d } from 'typegpu';
import type { Settings } from '../settings.ts';
import { createAfloat } from './afloat.ts';
import { createSounds } from './audio.ts';
import { createBrew, HIGH } from './brew.ts';
import { createFarm } from './farm.ts';
import { createGrounds } from './grounds.ts';
import { createPage } from './page.ts';
import { createPicture } from './picture.ts';
import { overRim, SUN } from './relief.ts';
import { createSteam } from './steam.ts';
import { HOME } from './story.ts';
import { createStream } from './stream.ts';
import { createTaster, UNTASTED } from './taste.ts';
import { STEP } from './flow.ts';
import { createWater } from './water.ts';

export interface SceneOptions {
  /** The font of the read-outs. */
  readonly font: Baked;
  /** Cells along each side of the water. Default 512. */
  readonly grid?: number;
}

const FOV = 0.5;
/** Height at which the pointer meets the brew, about where the lake stands. */
const LAKE = 0.18;
/** Height of the boatman's eyes over his keel. */
const EYES = 0.27;

/** How near the lens is for each shot, from 0 for all of the filter to 1, close on the boatman. */
const NEAR = { wide: 0, man: 1, house: 0.68 };

/**
 * Where the camera looks and from how far: the filter beside the type, or below it on a tall
 * screen, and what stands at x and z of `subject` the more of it the nearer the lens is.
 */
const framing = (
  { width, height }: { readonly width: number; readonly height: number },
  near: number,
  subject: readonly [number, number],
) => {
  const aspect = width / height;
  const mix = (far: number, close: number) => far + (close - far) * near;
  if (aspect < 1) {
    // High enough that the lip hides the paper's back
    const pitch = mix(1, 0.86);
    const distance = Math.min(11, mix(4.75, 2.7) / aspect);
    return { x: mix(0, subject[0] + 0.06), z: mix(-0.96, subject[1] - 0.4), distance, pitch };
  }
  const pitch = mix(1, 0.74);
  const distance = mix(4.85, 2.5) * Math.max(1, 1.6 / aspect);
  // Beside the column of type on any wide screen
  const aside = 0.36 * aspect * (distance / 4.85);
  return {
    x: mix(-0.1, subject[0] + 0.08) - aside,
    z: mix(0.07, subject[1] - 0.17),
    distance,
    pitch,
  };
};

/** A coffee timer brewed by hand, on a bed of grounds where somebody keeps a boat. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const { grid = 512 } = options;
  const values = {
    grind: 1,
    bubbles: 1,
    blur: 1,
    steam: 1,
    sound: true,
  };
  const screen = targets.create(root, surface, {
    hdr: targets.HDR,
    depth: { format: 'depth32float', sampled: true },
  });
  /** How close the camera is on the boatman, and how fast it moves in or out. */
  const zoom = clock.spring({ stiffness: 7, damping: 5.3, value: 1 });
  const framed = framing(surface, 1, [HOME.boat.x, HOME.boat.y]);
  const view = cameras.orbit(root, {
    size: surface,
    target: [framed.x, 0.02, framed.z],
    distance: framed.distance,
    pitch: framed.pitch,
    fov: FOV,
    near: 0.5,
    far: 20,
  });
  const aa = taa.create(root, {
    source: screen.hdr,
    depth: screen.depth,
    camera: view,
    settings: { blend: 0.22, spread: 0.9 },
  });

  const grounds = createGrounds(root);
  const water = createWater(root, { grounds, size: grid });
  const light = lighting.create(root, {
    settings: {
      sunDirection: [SUN.x, SUN.y, SUN.z],
      sunColor: [1, 0.85, 0.66],
      sunIntensity: 3.4,
      skyTop: [0.8, 0.74, 0.68],
      skyBottom: [0.34, 0.24, 0.17],
      skyIntensity: 0.95,
      skyReflection: 0.8,
    },
    shadow: { extent: 2.6, center: [0, 0.1, 0], size: 2048, reach: 3, filter: 9 },
    shading: {
      sunShadow: (point) => {
        'use gpu';
        return shading.sunShadowed(point) * overRim(point.position);
      },
    },
  });
  const pool = meshPool.create(root);
  const afloat = createAfloat(root, pool, water);
  const stream = createStream(root, water, aa);
  const picture = createPicture(root, { water, grounds, afloat, stream, aa });
  const farm = createFarm(root, pool, water, afloat);
  const taster = createTaster(root, water, afloat);

  const scene = passes
    .create(root, { color: screen.hdr, depth: screen.depth, camera: view, jitter: aa.jitter })
    .pipe(light.inject());
  const steam = createSteam(root, aa);
  scene.add(picture.drawing, afloat.renderer, farm.drawing, stream.drawing, steam.drawing);
  light.shadow.add(afloat.renderer, farm.drawing);

  const lens = dof.create(root, {
    source: aa,
    camera: view,
    depth: screen.depth,
    settings: { focus: 5, aperture: 0.09, limit: 0.012 },
  });
  const glow = bloom.create(root, { source: lens, settings: { threshold: 2.4, knee: 0.8 } });
  const final = finish.create(root, {
    format: surface.format,
    source: lens,
    glow,
    tone: tone.neutral,
    settings: { glowIntensity: 0.1, vignette: 0.12 },
  });
  const page = createPage(root, text.font(root, options.font));
  const print = passes.create(root, { color: surface, label: 'type' });
  print.add(...page.drawings);
  await root.compile();

  /** How much nearer than its target the head of a man in a boat is to the lens. */
  const nearerBy = (point: d.v3f) => {
    const { target, pitch } = view.pose;
    const y = point.y + EYES - target[1];
    const z = point.z - target[2];
    return y * Math.sin(pitch) + z * Math.cos(pitch);
  };
  /** Follows the boat as a hand on the lens would. */
  const focus = clock.spring({ stiffness: 60, damping: 15, value: nearerBy(UNTASTED.boatAt) });
  /** What the close shots are of, followed as smoothly. */
  const across = clock.spring({ stiffness: 16, damping: 8, value: HOME.boat.x });
  const down = clock.spring({ stiffness: 16, damping: 8, value: HOME.boat.y });
  const sounds = createSounds();
  root.add(sounds);
  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
  const brew = createBrew({
    bedAt(x, y) {
      view.rayAt(x, y, ray);
      const along = (LAKE - (ray.origin[1] ?? 0)) / (ray.direction[1] ?? -1);
      const px = (ray.origin[0] ?? 0) + (ray.direction[0] ?? 0) * along;
      const pz = (ray.origin[2] ?? 0) + (ray.direction[2] ?? 0) * along;
      const out = Math.hypot(px, pz);
      if (out > 1.7) return undefined;
      const pull = Math.min(1, 1 / Math.max(out, 0.001));
      return [px * pull, pz * pull];
    },
    cue: (cue) => sounds.cue(cue, (brew.now.note?.score ?? 0) >= 60),
  });

  const sim = clock.fixedStep({ step: STEP, maxSteps: 2 });
  const tasting = clock.cadence({ hz: 12 });
  let laid = false;
  let warm = 0;

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      grind: { label: 'grind (coarse is faster)', min: 0.3, max: 3, step: 0.1 },
      bubbles: { min: 0, max: 2, step: 0.1 },
      blur: { label: 'lens blur', min: 0, max: 2, step: 0.1 },
      steam: { min: 0, max: 2, step: 0.1 },
      sound: {},
    },
    actions: { 'fresh grounds': brew.dose },
  };

  return {
    settings,
    pointing: {
      ...brew.pointing,
      drag(x: number, y: number, start: boolean) {
        if (start) sounds.wake();
        brew.pointing.drag?.(x, y, start);
      },
    },

    frame(frame: Frame) {
      screen.fit();
      const dt = Math.min(frame.dt, STEP * 2);
      brew.update(dt, taster.reader.latest);
      const { now } = brew;
      const { boatAt, houseAt } = taster.reader.latest ?? UNTASTED;
      const near = zoom.step(NEAR[now.shot], dt);
      // Far enough towards his house to show what he looks at
      const share = now.shot === 'house' ? 0.4 : 0;
      const home = now.home > 0;
      const subject = [
        across.step(home ? HOME.boat.x : boatAt.x + (houseAt.x - boatAt.x) * share, dt),
        down.step(home ? HOME.boat.y : boatAt.z + (houseAt.z - boatAt.z) * share, dt),
      ] as const;
      const next = framing(surface, near, subject);
      view.goal.target[0] = next.x;
      view.goal.target[2] = next.z;
      view.goal.distance = next.distance;
      view.goal.pitch = next.pitch;
      view.jump();
      page.update(brew, near, surface.width, surface.height, surface.pixelRatio);
      water.pour.write({
        at: d.vec2f(now.x, now.z),
        moving: d.vec2f(now.movingX, now.movingZ),
        flow: now.landing,
        time: sim.time,
        fresh: now.fresh,
        grind: values.grind,
      });
      stream.stream.write({
        at: d.vec2f(now.x, now.z),
        flow: now.flow > 0 || now.tail > 0 ? Math.max(0.3, now.flow) : 0,
        front: now.front,
        // Until it is cut off it comes from beyond the picture
        tail: now.tail < HIGH ? now.tail : 99,
        time: sim.time,
      });
      const steaming = now.stage === 'brewing' ? 1 : now.stage === 'served' ? 0.4 : 0;
      warm += (steaming - warm) * Math.min(1, dt * 1.1);
      steam.air.write({ thick: warm * values.steam * (0.72 - 0.35 * near), time: sim.time });
      const gas = now.stage === 'brewing' ? Math.max(0, 1 - now.seconds / 4) : 0;
      sounds.update(now.landing, Math.min(1, now.grams / 240), gas, values.sound);
      picture.bubbling.write(values.bubbles);
      afloat.act.write({
        time: sim.time,
        look: now.look,
        hat: now.hat,
        back: now.back,
        home: now.home,
      });
      farm.update(now.ripe, dt, sim.time);
      lens.settings.patch({
        aperture: 0.09 * values.blur,
        focus: next.distance - focus.step(nearerBy(boatAt), dt),
      });

      afloat.things.flush(frame);
      farm.plants.flush(frame);
      const compute = frame.encoder.beginComputePass();
      if (!laid) {
        grounds.bake(compute);
        water.lay(compute);
        water.prepare(compute);
        laid = true;
      }
      const steps = sim.update(dt);
      for (let k = 0; k < steps; k++) {
        water.step(compute);
      }
      if (steps > 0) water.prepare(compute);
      // What floats rides the water as it now stands
      for (let k = 0; k < steps; k++) {
        afloat.step(compute);
      }
      afloat.prepare(compute);
      farm.grow(compute);
      const tastes = tasting.due(dt);
      if (tastes) taster.taste(compute);
      compute.end();
      if (tastes) taster.reader.capture(frame);

      light.shadow.record(frame);
      scene.record(frame);
      aa.record(frame);
      lens.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
      print.record(frame, { clear: false });
    },
  };
}
