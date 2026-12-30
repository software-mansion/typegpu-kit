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
import { createTaster } from './taste.ts';
import { createWater, STEP } from './water.ts';

export interface SceneOptions {
  /** The font of the read-outs. */
  readonly font: Baked;
  /** Cells along each side of the water. Default 512. */
  readonly grid?: number;
}

const FOV = 0.5;

/** Where the camera looks and from how far: the filter beside the type, or between it. */
const framing = ({ width, height }: { readonly width: number; readonly height: number }) => {
  const aspect = width / height;
  if (aspect < 1) return { x: 0, z: -0.5, distance: Math.min(11.5, 5 / aspect) };
  const distance = 4.85 * Math.max(1, 1.6 / aspect);
  // Beside the column of type on any wide screen
  return { x: -0.36 * aspect * (distance / 4.85) - 0.1, z: 0.07, distance };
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
  const framed = framing(surface);
  const view = cameras.orbit(root, {
    size: surface,
    target: [framed.x, 0.02, framed.z],
    distance: framed.distance,
    pitch: 1.0,
    fov: FOV,
    near: 0.5,
    far: 20,
    pitchRange: [0.7, 1.3],
    distanceRange: [3, 12],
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
  const picture = createPicture(root, { water, grounds, aa });
  const pool = meshPool.create(root);
  const afloat = createAfloat(root, pool, water);
  const farm = createFarm(root, pool, water, afloat);
  const taster = createTaster(root, water, afloat);

  const scene = passes
    .create(root, { color: screen.hdr, depth: screen.depth, camera: view, jitter: aa.jitter })
    .pipe(light.inject());
  const steam = createSteam(root, aa);
  scene.add(picture.drawing, afloat.renderer, farm.renderer, steam.drawing);
  light.shadow.add(afloat.renderer, farm.renderer);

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

  const sounds = createSounds();
  root.add(sounds);
  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
  const brew = createBrew({
    bedAt(x, y) {
      view.rayAt(x, y, ray);
      const along = (0.08 - (ray.origin[1] ?? 0)) / (ray.direction[1] ?? -1);
      const px = (ray.origin[0] ?? 0) + (ray.direction[0] ?? 0) * along;
      const pz = (ray.origin[2] ?? 0) + (ray.direction[2] ?? 0) * along;
      const out = Math.hypot(px, pz);
      if (out > 1.7) return undefined;
      const pull = Math.min(1, 1 / Math.max(out, 0.001));
      return [px * pull, pz * pull];
    },
    cue: (cue) => sounds.cue(cue, (brew.now.note?.score ?? 0) >= 60),
  });

  const sim = clock.fixedStep({ step: STEP, maxSteps: 3 });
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
      if (screen.fit()) {
        const next = framing(surface);
        view.goal.target[0] = next.x;
        view.goal.target[2] = next.z;
        view.goal.distance = next.distance;
        view.jump();
      }
      const dt = Math.min(frame.dt, STEP * 3);
      view.update(dt);
      brew.update(dt, taster.reader.latest);
      const { now } = brew;
      page.update(brew, surface.width, surface.height, surface.pixelRatio);
      water.pour.write({
        at: d.vec2f(now.x, now.z),
        moving: d.vec2f(now.movingX, now.movingZ),
        flow: now.landing,
        time: sim.time,
        fresh: now.fresh,
        grind: values.grind,
      });
      picture.stream.write({
        at: d.vec2f(now.x, now.z),
        flow: now.flow > 0 || now.tail > 0 ? Math.max(0.3, now.flow) : 0,
        front: now.front,
        // Until it is cut off it comes from beyond the picture
        tail: now.tail < HIGH ? now.tail : 99,
        time: sim.time,
      });
      const steaming = now.stage === 'brewing' ? 1 : now.stage === 'served' ? 0.4 : 0;
      warm += (steaming - warm) * Math.min(1, dt * 1.1);
      steam.air.write({ thick: warm * values.steam * 0.9, time: sim.time });
      const gas = now.stage === 'brewing' ? Math.max(0, 1 - now.seconds / 4) : 0;
      sounds.update(now.landing, Math.min(1, now.grams / 240), gas, values.sound);
      picture.bubbling.write(values.bubbles);
      afloat.act.write({ time: sim.time, look: now.look, hat: now.hat, home: now.home });
      farm.season.write({ ripe: now.ripe, dt, time: sim.time });
      lens.settings.patch({
        aperture: 0.09 * values.blur,
        focus: view.pose.distance - 0.1,
      });

      afloat.things.flush(frame);
      farm.plants.flush(frame);
      const compute = frame.encoder.beginComputePass();
      if (!laid) {
        grounds.bake(compute);
        water.lay(compute);
        water.publish(compute);
        laid = true;
      }
      const steps = sim.update(dt);
      for (let k = 0; k < steps; k++) {
        water.step(compute);
        water.publish(compute);
        afloat.step(compute);
      }
      afloat.pose(compute);
      farm.grow(compute);
      taster.taste(compute);
      compute.end();
      taster.reader.capture(frame);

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
