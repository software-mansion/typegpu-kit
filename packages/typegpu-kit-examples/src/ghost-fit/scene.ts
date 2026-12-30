import {
  ao,
  cameras,
  clock,
  finish,
  lighting,
  passes,
  shading,
  targets,
  text,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { mat4 } from 'math';
import { d } from 'typegpu';
import type { Loaded } from '../assets.ts';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import type { assets } from './assets.ts';
import { createAudio } from './audio.ts';
import { createDrapes } from './drape.ts';
import { COLOURS, FABRICS, type FabricName } from './fabrics.ts';
import { GARMENTS, type GarmentName } from './garments.ts';
import { MAX_TICKS } from './limbs.ts';
import { createPage } from './page.ts';
import { createShow, TICK } from './show.ts';
import { SIZES, type SizeName } from './stock.ts';
import { createStudio, studio } from './studio.ts';

const SAMPLES = 4;
/** The eye: metres over the floor and from where the wearer stands. */
const EYE = [0, 1.35, 7] as const;
/** The photograph's foot and height, in the tangent of the angle from the eye's level. */
const FOOT = -0.212;
const TALL = 0.262;
const [NEAR, FAR] = [0.5, 20];
const PAGE = d.vec3f(0.905, 0.89, 0.865);

export type SceneOptions = Loaded<typeof assets>;

/**
 * A clothes shop whose models are nobody. Garments are sewn as one mesh and simulated as cloth
 * over a body of round cones that is posed on the CPU and never drawn.
 */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const screen = targets.create(root, surface, {
    color: { format: 'rgba16float', samples: SAMPLES },
    depth: { format: 'depth24plus', samples: SAMPLES },
    hdr: targets.HDR,
    early: { format: 'depth32float', scale: 0.5, sampled: true },
  });
  const view = cameras.custom(root);
  const lights = createStudio(root);
  const light = lighting.create(root, {
    settings: { sunDirection: [-0.42, 0.84, 0.5], sunColor: [1, 0.95, 0.88], sunIntensity: 0.9 },
    shading: { sunShadow: shading.softSun(0.13, 24) },
    shadow: { extent: 3.6, size: 2048, bias: { constant: 1, slope: 1.5 } },
  });
  const audio = createAudio();
  const drapes = createDrapes(root);
  const show = createShow(root, drapes, audio);
  const page = createPage(root, text.font(root, options.font), surface);

  const prepass = passes.create(root, { depth: screen.early, camera: view });
  prepass.add(drapes.solid);
  light.shadow.add(drapes.casting);
  const occlusion = ao.create(root, {
    camera: view,
    depth: screen.early,
    settings: { radius: 0.16, power: 2 },
  });
  const scene = passes
    .create(root, {
      color: screen.color,
      depth: screen.depth,
      camera: view,
      resolve: screen.hdr,
      shared: [occlusion],
    })
    .pipe(light.inject())
    .pipe((cfg) => cfg.with(studio, lights.settings));
  scene.add(lights.backdrop, ...page.drawings, drapes.outside, drapes.inside, drapes.hems);
  const final = finish.create(root, { format: surface.format, source: screen.hdr });
  await root.compile();

  const sim = clock.fixedStep({ step: TICK, maxSteps: MAX_TICKS });
  const paper = d.vec3f(COLOURS.dress[0]!.paper);

  const values = {
    garment: 'dress' as GarmentName,
    size: 'M' as SizeName,
    fabric: 'silk' as FabricName,
    fan: 0,
    sound: true,
  };
  show.onChange(() => {
    values.garment = show.choice.garment;
    values.size = show.choice.size;
    values.fabric = show.choice.fabric;
  });
  const settings: Settings<typeof values> = {
    values,
    knobs: {
      garment: { options: Object.keys(GARMENTS) as GarmentName[], live: true },
      size: { options: Object.keys(SIZES) as SizeName[], live: true },
      fabric: { options: Object.keys(FABRICS) as FabricName[], live: true },
      fan: { label: 'studio fan', min: 0, max: 6, step: 0.1 },
      sound: {},
    },
    write(key) {
      if (key === 'sound') audio.set(values.sound);
      if (key === 'garment') show.choose({ kind: 'garment', value: values.garment });
      if (key === 'size') show.choose({ kind: 'size', value: values.size });
      if (key === 'fabric') show.choose({ kind: 'fabric', value: values.fabric });
    },
  };

  let at: readonly [number, number] = [0, 0];
  let holding = false;
  /** Where the wearer was seen last, in points from the left. */
  let passing = 0;
  const aim = (x: number, y: number) => {
    at = [x, y];
    view.rayAt(x, y, show.ray);
  };
  const pointing: Pointing = {
    move(x, y) {
      aim(x, y);
      show.hover(true);
    },
    leave: () => show.hover(false),
    press(x, y) {
      audio.wake();
      const tap = page.tapAt(x, y);
      if (!tap) return;
      audio.tick();
      show.choose(tap);
    },
    drag(x, y, start) {
      aim(x, y);
      if (start) {
        audio.wake();
        show.hold(x);
      }
      holding = true;
    },
    end() {
      holding = false;
      show.release();
    },
  };

  const looking = mat4.create();
  mat4.fromTranslation(looking, [-EYE[0], -EYE[1], -EYE[2]]);
  const projection = mat4.create();
  /** The view's left and top, and a pixel, in the tangent of the angle from its middle. */
  let [left, top, tan] = [0, 0, 1];
  /** Where on the page, in points, a place in the world is seen. */
  const seenAt = (x: number, y: number, z: number) => {
    const pixel = tan * surface.pixelRatio * (EYE[2] - z);
    return [
      (x - EYE[0] - left * (EYE[2] - z)) / pixel,
      (top * (EYE[2] - z) - y + EYE[1]) / pixel,
    ] as const;
  };
  /** Shifts the lens so the wearer stands in the photograph, its uprights upright. */
  const frameUp = () => {
    const { photo } = page;
    const { width, height } = surface;
    tan = TALL / ((photo.w - photo.y) * height);
    const middle = ((photo.x + photo.z) / 2) * width;
    top = FOOT + photo.w * height * tan;
    left = -middle * tan;
    mat4.frustumZO(
      projection,
      left * NEAR,
      (left + width * tan) * NEAR,
      (top - height * tan) * NEAR,
      top * NEAR,
      NEAR,
      FAR,
    );
    view.write(looking, projection);
  };

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      page.lay(show.choice, show.bag, show.news, show.swell);
      frameUp();
      view.rayAt(...page.button, show.till);
      if (holding) {
        aim(...at);
        show.drag(at[0], frame.dt);
      }

      const wanted = COLOURS[show.choice.garment][show.choice.colour]!.paper;
      const by = 1 - Math.exp(-frame.dt * 4);
      paper.x += (wanted.x - paper.x) * by;
      paper.y += (wanted.y - paper.y) * by;
      paper.z += (wanted.z - paper.z) * by;

      const compute = frame.encoder.beginComputePass();
      show.advance(compute, sim.update(frame.dt), frame.dt, values.fan, page.tall);
      compute.end();
      lights.settings.write({
        photo: page.edges(),
        paper,
        page: PAGE,
        out: show.out,
        ...show.footing(),
      });

      for (const [x, y, z] of show.landed()) page.land(...seenAt(x, y, z));
      const [x, y] = seenAt(show.at.x, 1.2, show.at.z);
      if (frame.dt > 0 && show.out > 0.5 && !show.bare)
        page.pass(x, y, (x - passing) / frame.dt, frame.dt);
      passing = x;
      page.move(frame.dt);

      light.shadow.follow(show.middle());
      light.shadow.record(frame);
      prepass.record(frame);
      occlusion.record(frame);
      scene.record(frame);
      final.record(frame, surface.view(frame));
    },

    destroy: () => audio.destroy(),
  };
}
