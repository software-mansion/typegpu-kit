import {
  ao,
  cameras,
  clock,
  finish,
  lighting,
  passes,
  shading,
  targets,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { mat4 } from 'math';
import { d } from 'typegpu';
import { createBody } from './body.ts';
import { createLoom } from './cloth.ts';
import { createDrapes } from './drape.ts';
import { COLOURS, FABRICS } from './fabrics.ts';
import { GARMENTS } from './garments.ts';
import { createLimbs, MAX_TICKS } from './limbs.ts';
import { ease, idle, stand } from './moves.ts';
import { createStudio, studio } from './studio.ts';

const TICK = 1 / 120;
const SUBSTEPS = 5;

export async function createScene(root: Scope, surface: Surface) {
  const screen = targets.create(root, surface, {
    color: { format: 'rgba16float', samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
    hdr: targets.HDR,
    early: { format: 'depth32float', scale: 0.5, sampled: true },
  });
  const view = cameras.custom(root);
  const lights = createStudio(root);
  const light = lighting.create(root, {
    settings: { sunDirection: [-0.5, 0.72, 0.56], sunColor: [1, 0.95, 0.88], sunIntensity: 0.95 },
    shading: { sunShadow: shading.softSun(0.13, 24) },
    shadow: { extent: 3.6, size: 2048, center: [0.3, 0.8, 0.3], bias: { constant: 1, slope: 1.5 } },
  });
  const limbs = createLimbs(root, SUBSTEPS);
  const loom = createLoom(root, limbs, TICK / SUBSTEPS);
  const drapes = createDrapes(root);
  const cloth = loom.sew(GARMENTS.dress());
  const drawn = drapes.add(cloth);
  drawn.shown = true;

  const prepass = passes.create(root, { depth: screen.early, camera: view });
  prepass.add(drapes.solid);
  light.shadow.add(drapes.solid);
  const occlusion = ao.create(root, {
    camera: view,
    depth: screen.early,
    settings: { radius: 0.16, power: 1.6 },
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
  scene.add(lights.backdrop, drapes.outside, drapes.inside, drapes.hems);
  const final = finish.create(root, { format: surface.format, source: screen.hdr });
  await root.compile();

  const colour = COLOURS.dress[0]!;
  const { hang, shine } = FABRICS.silk;
  cloth.fabric.write(hang);
  drawn.look.write({ ...shine, outer: colour.outer, inner: colour.inner, trim: colour.trim, second: colour.second });
  lights.settings.write({ photo: d.vec4f(0.03, 0.05, 0.5, 0.95), paper: colour.paper, page: d.vec3f(0.92, 0.91, 0.89) });

  const body = createBody();
  const pose = stand();
  const goal = stand();
  idle(pose, 0);
  const sim = clock.fixedStep({ step: TICK, maxSteps: MAX_TICKS });
  body.pose(pose);
  limbs.write(body, MAX_TICKS - 1);
  let started = false;

  return {
    frame(frame: Frame) {
      const { width, height } = surface;
      const f = 0.27 / (0.9 * height);
      const near = 0.5;
      const cx = 0.265 * width;
      const base = 0.93 * height;
      mat4View[13] = -1.35;
      mat4View[14] = -7;
      mat4.frustumZO(projection, -cx * f * near, (width - cx) * f * near, (-0.2 - (height - base) * f) * near, (-0.2 + base * f) * near, near, 20);
      view.write(mat4View, projection);

      const ticks = sim.update(frame.dt);
      limbs.write(body, -1);
      for (let k = 0; k < ticks; k++) {
        idle(goal, sim.time + k * TICK);
        ease(pose, goal, started ? 1 - Math.exp(-TICK * 12) : 1);
        body.pose(pose);
        limbs.write(body, k);
        if (!started) limbs.write(body, -1);
        started = true;
      }
      limbs.upload();
      cloth.orders.write({
        size: d.vec2f(1), follow: 0, hold: 0.03, offset: d.vec3f(), filled: 1, wind: d.vec3f(), grip: 0,
        eye: d.vec3f(), reach: 0, along: d.vec3f(0, 0, -1), tug: 0, home: d.vec3f(), time: frame.time,
      });
      const compute = frame.encoder.beginComputePass();
      for (let k = 0; k < ticks; k++) cloth.step(compute, k);
      cloth.settle(compute);
      compute.end();

      light.shadow.record(frame);
      prepass.record(frame);
      occlusion.record(frame);
      scene.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
const mat4View = mat4.create();
const projection = mat4.create();
