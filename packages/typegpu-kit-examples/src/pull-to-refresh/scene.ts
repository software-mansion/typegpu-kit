import { cameras, clock, finish, lighting, passes, shading, targets, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { d, std } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createCloth, STEP, WALL } from './cloth.ts';
import { layoutFor } from './layout.ts';
import { createLayers } from './layers.ts';
import { createPage, Thread } from './page.ts';
import { createRig, type Aim } from './rig.ts';

const FOV = 0.6;
const DISTANCE = 1 / Math.tan(FOV / 2);

export async function createScene(root: Scope, surface: Surface) {
  let layout = layoutFor(surface.width / surface.height);
  const screen = targets.create(root, surface, {
    color: { format: 'rgba16float', samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
    hdr: { format: 'rgba16float', sampled: true },
  });
  const view = cameras.orbit(root, { size: surface, target: [0, 0, 0], distance: DISTANCE, pitch: 0, fov: FOV, near: 0.5, far: 12 });
  const cloth = createCloth(root, layout);
  const layers = createLayers(root, cloth);
  const page = createPage(root, cloth, layout);
  const rig = createRig(cloth, layout, () => {});
  const light = lighting.create(root, {
    settings: { sunDirection: [-0.45, 0.62, 0.9] },
    shadow: { extent: 5.2, size: 2048 },
    shading: { sunShadow: shading.softSun(0.09) },
  });
  light.shadow.add(page.shadow);
  const scene = passes.create(root, { color: screen.color, resolve: screen.hdr, depth: screen.depth, camera: view, clearColor: [0.03,0.03,0.08,1] }).pipe(light.inject());
  const { plan } = cloth;
  const pixelOf = (thread: d.Infer<typeof Thread>) => {
    'use gpu';
    const g = std.fract(thread.print / plan.$.pitch * 3);
    const albedo = std.select(d.vec3f(0.85), d.vec3f(0.8, 0.2, 0.1), (g.x > 0.5) !== (g.y > 0.5));
    let n = std.normalize(thread.normal);
    if (std.dot(n, shading.pointAt(thread.world, n).view) < 0) { n = n * -1; }
    const point = shading.pointAt(thread.world, n);
    const sun = shading.sunShare(point) * std.saturate(std.dot(n, shading.towardsSun()));
    return d.vec4f(albedo * (0.4 * thread.look.x + 0.6 * sun / 0.76), 1);
  };
  scene.add(page.drawing(pixelOf, light.inject()));
  const final = finish.create(root, { format: surface.format, source: screen.hdr, tone: null });
  const sim = clock.fixedStep({ step: STEP, maxSteps: 4 });
  await root.compile();
  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
  const aimAt = (x: number, y: number): Aim => (z) => {
    view.rayAt(x, y, ray);
    const t = (z - ray.origin[2]!) / ray.direction[2]!;
    return [ray.origin[0]! + ray.direction[0]! * t, ray.origin[1]! + ray.direction[1]! * t, z];
  };
  void WALL;
  const pointing: Pointing = {
    drag(x, y, start) {
      const aim = aimAt(x, y);
      if (start) { aim(0); rig.grab(aim, [...ray.origin]); }
      else rig.drag(aim);
    },
    end() { rig.letGo(); },
  };
  const settings: Settings<{}> = { values: {}, knobs: {} };
  return {
    pointing, settings,
    frame(frame: Frame) {
      view.update(frame.dt);
      const steps = sim.update(frame.dt);
      rig.update(steps, sim.time, { wind: 0, give: 1 });
      const compute = frame.encoder.beginComputePass();
      cloth.record(compute, steps, layers.part);
      page.measure(compute, layout);
      compute.end();
      light.shadow.record(frame);
      scene.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
