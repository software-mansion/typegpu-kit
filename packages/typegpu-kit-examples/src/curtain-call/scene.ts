import {
  bloom,
  cameras,
  clock,
  finish,
  passes,
  targets,
  tone,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d, std } from 'typegpu';
import type { Pointing } from '../contract.ts';
import { createCloth, STEP } from './cloth.ts';
import { layoutFor } from './layout.ts';
import { createLight } from './light.ts';
import { createVelvet } from './velvet.ts';

const HDR = 'rgba16float';

export async function createScene(root: Scope, surface: Surface, _: { readonly font: Baked }) {
  const layout = layoutFor(surface.width / surface.height);
  const screen = targets.create(root, surface, {
    scene: { format: HDR, samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
    hdr: { format: HDR, sampled: true },
  });
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, layout.middle, 0],
    distance: 7,
    pitch: 0.02,
    fov: 0.4,
    near: 1,
    far: 30,
  });
  const light = createLight(root);
  const cloth = createCloth(root);
  const velvet = createVelvet(root, cloth, light);
  const shadow = passes.create(root, {
    depth: light.map,
    camera: light.view,
    bias: { constant: 2, slope: 2 },
  });
  shadow.add(velvet.velvet, velvet.fringe);
  const scene = passes.create(root, {
    color: screen.scene,
    resolve: screen.hdr,
    depth: screen.depth,
    camera: view,
    clearColor: [0.02, 0.05, 0.06, 1],
    shared: [light.map],
  });
  scene.add(velvet.velvet, velvet.fringe);
  const glow = bloom.create(root, { source: screen.hdr });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    tone: tone.aces,
  });
  await root.compile();
  const sim = clock.fixedStep({ step: STEP });
  let time = 0;
  let hung = false;
  const pointing: Pointing = {};
  let hauled = 0;
  return {
    pointing,
    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 0.1);
      time += dt;
      view.update(dt);
      const cycle = time % 8;
      const goal = cycle > 1 && cycle < 5 ? 1 : 0;
      hauled += (goal - hauled) * clock.ease(dt, goal ? 2 : 14);
      cloth.slide(layout, 0.05 - hauled * 0.55);
      cloth.rig.patch({
        gravity: 5,
        hauled: d.vec2f(hauled),
        time,
        pulley: d.vec3f(layout.window[0] - 0.02, 0.1, -0.2),
      });
      light.mood.patch({
        dye: d.vec3f(0.42, 0.006, 0.02),
        house: 1 - hauled,
        window: d.vec2f(...layout.window),
        foot: hauled,
        stage: hauled,
        sheen: 1,
        time,
      });
      const pass = frame.encoder.beginComputePass();
      if (!hung) {
        cloth.fit(layout);
        cloth.hang(pass);
        hung = true;
      }
      for (let steps = sim.update(dt); steps > 0; steps--) cloth.step(pass);
      cloth.dress(pass);
      pass.end();
      shadow.record(frame);
      scene.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
void std;
