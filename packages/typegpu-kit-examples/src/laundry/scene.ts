import { cameras, clock, finish, bloom, lighting, passes, targets, text, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { d, std } from 'typegpu';
import { createCloth, STEP } from './cloth.ts';
import { createFabric } from './fabric.ts';
import { layoutFor } from './layout.ts';
import { PIECES } from './pieces.ts';
import { createPrints } from './prints.ts';
import { tailor } from './tailor.ts';
import { createWashing } from './washing.ts';
import { createWind } from './wind.ts';

export async function createScene(root: Scope, surface: Surface, options: { font: text.Baked }) {
  const pattern = tailor(PIECES);
  const layout = layoutFor(surface.width / surface.height);
  const wind = createWind(root);
  const cloth = createCloth(root, { pieces: PIECES, pattern, wind });
  const washing = createWashing(cloth, layout, { pop() {}, land() {} });
  const prints = createPrints(root, text.font(root, options.font));
  const fabric = createFabric(root, { cloth, pattern, prints, washing });
  const { wide } = layout.shots;
  const view = cameras.orbit(root, { size: surface, target: [...wide.target], distance: wide.distance, yaw: wide.yaw, pitch: wide.pitch, fov: 0.72 });
  const light = lighting.create(root, {
    shadow: { extent: 10, size: 2048 },
    settings: {
      sunDirection: [0.42, 0.42, -0.8], sunIntensity: 5, sunColor: [1, 0.78, 0.5],
      skyTop: [0.42, 0.62, 1], skyBottom: [0.75, 0.5, 0.36], skyIntensity: 0.75,
    },
  });
  const screen = targets.create(root, surface, {
    color: { format: 'rgba16float', samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
    hdr: { format: 'rgba16float', sampled: true },
  });
  const scene = passes.create(root, { color: screen.color, resolve: screen.hdr, depth: screen.depth, camera: view }).pipe(light.inject());
  scene.add(fabric.drawing, passes.drawing({ ...passes.fullScreen, at: (i: number) => { 'use gpu'; const c = passes.fullScreen.at(i, 0); return passes.ScreenVertex({ position: d.vec4f(c.position.xy, 1, 1), uv: c.uv }); }, depthStencil: { depthCompare: 'less-equal', depthWriteEnabled: false }, pixelOf: (c) => { 'use gpu'; return d.vec4f(std.mix(d.vec3f(0.1,0.3,0.8), d.vec3f(0.6,0.7,0.8), c.uv.y), 1); }, only: 'color' }));
  light.shadow.add(fabric.caster);
  const glow = bloom.create(root, { source: screen.hdr });
  const final = finish.create(root, { format: surface.format, source: screen.hdr, glow, settings: { vignette: 0.3 } });
  for (const i of PIECES.keys()) if (i !== 1) washing.place(i);
  await root.compile();
  prints.record();
  const sim = clock.fixedStep({ step: STEP });
  let time = 0;
  const eye = d.vec3f();
  cloth.hand.write({ at: d.vec3f(), piece: 0xffffffff, eye: d.vec3f(), toward: d.vec3f(0,0,1), walls: 3.1 });
  return {
    frame(frame: Frame) {
      time += frame.dt;
      view.update(frame.dt);
      const steps = sim.update(frame.dt);
      wind.state.breeze = d.vec3f(0.5, 0.2, 2.2);
      for (let i = 0; i < steps; i++) washing.step(STEP, 1, -1);
      wind.write(frame.dt);
      const fresh = washing.write(eye, -1);
      fabric.write(time);
      const compute = frame.encoder.beginComputePass();
      if (fresh) cloth.lay(compute);
      for (let i = 0; i < steps; i++) cloth.step(compute);
      compute.end();
      light.shadow.record(frame);
      scene.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
