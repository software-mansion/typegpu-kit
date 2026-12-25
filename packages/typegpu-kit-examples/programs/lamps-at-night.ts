// A night scene: a spot light, a moving point light (torch), their shadows, fog-dark sky and bloom.
import {
  bloom,
  cameras,
  finish,
  instances,
  lighting,
  meshPool,
  passes,
  pipelines,
  shading,
  table,
  targets,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { std, type TgpuRoot } from 'typegpu';

/** Your own shader in every lit surface: the bars of a cage around each lamp. */
const caged: shading.AttenuationHook = (point, toLight, distance, range, slot) => {
  'use gpu';
  const bars = std.smoothstep(-0.95, -0.7, std.cos(std.atan2(toLight.z, toLight.x) * 6));
  return bars * shading.reaching(point, toLight, distance, range, slot);
};

export async function createScene(root: TgpuRoot, surface: Surface) {
  const view = cameras.orbit(root, { size: surface, target: [0, 0.5, 0], distance: 9, pitch: 0.5 });
  // Each lamp is a row: move it, dim it or remove it like any other row
  const lamps = table.create(root, lighting.SpotLight, {
    capacity: 8,
    defaults: { ...lighting.WHITE_SPOT },
  });
  const light = lighting.create(root, {
    points: { table: lamps },
    pointShadow: { count: 2 },
    shading: { attenuation: caged },
    settings: { sunColor: [0, 0, 0], skyTop: [0.01, 0.012, 0.03], skyBottom: [0.004, 0.004, 0.01] },
  });
  const lantern = lamps.add({
    position: [-2, 4, 1],
    aim: [0.4, -1, -0.2],
    cone: lighting.cone(0.35, 0.6), // half-angles in radians: full light inside, none outside
    color: [0.6, 0.75, 1],
    intensity: 30,
    range: 12,
  });
  const torch = lamps.add({ position: [1, 1, 1], color: [1, 0.5, 0.15], intensity: 6, range: 8 });
  light.pointShadow.cast([lantern, torch]);

  const pool = meshPool.create(root, { capacity: 3 });
  const things = instances.create(root, pool, { capacity: 16 });
  things.add(pool.add(meshes.plane({ width: 16, depth: 16 })), { color: [0.35, 0.33, 0.3] });
  const pillar = pool.add(meshes.cylinder({ height: 1.6 }));
  for (let i = 0; i < 6; i++) {
    const angle = (i / 6) * Math.PI * 2;
    const position = [Math.cos(angle) * 3, 0.8, Math.sin(angle) * 3] as const;
    things.add(pillar, { position, color: [0.6, 0.55, 0.5] });
  }
  // The visible flame: emission above 1 is what blooms
  const flames = instances.create(root, pool, { capacity: 1 });
  const flame = flames.add(pool.add(meshes.sphere({ radius: 0.08 })), { emission: [12, 5, 1.5] });

  const screen = targets.create(root, surface, {
    color: { format: 'rgba16float', samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
    hdr: { format: 'rgba16float', sampled: true },
  });
  const scene = passes
    .create(root, { color: screen.color, resolve: screen.hdr, depth: screen.depth, camera: view })
    .beneath(light.inject());
  const solids = things.renderer();
  const drawn = [scene.add(solids), scene.add(flames.renderer())];
  const cast = light.pointShadow.add(solids); // not the flame, which would shade its own light
  const glow = bloom.create(root, { source: screen.hdr });
  const final = finish.create(root, { format: surface.format, source: screen.hdr, glow });
  await pipelines.compile([light, scene, glow, final]);

  return {
    view,
    frame(frame: Frame) {
      const [x, z] = [Math.cos(frame.time) * 1.8, Math.sin(frame.time) * 1.8];
      lamps.fields.position.set(torch, x, 1, z);
      lamps.fields.intensity.set(torch, 6 + Math.sin(frame.time * 17));
      flames.fields.position.set(flame, x, 1, z);

      view.update(frame.dt);
      screen.fit();
      for (const rows of [lamps, things, flames]) rows.flush();
      light.pointShadow.record(frame, cast);
      scene.record(frame, drawn);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
    destroy() {
      for (const made of [scene, glow, light, lamps, things, flames, pool, screen]) made.destroy();
    },
  };
}
