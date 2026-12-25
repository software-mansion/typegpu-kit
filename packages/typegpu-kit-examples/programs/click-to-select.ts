// Click a box to light it up: raycast, pick, hover, select an object under the mouse or a finger.
import {
  cameras,
  instances,
  lighting,
  meshPool,
  passes,
  picker,
  pipelines,
  targets,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, type TgpuRoot } from 'typegpu';

const SIDE = 8;

export async function createScene(root: TgpuRoot, surface: Surface) {
  const view = cameras.orbit(root, { size: surface, target: [0, 0, 0], distance: 14, pitch: 0.7 });
  const light = lighting.create(root);
  const pool = meshPool.create(root, { capacity: 1 });
  const box = pool.add(meshes.roundedBox());
  const boxes = instances.create(root, pool, { capacity: SIDE * SIDE });
  for (let i = 0; i < SIDE * SIDE; i++) {
    const position = [((i % SIDE) - 3.5) * 1.4, 0, (Math.floor(i / SIDE) - 3.5) * 1.4] as const;
    boxes.add(box, { position, color: [0.2, 0.35, 0.6] });
  }

  const hits = picker.create(root, {
    camera: view,
    size: surface,
    ...boxes.live(),
    position: boxes.gpu.position,
    // World units around the centre that count as a hit
    radius: () => {
      'use gpu';
      return d.f32(0.6);
    },
  });

  const screen = targets.create(root, surface, {
    color: { format: surface.format, samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
  });
  const scene = passes
    .create(root, { color: screen.color, resolve: surface, depth: screen.depth, camera: view })
    .beneath(light.inject());
  const drawn = scene.add(boxes.renderer());
  await pipelines.compile([hits, scene]);

  let tap: { x: number; y: number } | undefined;
  let selected: instances.Id | undefined;

  return {
    view,
    /** `x` and `y` from 0 to 1 across the canvas: `event.offsetX / canvas.clientWidth`. */
    click(x: number, y: number) {
      tap = { x, y };
    },
    frame(frame: Frame) {
      // A frame or two after the click: the slot under the pointer, or null for empty space
      const slot = hits.result.take();
      if (slot !== undefined) {
        if (selected !== undefined) boxes.write(selected, { emission: [0, 0, 0] });
        selected = slot === null ? undefined : boxes.idAt(slot);
        if (selected !== undefined) boxes.write(selected, { emission: [0.9, 0.4, 0.05] });
      }

      view.update(frame.dt);
      screen.fit();
      boxes.flush();
      if (tap) {
        const compute = frame.encoder.beginComputePass();
        hits.pick(compute, tap.x, tap.y);
        compute.end();
        hits.result.capture(frame);
        tap = undefined;
      }
      scene.record(frame, drawn);
    },
    destroy() {
      for (const made of [scene, hits, boxes, pool, light, screen]) made.destroy();
    },
  };
}
