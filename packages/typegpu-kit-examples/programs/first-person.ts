// A first-person (FPS) camera: look with the mouse or a finger, walk with WASD or a touch stick.
import {
  cameras,
  instances,
  lighting,
  meshPool,
  passes,
  pipelines,
  shading,
  targets,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { std, type TgpuRoot } from 'typegpu';

const EYE = 1.7;
/** Metres a second. */
const SPEED = 4;

/** Your own shader in the kit's renderer: a dark band every two metres up a wall. */
const Tower = instances.define('Tower', {
  material: (pixel, base) => {
    'use gpu';
    const wall = shading.Material(base);
    const band = std.saturate(std.cos(pixel.point.position.y * Math.PI) * 3 + 0.5);
    wall.color = base.color * std.mix(0.4, 1, band);
    return wall;
  },
});

export async function createScene(root: TgpuRoot, surface: Surface) {
  // At distance 0 the eye stands at the target and looks from there
  const view = cameras.orbit(root, {
    size: surface,
    target: [3, EYE, 3],
    distance: 0,
    pitch: 0,
    fov: 1.1,
    near: 0.05,
    far: 200,
    damping: 40,
  });
  const light = lighting.create(root, { shadow: { eye: view, cascades: 3, far: 60 } });
  const pool = meshPool.create(root);
  const box = pool.add(meshes.box());
  const things = instances.create(root, pool, { kind: Tower, capacity: 65 });
  things.add(pool.add(meshes.plane()), { scale: 80, color: [0.3, 0.34, 0.3] });
  for (let i = 0; i < 64; i++) {
    const height = 1 + (i % 5);
    const position = [((i % 8) - 3.5) * 6, height / 2, (Math.floor(i / 8) - 3.5) * 6] as const;
    things.add(box, { position, scale: [1.5, height, 1.5], color: [0.7, 0.5, 0.35] });
  }

  const screen = targets.create(root, surface, {
    color: { format: surface.format, samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
  });
  const scene = passes
    .create(root, {
      color: screen.color,
      resolve: surface,
      depth: screen.depth,
      camera: view,
      clearColor: [0.5, 0.65, 0.8, 1],
    })
    .pipe(light.inject());
  const renderer = things.renderer();
  scene.add(renderer);
  light.shadow.add(renderer);
  await pipelines.compile([light, scene]);

  /** How far each second goes ahead and to the right, from the held keys. */
  const held = { ahead: 0, right: 0 };

  return {
    view,
    /**
     * From `pointermove`: a drag, or the mouse's `movementX` and `movementY` while
     * `canvas.requestPointerLock()` holds, in pixels.
     */
    look(dx: number, dy: number) {
      cameras.turn(view.goal, dx, dy, { sensitivity: 0.0025 });
    },
    /** From W and S, and D and A, or a touch stick, each from -1 to 1. */
    walk(ahead: number, right: number) {
      held.ahead = ahead * SPEED;
      held.right = right * SPEED;
    },
    frame(frame: Frame) {
      cameras.walk(view.goal, held.ahead * frame.dt, held.right * frame.dt);
      view.update(frame.dt);

      light.shadow.record(frame);
      scene.record(frame);
    },
    destroy() {
      for (const made of [scene, light, things, pool, screen]) made.destroy();
    },
  };
}
