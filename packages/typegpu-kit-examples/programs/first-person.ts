// A first-person (FPS) camera: look with the mouse, walk with WASD, a view matrix of your own.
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
import { mat4 } from 'wgpu-matrix';

const EYE = 1.7;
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
  const view = cameras.custom(root);
  const light = lighting.create(root, { shadow: { eye: view, cascades: 3, far: 60 } });
  const pool = meshPool.create(root, { capacity: 2 });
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
    .beneath(light.inject());
  const renderer = things.renderer();
  const drawn = scene.add(renderer);
  const cast = light.shadow.add(renderer);
  await pipelines.compile([light, scene]);

  const eye = [3, EYE, 3];
  let yaw = 0;
  let pitch = 0;
  /** Metres a second forwards and to the right, from the held keys. */
  const held = { forward: 0, right: 0 };
  const world = mat4.create();
  const projection = mat4.create();

  return {
    /** From `pointermove` while `canvas.requestPointerLock()` holds, in pixels. */
    look(movementX: number, movementY: number) {
      yaw -= movementX * 0.0025;
      pitch = Math.max(-1.5, Math.min(1.5, pitch - movementY * 0.0025));
    },
    /** From W and S, and D and A, each -1, 0 or 1. */
    walk(forward: number, right: number) {
      held.forward = forward * SPEED;
      held.right = right * SPEED;
    },
    frame(frame: Frame) {
      // At yaw 0 the camera looks down -Z
      const [sin, cos] = [Math.sin(yaw), Math.cos(yaw)];
      eye[0] += (held.right * cos - held.forward * sin) * frame.dt;
      eye[2] += (-held.right * sin - held.forward * cos) * frame.dt;
      const target = [
        eye[0] - sin * Math.cos(pitch),
        eye[1] + Math.sin(pitch),
        eye[2] - cos * Math.cos(pitch),
      ];
      mat4.lookAt(eye, target, [0, 1, 0], world);
      mat4.perspective(1.1, surface.width / surface.height, 0.05, 200, projection);
      view.write(world, projection); // every frame, even when nothing moves

      screen.fit();
      things.flush();
      light.shadow.record(frame, cast);
      scene.record(frame, drawn);
    },
    destroy() {
      for (const made of [scene, light, things, pool, screen]) made.destroy();
    },
  };
}
