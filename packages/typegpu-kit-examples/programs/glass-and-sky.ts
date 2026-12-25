// Glass (transparent, see-through, refractive look) under a baked sky or an HDRI panorama skybox.
import {
  cameras,
  environment,
  finish,
  images,
  instances,
  lighting,
  meshPool,
  passes,
  pipelines,
  targets,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';

/** Your own shader as the sky: the kit's daylight, with a warm band at the horizon. */
const dusk = (direction: d.v3f) => {
  'use gpu';
  const glow = std.exp(std.abs(direction.y) * -10);
  return environment.daylight(direction) + d.vec3f(1, 0.4, 0.15) * glow;
};

export interface Options {
  /** The bytes of an equirectangular Radiance `.hdr`. Default `dusk`. */
  readonly hdr?: Uint8Array<ArrayBuffer>;
}

export async function createScene(root: TgpuRoot, surface: Surface, options: Options = {}) {
  const view = cameras.orbit(root, { size: surface, target: [0, 0.8, 0], distance: 6, pitch: 0.2 });
  // The sky lights every surface; `blur` softens only the background
  const sky = environment.create(root, { settings: { blur: 0.1 } });
  const light = lighting.create(root, {
    shadow: { extent: 10 },
    shading: { ambient: sky.ambient },
  });
  const panorama = options.hdr && images.create(root, images.decodeHdr(options.hdr));
  const source = sky.add(panorama ?? tgpu.fn(dusk).pipe(light.inject()));

  const pool = meshPool.create(root, { capacity: 2 });
  const ball = pool.add(meshes.sphere({ radius: 0.8 }));
  const slab = pool.add(meshes.plane({ width: 8, depth: 8 }));
  const solids = instances.create(root, pool, { capacity: 4 });
  solids.add(slab, { color: [0.5, 0.5, 0.52], roughness: 0.4 });
  solids.add(ball, { position: [-1.4, 0.8, -1], metallic: 1, roughness: 0.1 });
  // Transparent things live in a set of their own, drawn after the opaque ones
  const glasses = instances.create(root, pool, { capacity: 4 });
  glasses.add(ball, { position: [0.8, 0.8, 0.6], roughness: 0.05, opacity: 0.1 });

  const screen = targets.create(root, surface, {
    color: { format: 'rgba16float', samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
    hdr: { format: 'rgba16float', sampled: true },
  });
  const scene = passes
    .create(root, { color: screen.color, resolve: screen.hdr, depth: screen.depth, camera: view })
    .beneath(light.inject());
  const opaque = solids.renderer();
  const glass = glasses.renderer({ blend: 'clear', transmit: [0.85, 0.95, 0.9] });
  // Opaque, then the sky, then glass
  const drawn = [scene.add(opaque), scene.add(sky.background()), scene.add(glass)];
  const cast = light.shadow.add(opaque);
  const final = finish.create(root, { format: surface.format, source: screen.hdr });
  await pipelines.compile([sky, light, scene, final]);

  let baked = false;
  return {
    view,
    frame(frame: Frame) {
      if (!baked) sky.bake(frame, source); // once, or again when the sky changes
      baked = true;
      view.update(frame.dt);
      screen.fit();
      solids.flush();
      glasses.flush();
      light.shadow.record(frame, cast);
      scene.record(frame, drawn);
      final.record(frame, surface.view(frame));
    },
    destroy() {
      panorama?.destroy();
      for (const made of [scene, light, sky, solids, glasses, pool, screen]) made.destroy();
    },
  };
}
