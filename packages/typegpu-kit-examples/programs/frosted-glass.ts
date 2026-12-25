// Glass that bends and blurs what is behind it (refraction, transmission, frosted glass).
import {
  cameras,
  environment,
  finish,
  instances,
  lighting,
  materials,
  meshPool,
  mipmaps,
  passes,
  pipelines,
  shading,
  skies,
  targets,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, type TgpuRoot } from 'typegpu';

/** How many times slower light travels in the glass. */
const INDEX = 1.5;
/** How far the bent light travels before it leaves, about the thickness of the glass. */
const THICKNESS = 0.8;
/** How wide the roughest glass blurs, as a share of the picture's height. */
const BLUR = 0.05;

export async function createScene(root: TgpuRoot, surface: Surface) {
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 0.6, 0],
    distance: 4.5,
    pitch: 0.2,
  });
  const sky = environment.create(root, { settings: { blur: 0.5 } });
  const studio = sky.add(skies.studio);
  const light = lighting.create(root, { shadow: {}, shading: { ambient: sky.ambient } });

  const pool = meshPool.create(root);
  const ball = pool.add(meshes.sphere({ radius: 0.6 }));
  const box = pool.add(meshes.box());
  const slab = pool.add(meshes.plane({ width: 30, depth: 30 }));
  const solids = instances.create(root, pool, { capacity: 16 });
  solids.add(slab, materials.matte(d.vec3f(0.5)));
  for (let i = 0; i < 9; i++) {
    const color = i % 2 ? d.vec3f(0.8, 0.2, 0.1) : d.vec3f(0.1, 0.3, 0.7);
    const position = [i * 0.5 - 2, 0.6, -1.4] as const;
    solids.add(box, { position, scale: [0.25, 1.2, 0.25], ...materials.matte(color) });
  }
  const glasses = instances.create(root, pool, { capacity: 4 });
  for (const [i, roughness] of [0.02, 0.25, 0.5].entries()) {
    const position = [i * 1.4 - 1.4, 0.6, 0.2] as const;
    glasses.add(ball, { position, ...materials.glossy(d.vec3f(0.92, 0.98, 0.95), roughness) });
  }

  const screen = targets.create(root, surface, {
    hdr: targets.HDR,
    depth: targets.DEPTH,
    behind: { format: 'rgba16float', sampled: true, scale: 0.5, mips: 7 },
  });
  // The picture without the glass at half size, each level blurrier than the last
  const behind = mipmaps.create(root, screen.behind, {
    combine: mipmaps.mean,
    source: screen.hdr,
  });
  const smooth = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
  });

  const refracted = (material: shading.Material, point: shading.Point) => {
    'use gpu';
    const bent = std.refract(point.view * -1, point.normal, 1 / INDEX);
    const clip = cameras.toClip(point.position + bent * THICKNESS);
    const uv = (clip.xy / clip.w) * d.vec2f(0.5, -0.5) + 0.5;
    // Counted in texels of the copy, so the blur is as wide at any resolution
    const texels = d.f32(std.textureDimensions(screen.behind.$).y) * BLUR * material.roughness;
    const level = std.log2(std.max(texels, 1));
    const seen = std.textureSampleLevel(screen.behind.$, smooth.$, uv, level).rgb;
    const facing = std.max(std.dot(point.normal, point.view), 0);
    const mirrored = 0.04 + 0.96 * std.pow(1 - facing, 5);
    return seen * material.color * (1 - mirrored) + shading.shadeClear(material, point, 0).rgb;
  };

  const opened = { color: screen.hdr, depth: screen.depth, camera: view };
  const scene = passes.create(root, opened).pipe(light.inject());
  const over = passes.create(root, { ...opened, shared: [screen.behind] }).pipe(light.inject());
  const solid = solids.renderer();
  scene.add(solid, sky.background());
  over.add(glasses.renderer().pipe((cfg) => cfg.with(instances.shade, refracted)));
  light.shadow.add(solid);
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    settings: { vignette: 0.35 },
  });
  await pipelines.compile([sky, light, scene, behind, over, final]);

  let baked = false;
  return {
    view,
    frame(frame: Frame) {
      if (!baked) sky.bake(frame, studio);
      baked = true;
      view.update(frame.dt);
      light.shadow.record(frame);
      scene.record(frame);
      behind.record(frame); // what the glass will look through
      over.record(frame, { clear: false });
      final.record(frame, surface.view(frame));
    },
    destroy() {
      for (const made of [scene, over, light, sky, solids, glasses, pool, screen]) made.destroy();
    },
  };
}
