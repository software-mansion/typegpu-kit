import {
  cameras,
  instances,
  lighting,
  materials,
  meshPool,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, type TgpuRoot } from 'typegpu';
import { mat4 } from 'wgpu-matrix';
import { linear, litStage, SKY } from './stage.ts';

/** Trees along each side of the field. */
const SIDE = 21;

/** Metres between neighbours. */
const SPACING = 1.5;

/** Metres from the eye where the spheres hand over to the boxes. */
export const REACH = 7;

/** The fades the figure offers, in metres. */
export const FADES = [0, 2, 5] as const;
export type Fade = (typeof FADES)[number];
const WIDEST = 5;

/** The radius of the eye's walk, and its height. */
const WALK = 6;
const EYE_HEIGHT = 1.5;

export interface Options {
  /** Walks the eye; without it the eye stands still. Default true. */
  readonly motion?: boolean;
  /** Metres across which the renderers hand over. Default 2. */
  readonly fade?: Fade;
}

export async function createScene(root: TgpuRoot, surface: Surface, options: Options = {}) {
  const { motion = true } = options;

  const pool = meshPool.create(root);
  const sphere = pool.add(meshes.icosphere({ radius: 0.55, segments: 3 }));
  const box = pool.add(meshes.box({ width: 0.8, height: 0.8, depth: 0.8 }));
  const marker = pool.add(meshes.sphere({ radius: 0.35, segments: 16, rings: 8 }));
  const ground = pool.add(meshes.plane({ width: SIDE * SPACING + 2, depth: SIDE * SPACING + 2 }));
  pool.lod(sphere, box, { from: REACH, fade: WIDEST });

  const leaf = linear(0.35, 0.62, 0.3);
  const card = linear(0.9, 0.62, 0.3);
  const far = box.meshes[0].index;
  const fade = root.createUniform(d.f32, options.fade ?? 2);
  /** Stretches the distance around the hand-over, so one level fades across any width. */
  const stretched = (_row: number, metres: number) => {
    'use gpu';
    return REACH + ((metres - REACH) * WIDEST) / std.max(fade.$, 0.01);
  };
  const Tree = instances.define('Tree', {
    material: (pixel) => {
      'use gpu';
      if (pixel.mesh === far) return materials.matte(card);
      return materials.matte(leaf);
    },
  });
  const trees = instances.create(root, pool, { kind: Tree, capacity: SIDE * SIDE });
  const props = instances.create(root, pool, { capacity: 2 });

  for (let x = 0; x < SIDE; x++) {
    for (let z = 0; z < SIDE; z++) {
      const position = [
        (x - (SIDE - 1) / 2) * SPACING,
        0.5,
        (z - (SIDE - 1) / 2) * SPACING,
      ] as const;
      trees.add(sphere, { position });
    }
  }
  const walker = props.add(marker, { ...materials.glow(d.vec3f(1, 0.95, 0.85), 3) });
  props.add(ground, { ...materials.matte(linear(0.12, 0.11, 0.1)) });

  const light = lighting.create(root, { settings: { ...SKY, sunDirection: [0.4, 1, 0.3] } });

  const stage = litStage(root, surface, {
    camera: { target: [0, 0, 0], distance: 38, pitch: 1.1, yaw: 0.3 },
  });
  const { view, screen, final } = stage;
  const eye = cameras.custom(root);
  const lookAt = mat4.create();
  const lens = mat4.perspective(0.8, 1, 0.1, 100);

  const scene = stage.lit(light);

  const renderer = trees
    .renderer({ cull: true, eye })
    .pipe((cfg) => cfg.with(instances.distance, stretched));
  const drawn = [scene.add(renderer), scene.add(props.renderer())];
  let angle = 0;

  /** Places the eye on its walk, and its marker with it. */
  const walk = (dt: number) => {
    if (motion) angle += dt * 0.35;
    const position = [Math.cos(angle) * WALK, EYE_HEIGHT, Math.sin(angle) * WALK] as const;
    const ahead = [-Math.sin(angle) * WALK, EYE_HEIGHT, Math.cos(angle) * WALK] as const;

    mat4.lookAt(position, ahead, [0, 1, 0], lookAt);
    eye.write(lookAt, lens);
    props.write(walker, { position });
  };

  await Promise.all([scene.initAsync(), final.initAsync()]);

  return {
    /** Hands over across `metres` from now on. */
    fade: (metres: Fade) => fade.write(metres),

    frame(frame: Frame) {
      walk(frame.dt);
      view.update(frame.dt);
      screen.fit();
      scene.record(frame, drawn);
      stage.present(frame);
    },

    destroy() {
      for (const each of [trees, props]) each.destroy();
      pool.destroy();
      light.destroy();
      stage.destroy();
    },
  };
}
