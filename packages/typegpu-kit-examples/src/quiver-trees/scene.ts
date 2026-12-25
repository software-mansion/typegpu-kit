import * as impostors from '@typegpu/kit/impostors';
import {
  bloom,
  cameras,
  finish,
  instances,
  lighting,
  materials,
  meshPool,
  passes,
  pipelines,
  targets,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, type TgpuRoot } from 'typegpu';
import type { Picture } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createGround, gravelly } from './ground.ts';
import { CLEARING, MODELS, plant, RADIUS, type ModelName } from './plain.ts';

const SAMPLES = 4;
const HDR = 'rgba16float';
const HAZE = [0.71, 0.51, 0.32] as const;
const COUNT = 8_000;
/** Mesh-to-impostor transition distance and transition width in metres from the camera. */
const NEAR = 40;
const FADE = 8;
/** Metres along each side of the ground, past the plain's edge into the haze. */
const GROUND_SIDE = RADIUS * 3;
/** Impostor roughness. Captures do not include the scan textures' roughness. */
const CARD_ROUGHNESS = 0.85;
/** Texels per atlas view. Leaves need more than boulders to hold up where cards meet meshes. */
const CARD_TEXELS: Readonly<Record<ModelName, number>> = {
  'quiver-tree-01': 256,
  'quiver-tree-02': 256,
  'boulder-02': 128,
  'boulder-05': 128,
};

export interface SceneOptions {
  /** Each model as `gltf.read` returns it. */
  readonly models: Readonly<Record<ModelName, meshPool.ModelData>>;
  /** Ground texture with RGB albedo and alpha height. */
  readonly ground: Picture;
  /** Trees and boulders on the plain. Default 8 000. */
  readonly count?: number;
  /**
   * Each impostor atlas's views per side and texels per view. Default 8, and 256 texels for trees
   * and 128 for boulders.
   */
  readonly atlas?: { readonly views?: number; readonly size?: number };
  /** Receives compilation progress as a fraction after each part finishes. */
  readonly onProgress?: (fraction: number) => void;
}

/**
 * Draws nearby trees and boulders as meshes, with captured impostors farther away. GPU culling
 * tests camera and shadow views separately.
 */
export async function createScene(root: TgpuRoot, surface: Surface, options: SceneOptions) {
  const { count = COUNT } = options;
  const screen = targets.create(root, surface, {
    scene: { format: HDR, samples: SAMPLES },
    depth: { format: 'depth24plus', samples: SAMPLES },
    hdr: { format: HDR, sampled: true },
  });
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 2.5, 0],
    distance: CLEARING * 0.75,
    yaw: 0.6,
    pitch: 0.12,
    pitchRange: [0.03, 1.3],
    distanceRange: [4, 150],
  });
  const light = lighting.create(root, {
    settings: {
      sunDirection: [0.75, 0.35, 0.45],
      sunColor: [1, 0.82, 0.62],
      sunIntensity: 2.6,
      skyTop: [0.45, 0.55, 0.75],
      skyBottom: [0.35, 0.25, 0.15],
      skyIntensity: 0.5,
      fogColor: HAZE,
      fogDensity: 0.006,
    },
    shadow: { extent: 60 },
  });
  const scene = passes
    .create(root, {
      color: screen.scene,
      depth: screen.depth,
      camera: view,
      resolve: screen.hdr,
      clearColor: [...HAZE, 1],
    })
    .pipe(light.inject());

  const pool = meshPool.create(root);
  const plane = meshes.plane({ width: GROUND_SIDE, depth: GROUND_SIDE });
  const plain = pool.add(plane, { surface: gravelly });
  const models = MODELS.map((name) => pool.add(options.models[name]));
  // Wait for model textures before capturing them
  await Promise.all(models.map((model) => model.ready));
  // The same meshes without a card in the distance, to compare
  const bare = models.map((model) => pool.group([model]));
  const atlases = models.map((model, i) => {
    const size = CARD_TEXELS[MODELS[i]];
    const atlas = impostors.create(root, pool, model, {
      views: 8,
      size,
      roughness: CARD_ROUGHNESS,
      ...options.atlas,
    });
    pool.lod(model, atlas.model, { from: NEAR, fade: FADE });
    return atlas;
  });
  const capturing = root.createCommandEncoder();
  for (const atlas of atlases) atlas.record(capturing);
  capturing.submit();

  const gravel = createGround(root, options.ground);
  const groundSet = instances.create(root, pool, { capacity: 1 });
  groundSet.add(plain, materials.matte(d.vec3f(1)));
  const things = instances.create(root, pool, { capacity: count });
  const bareThings = instances.create(root, pool, { capacity: count });
  for (const { model, position, rotation, scale, shade } of plant(count)) {
    const placed = { position, rotation, scale, color: [shade, shade, shade] };
    things.add(models[model], placed);
    bareThings.add(bare[model], placed);
  }

  // The ground casts no shadow, and nothing below it receives one
  const ground = groundSet.renderer().pipe(gravel.inject());

  scene.add(ground);

  /** Adds a renderer to the scene and the shadow, and returns what a frame draws in each. */
  const lit = (renderer: instances.Renderer) => {
    scene.add(renderer);
    light.shadow.add(renderer);
    return { shown: { drawings: [ground, renderer] }, casters: { drawings: [renderer] } };
  };
  // Cards overlap across the plain, so depth goes first and each pixel shades once
  const distant = things.renderer({ cull: true, eye: view, prepass: true });
  const readAs = (sampling: impostors.Sampling) => lit(distant.pipe(impostors.sampled(sampling)));

  const meshesOnly = lit(bareThings.renderer({ cull: true }));

  const glow = bloom.create(root, { source: screen.hdr });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    settings: { vignette: 0.35 },
  });

  const values = { impostors: true, sampling: 'blended' as impostors.Sampling };
  let withCards = readAs(values.sampling);
  const readings = new Map([[values.sampling, Promise.resolve(withCards)]]);
  await pipelines.compile([light, scene, glow, final], options);

  const settings: Settings<typeof values> = {
    values,
    knobs: { impostors: {}, sampling: { options: ['nearest', 'blended', 'parallax'] } },

    /**
     * Compiles each atlas sampling mode on first use. Cards keep the last mode while
     * compilation runs. Frames read `impostors` directly.
     */
    async write(key) {
      if (key !== undefined && key !== 'sampling') return;
      const { sampling } = values;
      let reading = readings.get(sampling);
      if (!reading) {
        const list = readAs(sampling);
        reading = pipelines.compile([light, scene]).then(() => list);
        readings.set(sampling, reading);
      }
      const list = await reading;
      if (values.sampling === sampling) withCards = list;
    },
  };

  return {
    view,
    settings,

    frame(frame: Frame) {
      view.update(frame.dt);

      const drawn = values.impostors ? withCards : meshesOnly;
      light.shadow.record(frame, drawn.casters);

      scene.record(frame, drawn.shown);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },

    destroy() {
      const sets = [groundSet, things, bareThings];
      for (const made of [screen, light, pool, gravel, ...atlases, ...sets, glow]) {
        made.destroy();
      }
    },
  };
}
