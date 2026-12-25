// Trees as upright cut-out cards (billboards): lit by the scene, with depth and a shadow.
import {
  cameras,
  finish,
  images,
  instances,
  lighting,
  materials,
  meshPool,
  passes,
  pipelines,
  quads,
  shading,
  table,
  targets,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, type TgpuRoot } from 'typegpu';

export interface Options {
  /** Pictures of trees, of one size, clear round the tree and with its foot at the bottom. */
  readonly trees: readonly images.Picture[];
}

const COUNT = 400;
/** A card's width over its height. */
const WIDE = 2 / 3;
const UP = d.vec3f(0, 1, 0);

const Tree = table.define('Tree', {
  host: { foot: d.vec3f, height: d.f32, layer: d.u32 },
});

/** How much of a pixel the tree covers: the picture's outline, sharpened to one pixel. */
const coverOf = (alpha: number) => {
  'use gpu';
  return std.saturate((alpha - 0.5) / std.max(std.fwidth(alpha), 1e-3) + 0.5);
};

export async function createScene(root: TgpuRoot, surface: Surface, options: Options) {
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 1.6, 0],
    distance: 17,
    pitch: 0.24,
  });
  const light = lighting.create(root, {
    shadow: { extent: 44 },
    settings: {
      sunDirection: [0.7, 0.75, 0.35],
      sunColor: [1, 0.93, 0.8],
      skyTop: [0.5, 0.62, 0.8],
      skyBottom: [0.3, 0.32, 0.2],
    },
  });
  const pool = meshPool.create(root);
  const ground = instances.create(root, pool, { capacity: 1 });
  ground.add(pool.add(meshes.plane({ width: 60, depth: 60 })), { color: [0.2, 0.34, 0.08] });

  const album = images.array(root, options.trees);
  const layers = album.createView(d.texture2dArray(d.f32));
  const smooth = images.sampler(root, { wrap: 'clamp-to-edge' });
  const trees = table.create(root, Tree, { capacity: COUNT });
  for (let i = 0; i < COUNT; i++) {
    const [out, angle] = [3 + Math.sqrt(Math.random()) * 25, Math.random() * Math.PI * 2];
    const layer = Math.floor(Math.random() * options.trees.length);
    const foot = [Math.cos(angle) * out, 0, Math.sin(angle) * out] as const;
    trees.add({ foot, height: 2.2 + Math.random() * 1.8, layer });
  }
  const { foot, height, layer } = trees.gpu;

  /** The way across a tree: level, and square to the camera or, in the shadow map, to the sun. */
  const acrossOf = (row: number) => {
    'use gpu';
    return std.normalize(std.cross(UP, cameras.towards(cameras.current.$, foot(row))));
  };

  const cards = passes.drawing({
    label: 'trees',
    ...quads.each(trees.live(), (row) => {
      'use gpu';
      const size = d.vec2f(WIDE, 1) * height(row);
      return quads.moved(quads.along(foot(row), acrossOf(row), UP, size), d.vec2f(0, size.y / 2));
    }),
    alphaToCoverage: true,
    cutout: ({ local, size, row }) => {
      'use gpu';
      const uv = quads.uvOf(local, size);
      return coverOf(std.textureSample(layers.$, smooth.$, uv, layer(row)).a) <= 0;
    },
    pixelOf: ({ local, size, row }) => {
      'use gpu';
      const uv = quads.uvOf(local, size);
      const picture = std.textureSample(layers.$, smooth.$, uv, layer(row));
      const cover = coverOf(picture.a);
      // Rounded like the crown it shows, and out towards the sun, clear of the card's own shadow
      const across = acrossOf(row);
      const side = std.clamp((local.x / size.x) * 2, -0.9, 0.9);
      const out = std.cross(across, UP) * std.sqrt(1 - side * side) + across * side;
      const middle = foot(row) + UP * (local.y + size.y / 2);
      const at = middle + across * local.x + shading.towardsSun() * (size.x * 0.6);
      const point = shading.pointAt(at, std.normalize(out + UP * 0.4));
      return d.vec4f(shading.shade(materials.matte(picture.rgb), point), cover);
    },
  });

  const screen = targets.create(root, surface, {
    color: { format: 'rgba16float', samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
    hdr: { format: 'rgba16float', sampled: true },
  });
  const scene = passes
    .create(root, {
      color: screen.color,
      resolve: screen.hdr,
      depth: screen.depth,
      camera: view,
      clearColor: [0.35, 0.55, 0.8, 1],
    })
    .pipe(light.inject());
  scene.add(ground.renderer(), cards);
  light.shadow.add(cards);
  const final = finish.create(root, { format: surface.format, source: screen.hdr });
  await pipelines.compile([light, scene, final]);

  return {
    view,
    frame(frame: Frame) {
      view.update(frame.dt);
      light.shadow.record(frame);
      scene.record(frame);
      final.record(frame, surface.view(frame));
    },
    destroy() {
      for (const made of [scene, screen, light, ground, pool, trees, album]) made.destroy();
    },
  };
}
