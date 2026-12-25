// 2D: 10,000 animated sprites from a sprite sheet, moved, culled and sorted on the GPU, over a tile map.
import {
  cameras,
  images,
  passes,
  pipelines,
  quads,
  rows,
  sorter,
  table,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';

export interface Options {
  /** A sheet of the frames of a walk to the right, side by side. */
  readonly walk: images.Picture;
  /** Ground tiles of one size: plain, plain, a path across, a path up, and where they cross. */
  readonly tiles: readonly images.Picture[];
}

const COUNT = 10_000;
const FRAMES = 8;
const SIZE = d.vec2f(0.9, 1.2);
/** The tiles across and down the map, each a unit wide. */
const MAP = d.vec2f(96, 54);
/** A key the sort leaves out. */
const UNSEEN = 0xffff;

const Walker = table.define('Walker', {
  host: { speed: d.f32 },
  device: { feet: d.vec2f },
});

export async function createScene(root: TgpuRoot, surface: Surface, options: Options) {
  const view = cameras.flat(root, { size: surface, height: 16 });
  // Drawn straight to the surface, so the colours stay encoded as they are
  const sheet = images.create(root, options.walk, { color: 'linear' });
  const ground = images.array(root, options.tiles, { color: 'linear' });
  const frames = sheet.createView();
  const layers = ground.createView(d.texture2dArray(d.f32));
  const smooth = images.sampler(root, { wrap: 'clamp-to-edge' });
  const dt = root.createUniform(d.f32);

  const walkers = table.create(root, Walker, { capacity: COUNT });
  for (let i = 0; i < COUNT; i++) {
    const [x, y] = [Math.random() - 0.5, Math.random() - 0.5];
    const speed = (0.4 + Math.random()) * (i % 2 ? 1 : -1);
    walkers.add({ feet: [x * MAP.x, y * MAP.y], speed });
  }
  const { feet, speed, device } = walkers.gpu;

  // Those higher up the map stand farther back, so they draw first
  const keys = root.createBuffer(d.arrayOf(d.u32, COUNT)).$usage('storage');
  const written = keys.as('mutable');
  const order = sorter.order(root, keys, { skip: UNSEEN });
  const walk = rows.each(root.pipe(view.inject()), walkers.live(), (row) => {
    'use gpu';
    const at = feet(row) + d.vec2f(speed(row) * dt.$, 0);
    at.x -= std.sign(at.x) * std.step(MAP.x / 2, std.abs(at.x)) * MAP.x;
    device.$[row].feet = d.vec2f(at);
    const seen = cameras.sees(cameras.current.$, d.vec3f(at + d.vec2f(0, SIZE.y / 2), 0), 0.8);
    const back = d.u32(std.saturate(0.5 - at.y / MAP.y) * (UNSEEN - 1));
    written.$[row] = std.select(d.u32(UNSEEN), back, seen);
  });
  const sorted = keys.as('readonly');
  const backToFront: rows.Live = {
    capacity: COUNT,
    count: order.kept,
    slot: (entry) => {
      'use gpu';
      return sorted.$[entry];
    },
  };

  const crowd = passes.drawing({
    label: 'walkers',
    ...quads.each(backToFront, (row) => {
      'use gpu';
      const quad = quads.facing(d.vec3f(feet(row), 0), SIZE);
      quad.right *= std.sign(speed(row)); // mirrored on the way back
      return quads.moved(quad, d.vec2f(0, SIZE.y / 2));
    }),
    blend: pipelines.blend.over,
    pixelOf: ({ local, size, row }) => {
      'use gpu';
      const step = std.floor(std.abs(feet(row).x) * 6 + d.f32(row)) % FRAMES;
      const uv = (quads.uvOf(local, size) + d.vec2f(step, 0)) / d.vec2f(FRAMES, 1);
      const drawn = std.textureSample(frames.$, smooth.$, uv);
      return d.vec4f(drawn.rgb * drawn.a, drawn.a);
    },
  });

  // The whole map is one quad, so no edges meet: each pixel finds its tile
  const map = passes.drawing({
    label: 'map',
    ...quads.each({ capacity: 1 }, () => {
      'use gpu';
      return quads.facing(d.vec3f(), MAP);
    }),
    pixelOf: ({ local, size }) => {
      'use gpu';
      const at = quads.uvOf(local, size) * MAP;
      const cell = std.floor(at);
      const across = cell.y % 9 === 4;
      const up = cell.x % 12 === 5;
      let tile = d.u32((cell.x * 7 + cell.y * 3) % 5 === 0);
      if (across) tile = 2;
      if (up) tile = 3;
      if (across && up) tile = 4;
      // `at` runs on across tiles where its fraction jumps, so its slope picks the mip level
      const uv = std.fract(at);
      return std.textureSampleGrad(layers.$, smooth.$, uv, tile, std.dpdx(at), std.dpdy(at));
    },
  });

  const canvas = passes.create(root, { color: surface, camera: view });
  canvas.add(map, crowd);
  await pipelines.compile([walk, order, canvas]);

  return {
    view,
    frame(frame: Frame) {
      view.update(frame.dt);
      dt.write(frame.dt);
      const compute = frame.encoder.beginComputePass();
      walk.dispatch(compute);
      order.sort(compute);
      compute.end();
      canvas.record(frame);
    },
    destroy() {
      for (const made of [canvas, order, walkers, keys, ground, sheet]) made.destroy();
    },
  };
}
