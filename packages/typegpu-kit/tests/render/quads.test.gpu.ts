import * as cameras from '../../src/cameras.ts';
import * as lists from '../../src/lists.ts';
import * as passes from '../../src/passes.ts';
import * as pipelines from '../../src/pipelines.ts';
import * as quads from '../../src/render/quads.ts';
import * as sdf from '../../src/render/sdf.ts';
import * as sorter from '../../src/sorter.ts';
import * as table from '../../src/table.ts';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, std, type TgpuCommandEncoder, type TgpuRoot } from 'typegpu';
import { expect, it } from 'vitest';

const SIZE = 64;

/** A picture to draw into, whose pixels read back as four numbers each. */
function canvas(root: TgpuRoot, width = SIZE, height = SIZE, exact = false) {
  const format: 'rgba32float' | 'rgba8unorm' = exact ? 'rgba32float' : 'rgba8unorm';
  const texture = root.device.createTexture({
    size: [width, height],
    format,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const view = texture.createView();
  const bytesPerRow = Math.ceil((width * (exact ? 16 : 4)) / 256) * 256;
  return {
    width,
    height,
    pixelRatio: 1,
    format,
    view: () => view,

    async read(record: (encoder: TgpuCommandEncoder) => void) {
      const encoder = root.createCommandEncoder();
      record(encoder);
      const buffer = root.device.createBuffer({
        size: bytesPerRow * height,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      root
        .unwrap(encoder)
        .copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, [width, height]);
      encoder.submit();
      await buffer.mapAsync(GPUMapMode.READ);
      const mapped = buffer.getMappedRange().slice(0);
      const all = exact ? new Float32Array(mapped) : new Uint8Array(mapped);
      const stride = bytesPerRow / all.BYTES_PER_ELEMENT;
      return Array.from({ length: width * height }, (_, i) => {
        const at = Math.floor(i / width) * stride + (i % width) * 4;
        return Array.from(all.subarray(at, at + 4));
      });
    },
  };
}

/** One unit a pixel, with the origin in the middle. */
const flat = (root: TgpuRoot, width = SIZE, height = SIZE) => {
  const camera = cameras.flat(root, { size: { width, height }, height });
  camera.jump();
  return camera;
};
const orbit = (root: TgpuRoot, options: Partial<cameras.OrbitOptions> = {}) => {
  const size = { width: SIZE, height: SIZE };
  const camera = cameras.orbit(root, { size, target: [0, 0, 0], distance: 6, ...options });
  camera.jump();
  return camera;
};
const total = (pixels: number[][], channel: number) =>
  pixels.reduce((sum, pixel) => sum + pixel[channel]!, 0);

const X = d.vec3f(1, 0, 0);
/** Up a quad on the ground whose right is `X`. */
const AWAY = d.vec3f(0, 0, -1);

/** One quad placed by a uniform, that shows its `coverage` and an `sdf.fill` of it rounded. */
function measured(root: TgpuRoot, ground: boolean) {
  const Shape = d.struct({ middle: d.vec3f, size: d.vec2f, turn: d.f32, radius: d.f32 });
  const shape = root.createUniform(Shape);
  const drawing = passes.drawing({
    ...quads.each({ capacity: 1 }, () => {
      'use gpu';
      const at = shape.$;
      let quad = quads.facing(at.middle, at.size);
      if (ground) quad = quads.along(at.middle, X, AWAY, at.size);
      return quads.fringed(quads.turned(quad, at.turn));
    }),
    pixelOf: ({ local, size }) => {
      'use gpu';
      const radius = shape.$.radius;
      const past = std.abs(local) - size * 0.5 + radius;
      const box = std.length(std.max(past, d.vec2f())) + std.min(std.max(past.x, past.y), 0);
      return d.vec4f(quads.coverage(local, size), sdf.fill(box - radius), 0, 1);
    },
  });
  return { shape, drawing };
}

it.each([
  ['between pixels', [20.5, 9.2], 0, 0],
  ['turned', [20.5, 9.2], 0.6, 0],
  ['smaller than a pixel', [0.3, 0.3], 0, 0],
  ['thinner than a pixel, turned', [30, 0.2], 0.3, 0],
  ['rounded', [30, 14], 1.1, 5],
  ['round', [24, 24], 0, 12],
])('covers its area %s', async (_name, [width, height], turn, radius) => {
  const root = await gpuRoot();
  const page = canvas(root, SIZE, SIZE, true);
  const { shape, drawing } = measured(root, false);
  const pass = passes.create(root, { color: page, camera: flat(root) });
  shape.write({
    middle: d.vec3f(0.3, -0.4, 0),
    size: d.vec2f(width!, height!),
    turn,
    radius,
  });

  const pixels = await page.read((encoder) => pass.record(encoder, { drawings: [drawing] }));
  const area = width! * height!;
  expect(total(pixels, 0) / area).toBeCloseTo(1, 2);
  if (radius > 0) {
    expect(total(pixels, 1) / (area - (4 - Math.PI) * radius ** 2)).toBeCloseTo(1, 2);
  }
});

it('covers its area in perspective, nothing edge on or behind the camera, and all it runs under', async () => {
  const root = await gpuRoot();
  const page = canvas(root, SIZE, SIZE, true);
  const camera = orbit(root, { pitch: 0.35, yaw: 0.4 });
  const { shape, drawing } = measured(root, true);
  const pass = passes.create(root, { color: page, camera });
  const at = async (middle: d.v3f, size: d.v2f, turn = 0) => {
    shape.write({ middle, size, turn, radius: 0 });
    return page.read((encoder) => pass.record(encoder, { drawings: [drawing] }));
  };

  const corners = [
    [-1.05, 1.3],
    [1.45, 1.3],
    [1.45, -0.7],
    [-1.05, -0.7],
  ].map(([x, z]) => {
    const seen: [number, number, number] = [0, 0, 0];
    camera.projectAt([x!, 0, z!], seen);
    return [seen[0] * SIZE, seen[1] * SIZE] as const;
  });
  const twice = corners.reduce((sum, [ax, ay], i) => {
    const [bx, by] = corners[(i + 1) % 4]!;
    return sum + ax * by - bx * ay;
  }, 0);
  const area = Math.abs(twice) / 2;
  const seen = await at(d.vec3f(0.2, 0, 0.3), d.vec2f(2.5, 2));
  expect(total(seen, 0) / area).toBeCloseTo(1, 2);

  const [x, y, z] = cameras.eyeOf(camera.goal, [0, 0, 0]);
  expect(total(await at(d.vec3f(x * 2, 0, z * 2), d.vec2f(1)), 3), 'behind').toBe(0);
  const level = await at(d.vec3f(0, y, 0), d.vec2f(3));
  expect(level.flat().every(Number.isFinite)).toBe(true);
  expect(total(level, 0), 'edge on').toBeLessThan(0.5);

  const under = await at(d.vec3f(), d.vec2f(200));
  expect(under.at(-SIZE / 2)![0], 'the bottom of the picture').toBeCloseTo(1, 3);
  expect(under[SIZE / 2]![0], 'the sky').toBe(0);
});

it('leaves no gap and no pixel drawn twice between tiles moved from one quad', async () => {
  const root = await gpuRoot();
  const page = canvas(root, 128, 128);
  const camera = orbit(root, { target: [300, 0, 200] });
  const tiles = passes.drawing({
    ...quads.each({ capacity: 40 * 40 }, (row) => {
      'use gpu';
      const first = quads.along(d.vec3f(300, 0, 200), X, AWAY, d.vec2f(1));
      return quads.moved(first, d.vec2f(d.f32(row % 40), std.floor(d.f32(row) / 40)) - 20);
    }),
    pixelOf: () => {
      'use gpu';
      return d.vec4f(0.25);
    },
    blend: pipelines.blend.add,
  });
  const pass = passes.create(root, { color: page, camera });

  // Tiles placed one by one fail two in three of these views
  for (let i = 0; i < 40; i++) {
    camera.goal.yaw = i * 1.7;
    camera.goal.pitch = 1.1 + 0.35 * Math.cos(i * 2.3);
    camera.jump();
    const pixels = await page.read((encoder) => pass.record(encoder, { drawings: [tiles] }));
    expect(new Set(pixels.map(([red]) => red)), `view ${i}`).toEqual(new Set([64]));
  }
});

it('draws the rows of a table, a list and a sorted order upright, each with its own row', async () => {
  const root = await gpuRoot();
  const page = canvas(root);
  const Card = table.define('Card', { host: { x: d.f32 } });
  const cards = table.create(root, Card, { capacity: 4 });
  const [, gone] = [-24, 0, 24].map((x) => cards.add({ x }));
  cards.remove(gone!);
  const live = lists.create(root, cards.live(), { draws: [quads.STRIP] });

  const keys = root.createBuffer(d.arrayOf(d.u32, 4), [2, 9, 1, 9]).$usage('storage');
  const order = sorter.order(root, keys, { skip: 9 });
  const sorted = keys.as('readonly');
  const byKey = {
    capacity: 4,
    count: order.kept,
    slot: (entry: number) => {
      'use gpu';
      return sorted.$[entry]!;
    },
  };

  const drawn = (rows: Parameters<typeof quads.each>[0]) =>
    passes.drawing({
      ...quads.each(rows, (row) => {
        'use gpu';
        return quads.facing(d.vec3f(cards.gpu.x(row), 0, 0), d.vec2f(8));
      }),
      pixelOf: ({ local, size, row }) => {
        'use gpu';
        return d.vec4f(quads.uvOf(local, size), (d.f32(row) + 1) / 255, 1);
      },
    });
  const pass = passes.create(root, { color: page, camera: flat(root) });
  const drawings = [cards.live(), live.groups[0], byKey].map(drawn);
  await pipelines.compile([live, order]);

  for (const drawing of drawings) {
    const pixels = await page.read((encoder) => {
      const compute = encoder.beginComputePass();
      live.compact(compute);
      if (drawing === drawings[2]) order.sort(compute);
      compute.end();
      pass.record(encoder, { drawings: [drawing] });
    });
    // The top left and bottom right pixels of each quad, and nothing where the removed row was
    const at = (x: number, y: number) => pixels[y * SIZE + x];
    expect(at(4, 28)).toEqual([16, 16, 1, 255]);
    expect(at(11, 35)).toEqual([239, 239, 1, 255]);
    expect(at(52, 28)).toEqual([16, 16, 3, 255]);
    expect(at(32, 32)).toEqual([0, 0, 0, 0]);
  }
});

const badgeOf = () => {
  'use gpu';
  return quads.moved(quads.anchored(d.vec2f(1, 0), d.vec2f(10, 6)), d.vec2f(-3, -2));
};

it('keeps to its corner of any picture, the same in a pipeline without passes', async () => {
  const root = await gpuRoot();
  const badge = passes.drawing({
    ...quads.each({ capacity: 1 }, () => {
      'use gpu';
      return badgeOf();
    }),
    pixelOf: () => {
      'use gpu';
      return d.vec4f(1);
    },
  });

  const region = root.createUniform(passes.Region);
  const plain = root.with(passes.viewport, region).createRenderPipeline({
    vertex: ({ $vertexIndex }) => {
      'use gpu';
      const quad = badgeOf();
      return { $position: quads.toClip(quad, quads.cornerOf(quad, $vertexIndex)) };
    },
    fragment: () => {
      'use gpu';
      return d.vec4f(1);
    },
    targets: { format: 'rgba8unorm' },
    primitive: { topology: 'triangle-strip' },
  });

  for (const [width, height] of [
    [64, 64],
    [40, 90],
  ] as const) {
    const page = canvas(root, width, height);
    const pass = passes.create(root, { color: page });
    region.write({ size: d.vec2f(width, height), pixelRatio: 1 });
    const inPass = await page.read((encoder) => pass.record(encoder, { drawings: [badge] }));
    const alone = await page.read((encoder) => {
      const drawing = encoder.beginRenderPass({ colorAttachments: { view: page.view() } });
      drawing.setPipeline(plain);
      drawing.draw(4);
      drawing.end();
    });

    const lit = inPass.flatMap(([red], i) => (red ? [[i % width, Math.floor(i / width)]] : []));
    expect(lit).toHaveLength(60);
    expect([lit[0], lit.at(-1)]).toEqual([
      [width - 13, 2],
      [width - 4, 7],
    ]);
    expect(alone).toEqual(inPass);
  }
});
