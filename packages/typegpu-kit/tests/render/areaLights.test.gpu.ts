import { meshes } from '@typegpu/kit/geometry';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { expect, it } from 'vitest';
import { mat4 } from 'wgpu-matrix';
import * as cameras from '../../src/cameras.ts';
import * as frames from '../../src/frames.ts';
import * as passes from '../../src/passes.ts';
import * as ao from '../../src/render/ao.ts';
import * as areaLights from '../../src/render/areaLights.ts';
import * as instances from '../../src/render/instances.ts';
import * as lighting from '../../src/render/lighting.ts';
import * as materials from '../../src/render/materials.ts';
import * as meshPool from '../../src/render/meshPool.ts';
import * as shading from '../../src/render/shading.ts';
import * as table from '../../src/table.ts';
import * as targets from '../../src/targets.ts';

type Vec3 = readonly [number, number, number];
type Panel = { readonly position: Vec3; readonly right: Vec3; readonly up: Vec3 };

const dark = { sunIntensity: 0, skyTop: [0, 0, 0], skyBottom: [0, 0, 0] } as const;
/** So long a range that the light hardly fades. */
const ENDLESS = 1e4;

const Surface = d.struct({ position: d.vec3f, normal: d.vec3f, material: shading.Material });

/** Shades surfaces seen from `eye` by `areas` alone, and returns their red. */
async function shaded(
  root: TgpuRoot,
  areas: areaLights.AreaLights,
  surfaces: readonly d.InferInput<typeof Surface>[],
  eye: Vec3,
) {
  const count = surfaces.length;
  const input = root.createBuffer(d.arrayOf(Surface, count), [...surfaces]).$usage('storage');
  const output = root.createBuffer(d.arrayOf(d.vec4f, count)).$usage('storage');
  const view = cameras.custom(root);
  view.write(mat4.lookAt(eye, [0, 0, 0], [0, 0, -1]), mat4.perspective(1, 1, 0.1, 100));
  const surface = input.as('readonly');
  const color = output.as('mutable');
  const kernel = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= count) return;
    const at = surface.$[gid.x];
    const lit = shading.shade(at.material, shading.pointAt(at.position, at.normal));
    color.$[gid.x] = d.vec4f(lit, 1);
  });
  root
    .pipe(view.inject())
    .pipe(lighting.create(root, { settings: dark }).inject())
    .pipe(areas.inject())
    .createComputePipeline({ compute: kernel })
    .dispatchWorkgroups(Math.ceil(count / 64));
  return (await output.read()).map(({ x }) => x);
}

/** Sums what `lit` returns for the light from each small part of a panel's front to the origin. */
function overPanel(panel: Panel, lit: (toLight: d.v3f, light: number) => number, steps = 200) {
  const [position, right, up] = [panel.position, panel.right, panel.up].map((v) => d.vec3f(...v));
  const front = std.cross(right!, up!);
  let sum = 0;
  for (let s = 0.5; s < steps; s++) {
    const column = position!.add(right!.mul((s / steps) * 2 - 1));
    for (let t = 0.5; t < steps; t++) {
      const at = column.add(up!.mul((t / steps) * 2 - 1));
      const toLight = std.normalize(at);
      const slant = Math.max(-std.dot(toLight, front), 0);
      sum += lit(toLight, (slant * 4) / (std.dot(at, at) * steps * steps * Math.PI));
    }
  }
  return sum;
}

it('lights a white surface by the share of its sky each panel fills, down to the horizon', async () => {
  const root = await gpuRoot();
  const lights = table.create(root, areaLights.AreaLight, {
    capacity: 1,
    defaults: { ...areaLights.WHITE, range: ENDLESS },
  });
  const areas = areaLights.create(root, lights);
  const lamp = lights.add({});
  const slope: Vec3 = [Math.sin(1), Math.cos(1), 0];
  const panels: (Panel & { normal: Vec3 })[] = [
    // Straight above, wide and close, then small and far
    { position: [0, 1, 0], right: [2, 0, 0], up: [0, 0, 1], normal: [0, 1, 0] },
    { position: [1, 6, 2], right: [0.2, 0, 0], up: [0, 0, 0.1], normal: [0, 1, 0] },
    // Standing half under the surface's horizon, then with one corner over a sloped one
    { position: [-2, 0, 0], right: [0, 0, -1], up: [0, 1, 0], normal: [0, 1, 0] },
    { position: [-2, 0.6, 0], right: [0, 0, -1.5], up: [0, 1.4, 0], normal: slope },
    // Wholly under it
    { position: [-2, -1.5, 0], right: [0, 0, -1], up: [0, 1, 0], normal: [0, 1, 0] },
  ];
  const material = materials.matte(d.vec3f(1));

  for (const { normal, ...panel } of panels) {
    lights.write(lamp, panel);
    lights.flush();
    const facing = d.vec3f(...normal);
    const at = { position: d.vec3f(), normal: facing, material };
    const white = await shaded(
      root,
      areaLights.create(root, lights, { specular: false }),
      [at],
      [0, 5, 0],
    );
    const share = overPanel(panel, (way, light) => Math.max(std.dot(way, facing), 0) * light);
    expect(white[0]).toBeCloseTo(share, 2);
  }

  // A smooth metal at the origin shows the panel where the eye's reflection meets it
  const mirror = {
    position: d.vec3f(),
    normal: d.vec3f(0, 1, 0),
    material: materials.metal(d.vec3f(1), 0),
  };
  lights.write(lamp, { position: [-3, 3, 0], right: [0, 0, -0.5], up: [0.5, 0.5, 0] });
  lights.flush();
  expect((await shaded(root, areas, [mirror], [3, 3, 0]))[0]).toBeCloseTo(1, 1);
  expect((await shaded(root, areas, [mirror], [3, 6, 0]))[0]).toBeLessThan(0.02);
  root.destroy();
});

it('reflects a panel in rough metal and plastic as the sum of points over it', async () => {
  const root = await gpuRoot();
  const lights = table.create(root, areaLights.AreaLight, { capacity: 1 });
  const areas = areaLights.create(root, lights);
  const lamp = { position: [-2, 2, 0], right: [0, 0, -1], up: [0.6, 0.6, 0] } as const;
  lights.add({ ...lamp, intensity: 1, color: [1, 1, 1], range: ENDLESS });
  lights.flush();
  const at = d.vec3f();
  const normal = d.vec3f(0, 1, 0);
  const point = { position: at, normal, view: std.normalize(d.vec3f(2, 2, 0)), pixel: d.vec2f() };
  const surfaces = [0.2, 0.32, 0.5, 0.7, 1].flatMap((roughness) => [
    materials.metal(d.vec3f(1), roughness),
    materials.metal(d.vec3f(0.2), roughness),
    materials.glossy(d.vec3f(), roughness),
  ]);
  const seen = await shaded(
    root,
    areas,
    surfaces.map((material) => ({ position: at, normal, material })),
    [2, 2, 0],
  );

  for (const [i, material] of surfaces.entries()) {
    const sum = overPanel(lamp, (way, light) => {
      return shading.pbr(material, point as never, way, d.vec3f(light)).x;
    });
    expect(
      seen[i]! / sum,
      `${material.metallic} metal, roughness ${material.roughness}`,
    ).toBeCloseTo(1, 1);
  }
  root.destroy();
});

const SIZE = 512;
/** Half the width of the panels, their height over the floor, and the height of the blocker. */
const HALF = 0.5;
const PANEL = 3;
const BLOCKER = 1;

/** A thin slab whose edge along Z lies at `edge`, with everything to its left under it. */
const slab = (edge: number) => ({
  position: [edge - 2, BLOCKER, 0] as const,
  scale: [4, 0.01, 6] as const,
});

/** The share that a point on the floor at `x` sees past `slab(0)` of a panel hung at `middle`. */
function pastSlab(x: number, middle: number, steps = 64) {
  let seen = 0;
  let all = 0;
  for (let i = 0; i < steps; i++) {
    for (let j = 0; j < steps; j++) {
      const across = middle + (((i + 0.5) / steps) * 2 - 1) * HALF - x;
      const along = (((j + 0.5) / steps) * 2 - 1) * HALF;
      const light = (across ** 2 + along ** 2 + PANEL ** 2) ** -2;
      all += light;
      if (x + (across * BLOCKER) / PANEL > 0) seen += light;
    }
  }
  return seen / all;
}

/** A square floor seen from above, by its front or by the back of a double-sided mesh. */
const floorOf = (facing: 1 | -1): meshPool.ModelData => ({
  images: [],
  meshes: [
    {
      positions: new Float32Array([-10, 0, -10, 10, 0, -10, 10, 0, 10, -10, 0, 10]),
      normals: new Float32Array([0, facing, 0, 0, facing, 0, 0, facing, 0, 0, facing, 0]),
      uvs: new Float32Array(8),
      indices: new Uint32Array(facing === 1 ? [0, 2, 1, 0, 3, 2] : [0, 1, 2, 0, 2, 3]),
      material: {
        color: [1, 1, 1, 1],
        emission: [0, 0, 0],
        roughness: 1,
        metallic: 0,
        textures: {},
        doubleSided: facing === -1,
      },
    },
  ],
});

interface StageOptions {
  readonly projection: Float32Array;
  readonly reversed?: boolean;
  /** The size of the depth and normals beside the picture. */
  readonly scale?: number;
  /** The share of the depth and normals that is drawn, a side. */
  readonly resolution?: number;
  /** Leaves the normals unwritten. */
  readonly flat?: boolean;
  readonly floor?: 1 | -1;
  readonly twoSided?: boolean;
  readonly boxes: readonly { position: Vec3; scale: Vec3 }[];
  /** Red first, then green, so each colour of the picture is one panel. */
  readonly panels: readonly { position: Vec3; direction: Vec3 }[];
}

/** Draws a white floor under two panels, and reads the share of each that every pixel sees. */
async function stageOf(options: StageOptions) {
  const root = await gpuRoot({ features: ['indirect-first-instance'] });
  const { projection, reversed = false, scale = 1, resolution = 1, twoSided = false } = options;
  const view = cameras.custom(root, { reversed });
  const size = { width: SIZE, height: SIZE };
  const screen = targets.create(root, size, {
    color: { format: 'rgba32float', sampled: true },
    depth: { format: 'depth32float' },
  });
  const seen = targets.create(
    root,
    size,
    {
      depth: { format: 'depth32float', sampled: true, scale },
      normal: { format: 'rg16float', sampled: true, scale },
    },
    { resolution },
  );
  screen.fit();
  seen.fit();

  const lights = table.create(root, areaLights.AreaLight, { capacity: 2 });
  const lamps = options.panels.map(({ position, direction }, i) =>
    lights.add({
      position,
      ...areaLights.facing(d.vec3f(...direction), HALF * 2, HALF * 2),
      color: i === 0 ? [1, 0, 0] : [0, 1, 0],
      intensity: 10,
      range: ENDLESS,
      twoSided: twoSided ? 1 : 0,
    }),
  );
  const switched = { on: true };
  const areas = areaLights.create(root, lights, {
    specular: false,
    shadow: {
      camera: view,
      depth: seen.depth,
      normal: seen.normal,
      count: 2,
      twoSided,
      enabled: () => switched.on,
    },
  });
  areas.shadow.cast(lamps);

  const pool = meshPool.create(root, { capacity: 2 });
  const things = instances.create(root, pool, { capacity: 4 });
  const [ground] = pool.add(floorOf(options.floor ?? 1)).meshes;
  things.add(ground!);
  const box = pool.add(meshes.box());
  const boxes = options.boxes.map((row) => things.add(box, row));

  const early = passes.create(root, {
    depth: seen.depth,
    camera: view,
    outputs: { normal: { target: seen.normal, write: ao.normal } },
  });
  const writing = options.flat ? early.without(early.outputs.normal) : early;
  const scene = passes
    .create(root, {
      color: screen.color,
      depth: screen.depth,
      camera: view,
      shared: [areas.shadow],
    })
    .beneath(lighting.create(root, { settings: dark }).inject())
    .beneath(areas.inject());
  const cast = areas.shadow.add(things.renderer());
  const first = writing.add(things.renderer());
  const drawn = scene.add(things.renderer());
  await Promise.all([areas.shadow.initAsync(), early.initAsync(), scene.initAsync()]);

  const loop = frames.create(root, (frame) => {
    lights.flush();
    things.flush();
    early.record(frame, first);
    areas.shadow.record(frame, cast);
    scene.record(frame, drawn);
  });
  let time = 0;
  const draw = async (at: Float32Array, count: number) => {
    for (let i = 0; i < count; i++) {
      view.write(at, projection);
      loop.run(time++ * 16);
    }
    return pixels(root, root.unwrap(screen.color.output));
  };
  /** Returns the light of each panel on a point, over a run of pixels. */
  const lightAt = (at: Float32Array, [x, y, z]: Vec3, image: Float32Array, run: number) => {
    const m = mat4.multiply(projection, at);
    const clip = [0, 1, 3].map((r) => m[r]! * x + m[4 + r]! * y + m[8 + r]! * z + m[12 + r]!);
    const column = Math.floor(((1 + clip[0]! / clip[2]!) / 2) * SIZE - run / 2 + 0.5);
    const row = Math.floor(((1 - clip[1]! / clip[2]!) / 2) * SIZE);
    return options.panels.map((_, channel) => {
      let sum = 0;
      for (let i = 0; i < run; i++) sum += image[(row * SIZE + column + i) * 4 + channel]!;
      return sum / run;
    });
  };
  let clear: (point: Vec3, run: number) => number[];

  return {
    root,
    things,
    boxes,
    draw,
    /** Draws a frame without shadows, for `sharesAt` to compare with. */
    async open(at: Float32Array) {
      switched.on = false;
      const image = await draw(at, 1);
      switched.on = true;
      clear = (point, run) => lightAt(at, point, image, run);
    },
    /**
     * Returns the share of each panel that a point sees, over a run of pixels. The floor is matte,
     * so its light looks the same from anywhere.
     */
    sharesAt(at: Float32Array, point: Vec3, image: Float32Array, run = 24) {
      const open = clear(point, run);
      return lightAt(at, point, image, run).map((light, k) => light / open[k]!);
    },
  };
}

const lens = mat4.perspective(1, 1, 0.1, 50);
/** Looks along X, so the light is even along a row. */
const from = (z: number) => mat4.lookAt([4, 3, z], [0, 0, z], [0, 1, 0]);
const looks = [
  ['in perspective', { projection: lens }],
  [
    'through a reversed orthographic camera',
    // Swapping near and far reverses the depth
    { projection: mat4.ortho(-2.5, 2.5, -2.5, 2.5, 50, 0.1), reversed: true },
  ],
  ['from depth at half the size', { projection: lens, scale: 0.5 }],
  ['on the back of a double-sided floor', { projection: lens, scale: 0.5, floor: -1 }],
  ['from part of a larger depth', { projection: lens, resolution: 0.5 }],
  ['from depth without normals', { projection: lens, scale: 0.5, flat: true }],
] as const;

it.each(looks)(
  'shades two panels apart, and follows casters and the camera, %s',
  async (_name, look) => {
    // The second panel hangs one unit to the right, so its shadow lies half a unit to the left
    const down: Vec3 = [0, -1, 0];
    const stage = await stageOf({
      ...look,
      boxes: [slab(0)],
      panels: [
        { position: [0, PANEL, 0], direction: down },
        { position: [1, PANEL, 0], direction: down },
      ],
    });
    const { things, boxes, draw, sharesAt } = stage;
    const seen = from(0);
    await stage.open(seen);
    const settled = await draw(seen, 40);
    for (const x of [0.75, 0.125, 0, -0.125, -0.25, -0.375, -0.5, -0.625, -1]) {
      for (const [k, share] of sharesAt(seen, [x, 0, 0], settled).entries()) {
        const off = share - pastSlab(x, k);
        expect(Math.abs(off), `panel ${k} at ${x} is off by ${off}`).toBeLessThan(0.15);
      }
    }

    // Each point in the soft edges keeps its share while the camera slides past
    const points = Array.from({ length: 400 }, (_none, i): Vec3 => {
      return [(i % 20) / 20 - 0.75, 0, Math.floor(i / 20) / 20 - 0.5];
    });
    const still = points.map((point) => sharesAt(seen, point, settled));
    await draw(from(-1.2), 30);
    let strayed = 0;
    for (let i = 1; i <= 12; i++) {
      const at = from(-1.2 + i / 10);
      const image = await draw(at, 1);
      for (const [j, point] of points.entries()) {
        for (const [k, share] of sharesAt(at, point, image, 1).entries()) {
          strayed += (share - still[j]![k]!) ** 2;
        }
      }
    }
    // Without the frames so far, or with them read from the wrong place, this is over 0.02
    expect(Math.sqrt(strayed / (12 * 400 * 2))).toBeLessThan(0.012);

    // The edge moves past every place, then back beyond them, without hiding one from the camera
    for (const [edge, share] of [
      [0.7, 0],
      [-1.6, 1],
    ] as const) {
      things.write(boxes[0]!, slab(edge));
      const image = await draw(seen, 8);
      for (const x of [0.5, 0, -0.5]) {
        expect(Math.abs(sharesAt(seen, [x, 0, 0], image)[0]! - share)).toBeLessThan(0.05);
      }
    }
    stage.root.destroy();
  },
);

it('draws no grid in a new soft edge at a high resolution', async () => {
  const stage = await stageOf({
    projection: lens,
    scale: 2,
    boxes: [slab(0)],
    panels: [{ position: [0, PANEL, 0], direction: [0, -1, 0] }],
  });
  const seen = mat4.lookAt([0, 0.9, 0], [0, 0, 0], [0, 0, -1]);
  const image = await stage.draw(seen, 1);
  // How far each pixel is off the middle of its neighbours, which an even slope never is
  let bent = 0;
  for (let i = SIZE; i < SIZE * (SIZE - 1); i++) {
    const [left, here, right] = [i - 1, i, i + 1].map((at) => image[at * 4]!);
    if (i % SIZE > 0 && i % SIZE < SIZE - 1) bent += (here! - (left! + right!) / 2) ** 2;
  }
  const lit = image[(SIZE - 1) * 4]!;
  // Means 3 pixels apart, rather than 4, leave 0.0047
  expect(Math.sqrt(bent / SIZE ** 2) / lit).toBeLessThan(0.003);
  stage.root.destroy();
});

it('leaves no blotches in the soft edge of a moving shadow', async () => {
  const stage = await stageOf({
    projection: lens,
    scale: 0.5,
    boxes: [slab(0)],
    panels: [{ position: [0, PANEL, 0], direction: [0, -1, 0] }],
  });
  const seen = mat4.lookAt([0, 1.4, 0], [0, 0, 0], [0, 0, -1]);
  let image = await stage.draw(seen, 20);
  let strayed = 0;
  const [moves, rows] = [8, SIZE / 4];
  for (let i = 1; i <= moves; i++) {
    stage.things.write(stage.boxes[0]!, slab(i * 0.03));
    image = await stage.draw(seen, 1);
    // The slab's edge runs down the picture, so each column has one share
    for (let x = 0; x < SIZE; x++) {
      const column = Array.from({ length: rows }, (_none, y) => {
        return image[((SIZE - rows) / 2 + y) * SIZE * 4 + x * 4]!;
      });
      const mean = column.reduce((sum, light) => sum + light) / rows;
      strayed += column.reduce((sum, light) => sum + (light - mean) ** 2, 0) / rows;
    }
  }
  const lit = image[(SIZE - 1) * 4]!;
  // One ray from every pixel leaves 0.0012
  expect(Math.sqrt(strayed / (moves * SIZE)) / lit).toBeLessThan(0.00095);
  stage.root.destroy();
});

it('shadows each side of a two-sided panel by what stands on that side', async () => {
  const stage = await stageOf({
    projection: lens,
    twoSided: true,
    // One before the panel, and one behind it to the right
    boxes: [
      { position: [0.7, 1, 0], scale: [0.02, 2, 4] },
      { position: [-0.7, 1, 1.5], scale: [0.02, 2, 2] },
    ],
    panels: [{ position: [0, 1, 0], direction: [1, 0, 0] }],
  });
  const seen = mat4.lookAt([0, 6, 0], [0, 0, 0], [0, 0, -1]);
  await stage.open(seen);
  const image = await stage.draw(seen, 30);
  const at = (x: number, z: number) => stage.sharesAt(seen, [x, 0, z], image)[0];
  expect(at(1.5, 1.5)).toBeLessThan(0.05);
  expect(at(1.5, -1.5)).toBeLessThan(0.05);
  expect(at(-1.5, 1.8)).toBeLessThan(0.05);
  expect(at(-1.5, -1.5)).toBeGreaterThan(0.95);
  stage.root.destroy();
});

it('lights a raised strip two pixels wide as fully as the floor around it', async () => {
  const width = 4 / SIZE;
  const stage = await stageOf({
    projection: mat4.ortho(-1, 1, -1, 1, 0.1, 10),
    boxes: [{ position: [0, 1, 0], scale: [width, 0.02, 4] }],
    panels: [{ position: [0, PANEL, 0], direction: [0, -1, 0] }],
  });
  const seen = mat4.lookAt([0, 5, 0], [0, 0, 0], [0, 0, -1]);
  await stage.open(seen);
  const image = await stage.draw(seen, 8);
  expect(stage.sharesAt(seen, [0, 1.01, 0], image, 2)[0]).toBeGreaterThan(0.95);
  stage.root.destroy();
});

it('keeps the ground dark under a lid, past where the maps show the ground itself', async () => {
  // The lid hides the panel from all of the floor, and the maps end at 2.6
  const stage = await stageOf({
    projection: mat4.perspective(1.8, 1, 0.1, 50),
    boxes: [{ position: [0, 0.88, 0], scale: [3, 0.02, 3] }],
    panels: [{ position: [0, 1, 0], direction: [0, -1, 0] }],
  });
  const seen = mat4.lookAt([0, 6, 0], [0, 0, 0], [0, 0, -1]);
  await stage.open(seen);
  const image = await stage.draw(seen, 20);
  for (const x of [2, 2.8]) {
    expect(stage.sharesAt(seen, [x, 0, 0], image, 8)[0], `at ${x}`).toBeLessThan(0.05);
  }
  stage.root.destroy();
});

it.each([400, 500, 600, 700])(
  'leaves an open floor lit when seen from %i units through standard depth',
  async (height) => {
    const stage = await stageOf({
      projection: mat4.perspective(6 / height, 1, 0.1, 3000),
      boxes: [],
      panels: [{ position: [0, PANEL, 0], direction: [0, -1, 0] }],
    });
    const seen = mat4.lookAt([0, height, 0], [0, 0, 0], [0, 0, -1]);
    await stage.open(seen);
    const image = await stage.draw(seen, 12);
    expect(stage.sharesAt(seen, [0, 0, 0], image, SIZE - 32)[0]).toBeGreaterThan(0.97);
    stage.root.destroy();
  },
);

async function pixels(root: TgpuRoot, texture: GPUTexture) {
  const bytesPerRow = SIZE * 16;
  const buffer = root.device.createBuffer({
    size: bytesPerRow * SIZE,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const copy = root.device.createCommandEncoder();
  copy.copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, [SIZE, SIZE]);
  root.device.queue.submit([copy.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const floats = new Float32Array(buffer.getMappedRange().slice(0));
  buffer.destroy();
  return floats;
}
