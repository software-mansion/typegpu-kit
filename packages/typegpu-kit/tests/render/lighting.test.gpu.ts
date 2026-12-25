import * as cameras from '../../src/cameras.ts';
import * as frames from '../../src/frames.ts';
import * as table from '../../src/table.ts';
import * as grid from '@typegpu/kit/grid';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, std, tgpu, type TgpuComputePipeline, type TgpuRoot } from 'typegpu';
import { expect, it } from 'vitest';
import { mat4 } from 'wgpu-matrix';
import * as passes from '../../src/passes.ts';
import * as lighting from '../../src/render/lighting.ts';
import * as materials from '../../src/render/materials.ts';
import * as shading from '../../src/render/shading.ts';

const Probe = d.struct({ position: d.vec3f, normal: d.vec3f, material: shading.Material });

const up = d.vec3f(0, 1, 0);
const white = materials.matte(d.vec3f(1));
const dark = { sunIntensity: 0, skyTop: [0, 0, 0], skyBottom: [0, 0, 0] } as const;

/** A table of white point lights, or spot lights aimed down, for `lighting.points`. */
const pointsIn = (root: TgpuRoot, capacity: number) =>
  table.create(root, lighting.PointLight, { capacity });
const spotsIn = (root: TgpuRoot, capacity: number) =>
  table.create(root, lighting.SpotLight, { capacity });

/** Something to flush before each frame, such as a table of lights. */
type Flushed = { flush(): void } | undefined;

/** A camera 5 above the origin, looking down. */
const fromAbove = (root: TgpuRoot) => {
  const view = cameras.custom(root);
  view.write(mat4.lookAt([0, 5, 0], [0, 0, 0], [0, 0, -1]), mat4.perspective(0.8, 1, 0.1, 50));
  return view;
};

/** An eye 2 above the ground looking down -z. */
const lookingOut = (root: TgpuRoot) => {
  const eye = cameras.custom(root);
  eye.write(mat4.lookAt([2, 2, 0], [2, 2, -1], [0, 1, 0]), mat4.perspective(0.8, 1, 0.1, 500));
  return eye;
};

/** Runs one frame that records `before`, then dispatches `pipeline` over `workgroups`. */
const dispatchOnce = (
  root: TgpuRoot,
  pipeline: TgpuComputePipeline,
  workgroups = 1,
  before?: (frame: frames.Frame) => void,
) =>
  frames
    .create(root, (frame) => {
      before?.(frame);
      const pass = frame.encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.dispatchWorkgroups(workgroups);
      pass.end();
    })
    .run(0);

const Corner = d.struct({ position: d.vec4f });
/** The two triangles of a square from -1 to 1. */
const corners = tgpu.const(
  d.arrayOf(d.vec2f, 6),
  [
    [-1, -1],
    [1, -1],
    [1, 1],
    [-1, -1],
    [1, 1],
    [-1, 1],
  ].map(([x, z]) => d.vec2f(x!, z!)),
);

/** Shades one point on the GPU, seen from above, through a pipeline made once. */
function probe(root: TgpuRoot, light: lighting.Lighting, lamps?: Flushed) {
  const input = root.createBuffer(Probe).$usage('storage');
  const output = root.createBuffer(d.vec3f).$usage('storage');
  const view = fromAbove(root);
  const point = input.as('readonly');
  const color = output.as('mutable');
  const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    color.$ = shading.shade(point.$.material, shading.pointAt(point.$.position, point.$.normal));
  });

  const pipeline = root
    .pipe(view.inject())
    .pipe(light.inject())
    .createComputePipeline({ compute: kernel });

  const loop = frames.create(root, (frame) => {
    lamps?.flush();
    const pass = frame.encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.dispatchWorkgroups(1);
    pass.end();
  });

  let time = 0;
  return async (material = white) => {
    input.write({ position: d.vec3f(), normal: up, material });
    loop.run(time++);
    return output.read();
  };
}

it('lights a surface by the sun and the sky, as the CPU does', async () => {
  const root = await gpuRoot();

  const flat = lighting.create(root, {
    shading: { reflect: shading.lambert },
    settings: { sunDirection: [0, 1, 0], skyTop: [0, 0, 0], skyBottom: [0, 0, 0] },
  });
  expect([...(await probe(root, flat)())]).toEqual([1, 1, 1]);

  const lit = lighting.create(root, {
    settings: { sunDirection: [0, 1, 0], skyTop: [0.2, 0.2, 0.2], skyBottom: [0, 0, 0] },
  });
  const zero = d.vec2f();
  const facing = shading.Point({ position: d.vec3f(), normal: up, view: up, uv: zero, uv1: zero });
  const sun = shading.pbr(white, facing, up, d.vec3f(1)).x;

  // What the surface reflects of the sky at roughness 1 is missing from its diffuse light.
  const mirrored = shading.reflectance(d.vec3f(0.04), 1, 1).x;
  expect((await probe(root, lit)()).x).toBeCloseTo(sun + 0.2, 3);

  // skyReflection multiplies the reflection alone.
  const bright = lighting.create(root, {
    settings: {
      sunDirection: [0, 1, 0],
      skyTop: [0.2, 0.2, 0.2],
      skyBottom: [0, 0, 0],
      skyReflection: 10,
    },
  });
  expect((await probe(root, bright)()).x).toBeCloseTo(sun + 0.2 * (1 + 9 * mirrored), 3);

  root.destroy();
});

it('shades by the light around a point, darkening its reflection alone by the occlusion', async () => {
  const root = await gpuRoot();
  const facing = 0.6;
  const out = root.createMutable(d.arrayOf(d.vec3f, 2));
  const read = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const zero = d.vec2f();
    const view = d.vec3f(std.sqrt(1 - facing * facing), facing, 0);
    const point = shading.Point({ position: d.vec3f(), normal: up, view, uv: zero, uv1: zero });
    const shaded = materials.matte(d.vec3f(0.5));
    shaded.occlusion = 0.4;
    out.$[0] = shading.surrounded(shaded, point, d.vec3f(2), d.vec3f());
    out.$[1] = shading.surrounded(shaded, point, d.vec3f(), d.vec3f(2));
  });
  root.createComputePipeline({ compute: read }).dispatchWorkgroups(1);
  const [diffuse, reflected] = await out.read();

  const { roughness } = materials.matte(d.vec3f(0.5));
  const seen = shading.specularOcclusion(facing, 0.4, roughness);
  const weight = shading.reflectance(d.vec3f(0.04), roughness, facing).x;
  expect(diffuse!.x).toBeCloseTo(1 - weight, 5);
  expect(seen).toBeLessThan(1);
  expect(reflected!.x).toBeCloseTo(2 * weight * seen, 5);
  root.destroy();
});

it('caps what shade returns at the largest half float, under a mirror sun and a light 1 mm away', async () => {
  const root = await gpuRoot();
  const mirror = materials.metal(d.vec3f(1), 0);

  const sunny = lighting.create(root, { settings: { sunDirection: [0, 1, 0], sunIntensity: 3 } });
  const glare = [...(await probe(root, sunny)(mirror))];

  const lamps = pointsIn(root, 1);
  const near = lighting.create(root, { settings: dark, lights: [lighting.points(lamps)] });
  lamps.add({ position: [0, 0.001, 0] });
  const close = [...(await probe(root, near, lamps)())];

  for (const value of [...glare, ...close]) {
    expect(value).toBeGreaterThan(1000);
    expect(value).toBeLessThanOrEqual(65504);
  }
  root.destroy();
});

it('turns point lights on and off without a new pipeline, reading a table it leaves alive', async () => {
  const root = await gpuRoot();
  const lamps = pointsIn(root, 4);
  const light = lighting.create(root, {
    settings: dark,
    shading: { reflect: shading.lambert },
    lights: [lighting.points(lamps)],
  });
  const shade = probe(root, light, lamps);

  const lamp = lamps.add({ position: [0, 2, 0], intensity: 4, range: 10 });
  lamps.add({ position: [0, 12, 0], intensity: 100, range: 10 });
  expect((await shade()).x).toBeCloseTo(4 * shading.falloff(2, 10), 5);

  lamps.remove(lamp);
  expect((await shade()).x).toBe(0);
  // A light exactly at the surface has no direction to light it from
  lamps.add({ position: [0, 0, 0], intensity: 4, range: 10 });
  expect([...(await shade())]).toEqual([0, 0, 0]);
  // It reads a table made before it, which it leaves alive
  light.destroy();
  expect(lamps.count).toBe(2);
  lamps.destroy();
  root.destroy();
});

/** The light in a slot of a `lighting.PointLight` table, for `lighting.points`. */
const lampAt = (slot: number) => {
  'use gpu';
  return lighting.Light({
    position: lighting.PointLight.position(slot),
    range: lighting.PointLight.range(slot),
    color: lighting.PointLight.color(slot),
    intensity: lighting.PointLight.intensity(slot),
  });
};

it('lights the same from a table, from a light function, and from the candidates a grid holds', async () => {
  const root = await gpuRoot();
  const LAMPS = 32;
  const SIGHT = 3;
  const SIDE = 12;

  // Lamps scattered over a floor, each reaching at most SIGHT, and points to shade on the floor
  // and on walls facing four ways.
  let seed = 3;
  const next = () => {
    seed = (seed * 16807) % 2147483647;
    return seed / 2147483647;
  };
  const inputs = Array.from({ length: LAMPS - 1 }, () => ({
    position: [next() * 16 - 8, 0.3 + next() * 2, next() * 16 - 8] as const,
    range: 1 + next() * (SIGHT - 1),
    color: [next(), next(), next()] as const,
    intensity: 1 + next() * 3,
  }));
  const normals = [d.vec3f(0, 1, 0), d.vec3f(1, 0, 0), d.vec3f(0, 0, -1), d.vec3f(-1, 0.5, 0)];
  const probes = Array.from({ length: SIDE * SIDE }, (_, i) => ({
    position: d.vec3f(
      ((i % SIDE) / (SIDE - 1)) * 17 - 8.5,
      0,
      (Math.floor(i / SIDE) / (SIDE - 1)) * 17 - 8.5,
    ),
    normal: normals[i % normals.length],
  }));

  const Surface = d.struct({ position: d.vec3f, normal: d.vec3f });
  const surfaces = root.createBuffer(d.arrayOf(Surface, probes.length), probes).$usage('storage');
  const colors = root.createBuffer(d.arrayOf(d.vec3f, probes.length)).$usage('storage');
  const view = cameras.custom(root);
  view.write(mat4.lookAt([0, 9, 4], [0, 0, 0], [0, 1, 0]), mat4.perspective(0.8, 1, 0.1, 50));

  const surface = surfaces.as('readonly');
  const color = colors.as('mutable');
  const kernel = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= probes.length) return;
    const at = surface.$[gid.x];
    const matte = materials.matte(d.vec3f(1));
    color.$[gid.x] = shading.shade(matte, shading.pointAt(at.position, at.normal));
  });

  const lamps = table.create(root, lighting.PointLight, { capacity: LAMPS });
  const cells = grid.create(root, lamps.live(), {
    low: d.vec3f(-9, 0, -9),
    size: d.vec3f(18, 3, 18),
    sight: SIGHT,
    position: lamps.gpu.position,
  });

  const { candidates } = cells;
  const everySlot = (_position: d.v3f, _r: number) => {
    'use gpu';
    return lighting.Span({ first: 0, count: LAMPS });
  };
  const listed: grid.Candidates = {
    ranges: 1,
    range: everySlot,
    slot: (index) => {
      'use gpu';
      return index;
    },
  };

  const lampLight = tgpu.fn(lampAt).pipe(lamps.inject());
  const lit = (lights: lighting.Lights) =>
    lighting.create(root, { settings: dark, lights: [lights] });
  const lightings = {
    table: lit(lighting.points(lamps)),
    listed: lit(lighting.points(lamps, { candidates: listed })),
    light: lit(lighting.points({ count: LAMPS, light: lampLight })),
    cells: lit(lighting.points({ light: lampLight }, { candidates })),
  };
  for (const input of inputs) lamps.add(input);
  // A bright light of range 0 among them, which lights nothing.
  const unlit = lamps.add({ position: [0, 1, 0], color: [1, 1, 1], intensity: 100, range: 0 });

  const shade = async (light: lighting.Lighting) => {
    const pipeline = root
      .pipe(view.inject())
      .pipe(light.inject())
      .createComputePipeline({ compute: kernel });
    frames
      .create(root, (frame) => {
        lamps.flush();
        const pass = frame.encoder.beginComputePass();
        cells.sort(pass);
        pass.setPipeline(pipeline);
        pass.dispatchWorkgroups(Math.ceil(probes.length / 64));
        pass.end();
      })
      .run(0);
    return (await colors.read()).flatMap((each) => [...each]);
  };

  const expected = await shade(lightings.table);
  expect(expected.filter((value) => value > 0.01).length).toBeGreaterThan(probes.length / 2);
  for (const each of [lightings.listed, lightings.light, lightings.cells]) {
    const shaded = await shade(each);
    for (const [i, value] of shaded.entries()) {
      expect(Math.abs(value - expected[i])).toBeLessThanOrEqual(1e-6 * Math.max(1, expected[i]));
    }
  }
  lamps.remove(unlit);
  expect(await shade(lightings.table)).toEqual(expected);

  root.destroy();
});

it('adds what a clear surface reflects whole, and scales its diffuse light and fog by its opacity', async () => {
  const root = await gpuRoot();
  const Out = d.struct({ full: d.vec3f, reflected: d.vec3f, clear: d.vec4f, opaque: d.vec4f });
  const output = root.createBuffer(Out).$usage('storage');
  const out = output.as('mutable');
  const view = fromAbove(root);

  // Seen from straight above under a sun straight above: the highlight's middle.
  const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const point = shading.pointAt(d.vec3f(), d.vec3f(0, 1, 0));
    const glass = materials.glossy(d.vec3f(0.8, 0.9, 1), 0.2);
    out.$ = Out({
      full: shading.shade(glass, point),
      // A dielectric's reflectance doesn't depend on its colour: black, it only reflects.
      reflected: shading.shade(materials.glossy(d.vec3f(), 0.2), point),
      clear: shading.shadeClear(glass, point, 0.1),
      opaque: shading.shadeClear(glass, point, 1),
    });
  });

  const run = async (light: lighting.Lighting) => {
    const pipeline = root
      .pipe(view.inject())
      .pipe(light.inject())
      .createComputePipeline({ compute: kernel });
    dispatchOnce(root, pipeline);
    return output.read();
  };

  const clearAir = lighting.create(root, {
    settings: { ...dark, sunIntensity: 1, sunDirection: [0, 1, 0] },
  });
  const { full, reflected, clear, opaque } = await run(clearAir);
  for (let c = 0; c < 3; c++) {
    expect(opaque[c]).toBeCloseTo(full[c], 4);
    expect(clear[c]).toBeCloseTo(full[c] * 0.1 + reflected[c] * 0.9, 4);
  }
  expect([clear.w, opaque.w]).toEqual([...Float32Array.of(0.1, 1)]);
  // The highlight outshines the diffuse light, so a surface that only dims it would lose it.
  expect(clear.x).toBeGreaterThan(full.x * 0.1 * 5);

  // Fog over the point: the opacity's share of it, the rest left to the fog behind, seen through.
  const foggy = lighting.create(root, {
    settings: {
      ...dark,
      sunIntensity: 1,
      sunDirection: [0, 1, 0],
      fogColor: [1, 1, 1],
      fogDensity: 0.2,
    },
  });
  const fogged = await run(foggy);
  const haze = 1 - Math.exp(-0.2 * 5);
  expect(fogged.clear.x).toBeCloseTo(
    fogged.full.x * 0.1 + fogged.reflected.x * 0.9 - haze * 0.9,
    4,
  );

  root.destroy();
});

it('fogs by distance from where it starts, thinning with height', async () => {
  const root = await gpuRoot();
  const glowing = materials.glow(d.vec3f(1), 1);

  const even = lighting.create(root, {
    settings: { ...dark, fogColor: [0, 0, 0], fogDensity: 0.1 },
  });
  expect((await probe(root, even)(glowing)).x).toBeCloseTo(Math.exp(-0.5), 4);

  // From y = 5 down to y = 0, the density 0.1 e^(-y/2) integrates to 0.2 (1 - e^-2.5).
  const low = lighting.create(root, {
    settings: { ...dark, fogColor: [0, 0, 0], fogDensity: 0.1, fogFalloff: 0.5 },
  });
  const depth = 0.2 * (1 - Math.exp(-2.5));
  expect((await probe(root, low)(glowing)).x).toBeCloseTo(Math.exp(-depth), 4);

  // Starting 2 from the eye, the fog spans y = 3 down to y = 0; starting past the point, nothing.
  const late = lighting.create(root, {
    settings: { ...dark, fogColor: [0, 0, 0], fogDensity: 0.1, fogFalloff: 0.5, fogStart: 2 },
  });
  expect((await probe(root, late)(glowing)).x).toBeCloseTo(
    Math.exp(-0.2 * (1 - Math.exp(-1.5))),
    4,
  );
  late.settings.patch({ fogStart: 6 });
  expect((await probe(root, late)(glowing)).x).toBeCloseTo(1, 4);

  // haze is the fog's share, by which heightFog adds the fog's colour.
  const tinted = lighting.create(root, {
    settings: { ...dark, fogColor: [0.5, 0.25, 1], fogDensity: 0.1, fogFalloff: 0.5 },
  });
  const output = root.createBuffer(d.vec4f).$usage('storage');
  const out = output.as('mutable');
  const view = fromAbove(root);
  const pipeline = root
    .pipe(view.inject())
    .pipe(tinted.inject())
    .createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
        'use gpu';
        const point = shading.pointAt(d.vec3f(), d.vec3f(0, 1, 0));
        out.$ = d.vec4f(shading.heightFog(point).added, shading.haze(point));
      }),
    });
  dispatchOnce(root, pipeline);
  const [r, g, b, haze] = [...(await output.read())];
  expect(haze).toBeCloseTo(1 - Math.exp(-depth), 4);
  [r, g, b].forEach((value, c) => expect(value).toBeCloseTo([0.5, 0.25, 1][c] * haze!, 5));

  root.destroy();
});

it('shades from the cascade that holds each point, sharp near the eye and out to far', async () => {
  const root = await gpuRoot();
  const eye = lookingOut(root);
  const light = lighting.create(root, {
    settings: { sunDirection: [0, 1, 0] },
    shadow: { eye, cascades: 3, far: 120, size: 512, filter: 1 },
  });

  // A roof 2 units across, 1 above the ground, over each of three points down the view.
  const depths = [3, 30, 100];
  const along = tgpu.const(
    d.arrayOf(d.f32, 3),
    depths.map((depth) => -depth),
  );
  const roofs = passes.drawing({
    Vertex: Corner,
    at: (vertex: number, instance: number) => {
      'use gpu';
      const corner = corners.$[vertex];
      const world = d.vec3f(corner.x, 1, corner.y + along.$[instance]);
      return Corner({ position: cameras.current.$.viewProjection * d.vec4f(world, 1) });
    },
    draw: (pass) => pass.draw(6, 3),
  });

  const probes = depths.flatMap((depth) => [d.vec3f(0, 0, -depth), d.vec3f(3, 0, -depth)]);
  const output = root.createBuffer(d.arrayOf(d.vec2f, probes.length)).$usage('storage');
  const out = output.as('mutable');
  const at = root.createBuffer(d.arrayOf(d.vec3f, probes.length), probes).$usage('storage');
  const points = at.as('readonly');
  const kernel = tgpu.computeFn({ workgroupSize: [1], in: { gid: d.builtin.globalInvocationId } })(
    ({ gid }) => {
      'use gpu';
      const point = shading.pointAt(points.$[gid.x], d.vec3f(0, 1, 0));
      out.$[gid.x] = d.vec2f(d.f32(shading.cascadeOf(point).index), shading.sunShadowed(point));
    },
  );
  const probing = root
    .pipe(eye.inject())
    .pipe(light.inject())
    .createComputePipeline({ compute: kernel });

  dispatchOnce(root, probing, probes.length, (frame) =>
    light.shadow.record(frame, { drawings: [roofs] }),
  );

  const read = await output.read();
  expect(read.map((each) => each.x)).toEqual([0, 0, 1, 1, 2, 2]);
  expect(read.map((each) => each.y)).toEqual([0, 1, 0, 1, 0, 1]);
  root.destroy();
});

it('shadows an awning from a point light on both sides of where two cube faces meet, and from a narrow spot', async () => {
  const root = await gpuRoot();
  const lamps = spotsIn(root, 2);
  const shadow = lighting.pointShadow(root, lamps, { count: 2, size: 512, filter: 1 });
  const lamp = lamps.add({ position: [0, 0, 0], range: 10 });
  const spot = lamps.add({
    position: [20, 0, 0],
    range: 10,
    aim: [0, 1, 0],
    cone: lighting.cone(0.3, 0.5),
  });
  shadow.cast([lamp, spot]);

  // A tile 1 above each light, whose shadow on the awning 2 above the lamp crosses x = 2, where
  // the lamp's +y face meets its +x face.
  const tiles = tgpu.const(d.arrayOf(d.vec4f, 2), [
    d.vec4f(1, 0, 0.4, 0.5),
    d.vec4f(20, 0, 0.2, 0.2),
  ]);
  const cast = passes.drawing({
    Vertex: Corner,
    at: (vertex: number, instance: number) => {
      'use gpu';
      const corner = corners.$[vertex];
      const tile = tiles.$[instance];
      const world = d.vec3f(tile.x + corner.x * tile.z, 1, tile.y + corner.y * tile.w);
      return Corner({ position: cameras.current.$.viewProjection * d.vec4f(world, 1) });
    },
    draw: (pass) => pass.draw(6, 2),
  });

  const Probe2 = d.struct({ position: d.vec3f, light: d.vec4f });
  const fromLamp = d.vec4f(0, 0, 0, 0);
  const fromSpot = d.vec4f(20, 0, 0, 1);
  const probes = [
    [0.5, 0],
    [1.9, 0],
    [1.98, 0],
    [2.02, 0],
    [2.1, 0],
    [3.5, 0],
    [1.98, 1.5],
    [2.02, 1.5],
  ]
    .map(([x, z]) => ({ position: d.vec3f(x!, 2, z!), light: fromLamp }))
    .concat([
      { position: d.vec3f(20, 2, 0), light: fromSpot },
      { position: d.vec3f(20.7, 2, 0), light: fromSpot },
    ]);
  const input = root.createBuffer(d.arrayOf(Probe2, probes.length), probes).$usage('storage');
  const output = root.createBuffer(d.arrayOf(d.f32, probes.length)).$usage('storage');
  const at = input.as('readonly');
  const out = output.as('mutable');
  const kernel = tgpu.computeFn({ workgroupSize: [1], in: { gid: d.builtin.globalInvocationId } })(
    ({ gid }) => {
      'use gpu';
      const sample = at.$[gid.x];
      const point = shading.pointAt(sample.position, d.vec3f(0, -1, 0));
      const toLight = sample.light.xyz - sample.position;
      const distance = std.length(toLight);
      out.$[gid.x] = shading.lampShadowed(
        point,
        toLight / distance,
        distance,
        d.u32(sample.light.w),
      );
    },
  );
  const view = fromAbove(root);
  const probing = root
    .pipe(view.inject())
    .pipe(shadow.inject())
    .createComputePipeline({ compute: kernel });

  dispatchOnce(root, probing, probes.length, (frame) => {
    lamps.flush();
    shadow.record(frame, { drawings: [cast] });
  });

  // The tile's shadow runs from x = 1.2 to 2.8 and z = -1 to 1 on the awning.
  expect([...(await output.read())]).toEqual([1, 0, 0, 0, 0, 1, 1, 1, 0, 1]);
  root.destroy();
});

it('gives the same falloff, cone and beam on the CPU as in a shader', async () => {
  const root = await gpuRoot();
  const Case = d.struct({ toLight: d.vec3f, aim: d.vec3f, angles: d.vec2f, distance: d.f32 });
  const Result = d.struct({ falloff: d.f32, cone: d.vec2f, beam: d.f32 });
  const cases = [
    { toLight: d.vec3f(0, 1, 0), aim: d.vec3f(0, -1, 0), angles: d.vec2f(0.2, 0.4), distance: 0.5 },
    {
      toLight: d.vec3f(0.3, 0.9, 0),
      aim: d.vec3f(0, -2, 0),
      angles: d.vec2f(0.2, 0.4),
      distance: 6,
    },
    {
      toLight: d.vec3f(0, 0.8, 0.6),
      aim: d.vec3f(0.1, -1, 0.4),
      angles: d.vec2f(0, 0.9),
      distance: 9.9,
    },
    { toLight: d.vec3f(1, 0, 0), aim: d.vec3f(0, -1, 0), angles: d.vec2f(0.5, 0.6), distance: 12 },
  ].map(({ toLight, ...rest }) => ({ ...rest, toLight: std.normalize(toLight) }));
  const RANGE = 10;

  const input = root.createBuffer(d.arrayOf(Case, cases.length), cases).$usage('storage');
  const output = root.createBuffer(d.arrayOf(Result, cases.length)).$usage('storage');
  const read = input.as('readonly');
  const written = output.as('mutable');
  const kernel = tgpu.computeFn({ workgroupSize: [4], in: { gid: d.builtin.globalInvocationId } })(
    ({ gid }) => {
      'use gpu';
      if (gid.x >= cases.length) return;
      const each = read.$[gid.x];
      const cone = lighting.cone(each.angles.x, each.angles.y);
      written.$[gid.x] = Result({
        falloff: shading.falloff(each.distance, RANGE),
        cone,
        beam: shading.beam(each.toLight, each.aim, cone),
      });
    },
  );
  dispatchOnce(root, root.createComputePipeline({ compute: kernel }));
  const gpu = await output.read();
  cases.forEach(({ toLight, aim, angles, distance }, i) => {
    const cone = lighting.cone(angles.x, angles.y);
    const cpu = [
      shading.falloff(distance, RANGE),
      cone.x,
      cone.y,
      shading.beam(toLight, aim, cone),
    ];
    const { falloff, cone: shaded, beam } = gpu[i];
    // Within float rounding, relative to the value: a narrow cone's scale is large
    [falloff, shaded.x, shaded.y, beam].forEach((value, k) =>
      expect(Math.abs(value - cpu[k])).toBeLessThanOrEqual(1e-6 * Math.max(1, Math.abs(cpu[k]))),
    );
  });
  // The cases cover full light, an edge, none outside the cone and none past the range
  expect(gpu.map(({ beam }) => beam)).toContain(1);
  expect(gpu.map(({ beam }) => beam > 0 && beam < 1)).toContain(true);
  expect(gpu.map(({ beam }) => beam)).toContain(0);
  expect(gpu.at(-1)!.falloff).toBe(0);
  root.destroy();
});

it('lights and shadows a kernel that has no lighting, from a sun and two tables of lamps', async () => {
  const root = await gpuRoot();
  const lamps = pointsIn(root, 1);
  const lamp = lamps.add({ position: [0, 2, 0], range: 10 });
  const sun = lighting.sunShadow(root, { extent: 8, size: 512, filter: 1 });
  sun.aim([0, 1, 0]);
  const shadows = lighting.pointShadow(root, lamps, { size: 512, filter: 1 });
  shadows.cast([lamp]);
  // A lamp in the same slot of another table, where the first one's shadow must not reach
  const others = pointsIn(root, 1);
  others.add({ position: [0, 2, 0], range: 10 });
  const shadowed = lighting.points(lamps, { shadow: shadows });
  const open = lighting.points(others);
  expect(() => lighting.points(others, { shadow: shadows })).toThrow('another table');

  // A tile from -1 to 1, 1 above the ground, so the lamp 2 above throws it twice as wide
  const tile = passes.drawing({
    Vertex: Corner,
    at: (vertex: number) => {
      'use gpu';
      const corner = corners.$[vertex];
      return Corner({
        position: cameras.current.$.viewProjection * d.vec4f(corner.x, 1, corner.y, 1),
      });
    },
    draw: (pass) => pass.draw(6),
  });
  sun.add(tile);
  shadows.add(tile);

  const probes = [0.5, 1.5, 2.5].map((x) => d.vec3f(x, 0, 0));
  const at = root.createBuffer(d.arrayOf(d.vec3f, 3), probes).$usage('storage').as('readonly');
  const output = root.createBuffer(d.arrayOf(d.vec4f, 3)).$usage('storage');
  const out = output.as('mutable');
  const kernel = tgpu.computeFn({ workgroupSize: [1], in: { gid: d.builtin.globalInvocationId } })(
    ({ gid }) => {
      'use gpu';
      const point = shading.pointAt(at.$[gid.x], d.vec3f(0, 1, 0));
      const toLamp = d.vec3f(0, 2, 0) - point.position;
      const distance = std.length(toLamp);
      const lit = shading.lampShadowed(point, toLamp / distance, distance, 0);
      const full = shading.falloff(distance, 10);
      const shares = d.vec2f(shadowed.arriving(point).x, open.arriving(point).x) / full;
      out.$[gid.x] = d.vec4f(shading.sunShadowed(point), lit, shares);
    },
  );
  const pipeline = root
    .pipe(fromAbove(root).inject())
    .pipe(sun.inject())
    .pipe(shadows.inject())
    .createComputePipeline({ compute: kernel });

  dispatchOnce(root, pipeline, 3, (frame) => {
    lamps.flush();
    others.flush();
    sun.record(frame);
    shadows.record(frame);
  });

  expect((await output.read()).map((each) => [...each])).toEqual([
    [0, 0, 0, 1],
    [1, 0, 0, 1],
    [1, 1, 1, 1],
  ]);
  root.destroy();
});

it('softens the sun shadow by how far off what casts it is, in a map of either kind', async () => {
  const root = await gpuRoot();
  const view = fromAbove(root);
  // Edges at x = 1 of tiles 1 and 3 above the ground, under a sun 0.1 rad wide
  for (const height of [1, 3]) {
    for (const sun of [
      lighting.sunShadow(root, { extent: 8, size: 512 }),
      lighting.sunShadow(root, { size: 1024, eye: view, cascades: 2, far: 30 }),
    ]) {
      sun.aim([0, 1, 0]);
      const tile = passes.drawing({
        Vertex: Corner,
        at: (vertex: number) => {
          'use gpu';
          const corner = corners.$[vertex];
          return Corner({
            position: cameras.current.$.viewProjection * d.vec4f(corner.x, height, corner.y, 1),
          });
        },
        draw: (pass) => pass.draw(6),
      });
      sun.add(tile);

      const half = height * 0.05;
      const places = [0.5, 1 - half * 1.5, 1 - half / 2, 1, 1 + half / 2, 1 + half * 1.5, 1.9];
      const at = root.createReadonly(
        d.arrayOf(d.vec3f, places.length),
        places.map((x) => d.vec3f(x, 0, 0)),
      );
      const out = root.createMutable(d.arrayOf(d.f32, places.length));
      const soft = shading.softSun(0.1);
      const kernel = tgpu.computeFn({
        workgroupSize: [1],
        in: { gid: d.builtin.globalInvocationId },
      })(({ gid }) => {
        'use gpu';
        out.$[gid.x] = soft(shading.pointAt(at.$[gid.x], d.vec3f(0, 1, 0)));
      });
      const pipeline = root
        .pipe(view.inject())
        .pipe(sun.inject())
        .createComputePipeline({ compute: kernel });
      dispatchOnce(root, pipeline, places.length, (frame) => sun.record(frame));

      const [under, inside, darker, middle, lighter, outside, open] = await out.read();
      expect([under, inside, outside, open]).toEqual([0, 0, 1, 1]);
      expect(darker).toBeGreaterThan(0.05);
      expect(darker).toBeLessThan(0.35);
      expect(middle).toBeCloseTo(0.5, 0);
      expect(lighter).toBeGreaterThan(0.65);
      expect(lighter).toBeLessThan(0.95);
    }
  }
  root.destroy();
});
