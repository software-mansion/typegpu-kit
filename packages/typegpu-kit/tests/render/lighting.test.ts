import * as bindings from '../../src/bindings.ts';
import { Camera } from '../../src/cameras.ts';
import * as cameras from '../../src/cameras.ts';
import * as frames from '../../src/frames.ts';
import { drawing } from '../../src/passes.ts';
import * as table from '../../src/table.ts';
import * as grid from '@typegpu/kit/grid';
import { recordingRoot } from '@typegpu/kit/testing';
import { d, tgpu, type Configurable, type TgpuRoot } from 'typegpu';
import { describe, expect, it } from 'vitest';
import * as lighting from '../../src/render/lighting.ts';
import * as materials from '../../src/render/materials.ts';
import * as shading from '../../src/render/shading.ts';
import { recorded } from '../recorded.ts';

const floatsOf = (bytes: Uint8Array) =>
  new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);

/** A kernel that shades one point, so its pipeline holds the whole light loop. */
function shadeOnce(
  root: TgpuRoot,
  light: lighting.Lighting,
  around: {
    before?: (cfg: Configurable) => Configurable;
    after?: (cfg: Configurable) => Configurable;
  } = {},
) {
  const out = root.createBuffer(d.vec3f).$usage('storage').as('mutable');
  const eye = root.createUniform(Camera);
  const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const surface = shading.pointAt(d.vec3f(), d.vec3f(0, 1, 0));
    out.$ = shading.shade(materials.matte(d.vec3f(1)), surface);
  });
  const pipeline = root
    .with(cameras.current, eye)
    .pipe(around.before ?? ((cfg) => cfg))
    .pipe(light.inject())
    .pipe(around.after ?? ((cfg) => cfg))
    .createComputePipeline({ compute: kernel });
  pipeline.initSync();
  return pipeline;
}

const Lamp = table.define('Lamp', { host: lighting.Light.propTypes });

/** Point lights from a table of lamps, and the neighbour grid that holds them, cells of `sight`. */
function lampsInCells(root: TgpuRoot, sight: number) {
  const lamps = table.create(root, Lamp, { capacity: 32 });
  const rows = lamps.inject();
  const cells = grid.create(root, lamps.live(), {
    low: d.vec3f(-8, 0, -8),
    size: d.vec3f(16, 4, 16),
    sight,
    position: lamps.gpu.position,
  });
  const lampAt = (slot: number) => {
    'use gpu';
    return lighting.Light({
      position: Lamp.position(slot),
      range: Lamp.range(slot),
      color: Lamp.color(slot),
      intensity: Lamp.intensity(slot),
    });
  };
  return { lamps, cells, light: tgpu.fn(lampAt).pipe(rows), candidates: cells.candidates };
}

/** Malformed candidates' parts: a range that is a vector, and a slot that is a boolean. */
const vector = (_position: d.v3f, _r: number) => {
  'use gpu';
  return d.vec3f();
};
const yes = (_index: number) => {
  'use gpu';
  return true;
};

/** A table of white point lights, or spot lights aimed down. */
const pointsIn = (root: TgpuRoot, capacity = 16) =>
  table.create(root, lighting.PointLight, { capacity });
const spotsIn = (root: TgpuRoot, capacity = 16) =>
  table.create(root, lighting.SpotLight, { capacity });

const SUN = 64 + 4 * 32;
const fitted = (root: TgpuRoot, shadow: Partial<lighting.FittedShadowOptions> = {}) => {
  const eye = cameras.orbit(root, {
    size: { width: 16, height: 9 },
    target: [0, 1, 0],
    distance: 12,
    pitch: 0.3,
    far: 400,
  });
  eye.jump();
  const light = lighting.create(root, {
    settings: { sunDirection: [0.6, 0.35, 0.3] },
    shadow: { eye, cascades: 3, far: 120, size: 512, ...shadow },
  });
  return { eye, light };
};
const drawnIn = (events: readonly string[]) =>
  events.filter((event) => event === 'begin-render').length;

const cascadesOf = (floats: Float32Array) =>
  [0, 1, 2, 3].map((k) => {
    const at = 16 + k * 8;
    return { scale: floats[at], texel: floats[at + 3], x: floats[at + 4] };
  });

const lightOf = (_slot: number) => ({}) as lighting.Light;
const spotOf = (_slot: number) => ({}) as lighting.Spot;

const Corner = d.struct({ position: d.vec4f });
/** A caster of one triangle at the origin. */
const caster = drawing({
  Vertex: Corner,
  at: (_vertex: number, _instance: number) => {
    'use gpu';
    return Corner({ position: cameras.current.$.viewProjection * d.vec4f(0, 0, 0, 1) });
  },
  draw: (pass) => pass.draw(3),
});

const halved: shading.AttenuationHook = () => {
  'use gpu';
  return 0.5;
};

/** The storage and uniform buffers a shader binds beside the kernel's output and camera. */
const boundBy = (wgsl: string) => [
  wgsl.match(/var<storage/g)!.length - 1,
  wgsl.match(/var<uniform/g)!.length - 1,
];

const market = (root: TgpuRoot, count = 2, enabled?: () => boolean) => {
  const lamps = spotsIn(root, 8);
  const shadow = lighting.pointShadow(root, lamps, {
    resizable: true,
    count,
    size: 256,
    enabled: enabled ?? (() => true),
  });
  const light = lighting.create(root, {
    lights: [lighting.points(lamps, { shadow })],
  });
  const fire = lamps.add({ position: [0, 1, 0], range: 10, cone: [0, 1] });
  const sign = lamps.add({
    position: [3, 3, 0],
    range: 8,
    aim: [0, -1, 0],
    cone: [...lighting.cone(0.3, 0.6)] as [number, number],
  });
  const wide = lamps.add({
    position: [-3, 3, 0],
    range: 8,
    cone: [...lighting.cone(0.9, 1.2)] as [number, number],
  });
  shadow.add(caster);
  let options: lighting.PointShadowRecordOptions | undefined;
  const loop = frames.create(root, (frame) => {
    lamps.flush();
    shadow.record(frame, options);
  });
  const drawn = (log: { events: string[] }, t: number) =>
    drawnIn(recorded(log as never, () => loop.run(t)));
  const recordWith = (next: typeof options) => (options = next);
  return { light, shadow, lamps, fire, sign, wide, loop, drawn, recordWith };
};

describe('lighting', () => {
  it('holds the sun, sky and fog as given over finite defaults, in its one buffer', () => {
    const { root, log, bytes } = recordingRoot();
    const light = lighting.create(root, {
      settings: {
        sunDirection: [0, 2, 0],
        sunColor: [1, 0.5, 0],
        sunIntensity: 2,
        skyTop: [0.1, 0.2, 0.3],
        skyIntensity: 0.5,
        fogDensity: 0.05,
        fogFalloff: 0.25,
        skyReflection: 3,
      },
    });
    const values = [...floatsOf(bytes(root.unwrap(light.settings.buffer)))];
    expect(values.slice(0, 20)).toEqual([
      0,
      2,
      0,
      2,
      ...Float32Array.of(1, 0.5, 0, 0.5),
      ...Float32Array.of(0.1, 0.2, 0.3, 0.05),
      ...Float32Array.of(0.06, 0.05, 0.045, 0.25),
      ...Float32Array.of(0.55, 0.62, 0.7, 3),
    ]);
    const plain = floatsOf(bytes(root.unwrap(lighting.create(root).settings.buffer)));
    expect([plain[11], plain[15], plain[19]]).toEqual([0, 0, 1]);
    expect(plain.every(Number.isFinite)).toBe(true);

    // Shading hooks or a function giving the point lights allocate nothing more
    const before = log.counts();
    const shaded = lighting.create(root, { shading: { sunShadow: () => 1 } });
    const counted = lighting.create(root, {
      lights: [lighting.points({ count: 64, light: lightOf })],
    });
    root.unwrap(shaded.settings.buffer);
    root.unwrap(counted.settings.buffer);
    expect(log.counts().buffers - before.buffers).toBe(2);
    expect([log.textures, log.samplers]).toEqual([0, 0]);
  });

  it('binds and loops over point lights only where it has them, reading a light only once it reaches', () => {
    const { root, log } = recordingRoot();
    const moving = table.create(root, lighting.MovingPointLight, { capacity: 16 });
    const { candidates, light: lampAt } = lampsInCells(root, 3);
    for (const options of [
      {},
      { lights: [lighting.points(pointsIn(root))] },
      { lights: [lighting.points(moving)] },
      { shadow: { filter: 9 as const } },
      { lights: [lighting.points(spotsIn(root))] },
      { lights: [lighting.points(pointsIn(root), { candidates })] },
      { lights: [lighting.points({ light: lampAt }, { candidates })] },
    ]) {
      shadeOnce(root, lighting.create(root, options as lighting.Options));
    }
    const [plain, lit, , shadowed, coned, fromTable, fromFunction] = log.shaders as string[];
    // A uniform for the sun, sky and fog; two storage buffers and a uniform for point lights, a
    // third for their positions on the device, a uniform for a shadow, and a grid's two.
    expect(log.shaders.map(boundBy).map(([storage]) => storage)).toEqual([0, 2, 3, 0, 2, 4, 3]);
    expect(log.shaders.slice(0, 4).map(boundBy)).toEqual([
      [0, 1],
      [2, 2],
      [3, 2],
      [0, 2],
    ]);
    expect(plain).not.toContain('for (');
    expect(plain).not.toContain('textureSampleCompareLevel');
    expect(shadowed!.split('textureSampleCompareLevel')).toHaveLength(10);

    expect(lit).toMatch(/fn lightReach\(.*\n.*PointLight_position\(\w+\), PointLight_range/);
    expect(lit).toMatch(/position: vec3f,\s*range: f32,\s*color: vec3f,\s*intensity: f32/);
    const loop = lit!.slice(lit!.indexOf('for (var r'));
    const test = loop.indexOf('if (');
    expect(loop.indexOf('lightReach(')).toBeLessThan(test);
    expect(loop.indexOf('PointLight_alive(')).toBeGreaterThan(test);
    expect(loop.indexOf('lightGlow(')).toBeGreaterThan(loop.indexOf('PointLight_alive('));
    expect(lit).toContain('fn allSlots(');
    expect(lit).not.toContain('fn beam(');

    // Cones come from the table's definition, in 64-byte records read once a light is in range
    expect(d.sizeOf(lighting.Spot)).toBe(64);
    const coneLoop = coned!.slice(coned!.indexOf('for (var r'));
    expect(coneLoop.indexOf('reaching(')).toBeGreaterThan(coneLoop.indexOf('if ('));
    expect(coned).toMatch(/fn \w+\([^)]*\) -> f32 \{[^}]*SpotLight_aim\(/);

    for (const wgsl of [fromTable!, fromFunction!]) {
      expect(wgsl).not.toContain('fn allSlots(');
      expect(wgsl).toContain(`r < ${candidates.ranges}`);
      expect(wgsl).toContain('fn slotAt(');
    }
  });

  it('takes point lights from a table or a function that says how many, and candidates that name slots', () => {
    const { root, log } = recordingRoot();
    const lamps = pointsIn(root, 4);
    const { candidates } = lampsInCells(root, 3);
    const counts = log.counts();
    expect(() => lighting.points({ light: lightOf })).toThrow(/`count` or `candidates`/);
    lighting.points(lamps, { candidates });
    expect(log.counts()).toEqual(counts);
    expect(() => lighting.create(root, { shadow: { filter: 2 as 4 } })).toThrow(RangeError);

    void (() => {
      lighting.points({ light: lightOf, count: 4 });
      lighting.points({ spot: spotOf }, { candidates });
      // @ts-expect-error a spot function returns a spot, with an aim and a cone
      lighting.points({ spot: lightOf, count: 4 });
      const dots = table.create(root, table.define('Dot', { host: { position: d.vec3f } }), {
        capacity: 4,
      });
      // @ts-expect-error a light has a range, a colour and an intensity
      lighting.points(dots);
      lighting.points(lampsInCells(root, 3).lamps);
      const ranged = { ...candidates, range: vector };
      // @ts-expect-error a range is a first index and a count
      lighting.points(lamps, { candidates: ranged });
      // @ts-expect-error a candidate names a slot
      lighting.points(lamps, { candidates: { ...candidates, slot: yes } });
      const { ranges: _, ...uncounted } = candidates;
      // @ts-expect-error the count of ranges is known when shaders compile
      lighting.points(lamps, { candidates: uncounted });
    });
  });

  it('reads several tables in one shader, each with cones, slots and shadows of its own', () => {
    const { root, log } = recordingRoot();
    const [bulbs, signs] = [pointsIn(root), spotsIn(root)];
    const shadow = lighting.pointShadow(root, signs, { size: 64, count: 2 });
    const lights = [
      lighting.points(bulbs),
      lighting.points(signs, { shadow }),
      lighting.points(pointsIn(root)),
    ];
    shadeOnce(root, lighting.create(root, { lights }));
    const wgsl = log.shaders.at(-1)!;
    expect(boundBy(wgsl)).toEqual([6, 5]);
    const loops = wgsl.split(/(?=\nfn pointLightSum)/).slice(1);
    expect(loops).toHaveLength(3);
    // Only the loop over the shadowed table compares depth, and only a table's own hook changes it
    expect(wgsl.match(/fn pointShadowed/g)).toHaveLength(1);
    expect(wgsl.match(/fn beam\(/g)).toHaveLength(1);

    const reflected = lights[0]!.reflected.with(shading.attenuation, halved);
    shadeOnce(root, lighting.create(root, { lights: [{ reflected }, lights[2]!] }));
    const own = log.shaders.at(-1)!;
    expect(
      [own.match(/ halved\(/g), own.match(/ = reaching\(/g)].map((each) => each?.length),
    ).toEqual([2, 1]);
  });

  it('resizes its map in place once an app owns it, making views only then and no pipelines', () => {
    const { root, log, bytes } = recordingRoot();
    let views = 0;
    const createTexture = root.device.createTexture.bind(root.device);
    root.device.createTexture = (descriptor) => {
      const texture = createTexture(descriptor);
      const createView = texture.createView.bind(texture);
      texture.createView = (view) => {
        views += 1;
        return createView(view);
      };
      return texture;
    };
    const light = lighting.create(root, {
      shadow: { resizable: true, size: 256, extent: 10 },
    });
    const shared = bindings.share(root, [light.shadow]);
    shadeOnce(root, light, { before: shared.inject() });
    const loop = frames.create(root, (frame) => light.shadow.record(frame.encoder));
    const compiled = log.pipelines;
    const group = shared.group();
    loop.run(0);
    const made = views;
    loop.run(1);
    expect(views).toBe(made);

    light.shadow.setSize(1024);
    expect(light.shadow.size).toBe(1024);
    expect(shared.group()).not.toBe(group);
    // The shading's cascade holds the new texel width, 10 world units over 1024 texels.
    expect(floatsOf(bytes(log.writes.at(-1)!.buffer))[19]).toBeCloseTo(10 / 1024, 7);
    loop.run(2);
    const resized = views;
    loop.run(3);
    expect(views).toBe(resized);
    expect(log.pipelines).toBe(compiled);
    expect(() => light.shadow.setSize(0.5)).toThrow(RangeError);

    // Set once the frame has read the map, the size waits for the next frame, and so does the group
    const late = frames.create(root, (frame) => {
      light.shadow.record(frame);
      if (light.shadow.size !== 512) light.shadow.setSize(512);
    });
    late.run(4);
    late.run(5);
    expect(() => root.unwrap(shared.group())).not.toThrow();

    // A map that pipelines hold as a fixed binding has no size to set
    const fixed = lighting.create(root, { shadow: { size: 256 } });
    expect(fixed.shadow).not.toHaveProperty('setSize');
    expect(fixed.shadow).not.toHaveProperty('part');
  });

  it('turns the shadow off and on with no new textures or pipelines, and no depth pass while off', () => {
    const { root, log } = recordingRoot();
    let on = true;
    const light = lighting.create(root, { shadow: { size: 256, enabled: () => on } });
    shadeOnce(root, light);
    const compiled = log.pipelines;
    const { textures } = log;
    const loop = frames.create(root, (frame) => light.shadow.record(frame.encoder));
    const writes = log.writes.length;
    on = false;
    loop.run(0);
    loop.run(1);
    expect(light.shadow.enabled).toBe(false);
    expect(log.events).not.toContain('begin-render');
    on = true;
    loop.run(2);
    expect(light.shadow.enabled).toBe(true);
    expect(drawnIn(log.events)).toBe(1);
    expect([log.pipelines, log.textures]).toEqual([compiled, textures]);
    // Each change writes the shading's light space once
    expect(log.writes.slice(writes).filter(({ size }) => size === SUN)).toHaveLength(2);
  });

  describe('cascades', () => {
    it('draws a pass into each cascade through the pipelines a single map builds', () => {
      const { root, log } = recordingRoot();
      const built = (light: lighting.Shadowed) => {
        const from = log.pipelines;
        light.shadow.add(caster);
        const loop = frames.create(root, (frame) => light.shadow.record(frame));
        loop.run(0);
        const drawn = drawnIn(recorded(log, () => loop.run(1)));
        return { pipelines: log.pipelines - from, drawn };
      };
      const single = built(lighting.create(root, { shadow: {} }));
      expect(single.drawn).toBe(1);
      const { light } = fitted(root);
      const cascaded = built(light);
      expect(cascaded.pipelines).toBe(single.pipelines);
      expect([light.shadow.cascades, light.shadow.layers, cascaded.drawn]).toEqual([3, 3, 3]);
      shadeOnce(root, light);
      const wgsl = log.shaders.at(-1)!;
      expect(wgsl).toContain('texture_depth_2d_array');
      expect(wgsl.split('textureSampleCompareLevel')).toHaveLength(5);
    });

    it('writes nothing for a still eye, fits again as it turns or reaches further, creating nothing', () => {
      const { root, log, bytes } = recordingRoot();
      const { eye, light } = fitted(root);
      const loop = frames.create(root, (frame) => light.shadow.record(frame));
      const sun = () => floatsOf(bytes(log.writes.findLast(({ size }) => size === SUN)!.buffer));
      loop.run(0);
      const counts = log.counts();
      const first = cascadesOf(sun());
      let from = log.writes.length;
      loop.run(1);
      loop.run(2);
      expect(log.writes.length).toBe(from);

      eye.goal.yaw += 0.7;
      eye.jump();
      from = log.writes.length;
      loop.run(3);
      const sizes = log.writes.slice(from).map(({ size }) => size);
      expect(sizes.filter((size) => size === SUN)).toHaveLength(1);
      expect(sizes.filter((size) => size === d.sizeOf(Camera))).toHaveLength(3);
      // Each cascade keeps its size as it turns, and is wider than the one before it
      const turned = cascadesOf(sun());
      for (let k = 0; k < 3; k++) {
        expect(turned[k].texel).toBe(first[k].texel);
        expect(turned[k].x).not.toBe(first[k].x);
      }
      expect(first[0].texel).toBeLessThan(first[1].texel);
      expect(first[1].texel).toBeLessThan(first[2].texel);

      light.shadow.setFar(240);
      loop.run(4);
      expect([light.shadow.far, light.shadow.reach]).toEqual([240, 240]);
      expect(cascadesOf(sun())[2].texel).toBeGreaterThan(first[2].texel * 1.5);
      expect(log.counts()).toEqual(counts);
    });

    it('redraws only the cascades `redraw` picks, and any whose place moved or that come back from a frame without the shadow', () => {
      const { root, log } = recordingRoot();
      let on = true;
      const { eye, light } = fitted(root, { enabled: () => on });
      let picked = -1;
      const loop = frames.create(root, (frame) =>
        light.shadow.record(frame, { redraw: (cascade) => cascade === picked }),
      );
      const drawn = (t: number) => drawnIn(recorded(log, () => loop.run(t)));
      expect(drawn(0)).toBe(3); // nothing drawn yet
      expect(drawn(1)).toBe(0);
      picked = 2;
      expect(drawn(2)).toBe(1);
      picked = -1;
      eye.goal.yaw += 0.7;
      eye.jump();
      expect(drawn(3)).toBe(3); // the fit moved every cascade
      light.shadow.aim([0, 1, 0]);
      expect(drawn(4)).toBe(3);
      on = false;
      expect(drawn(5)).toBe(0);
      on = true;
      expect(drawn(6)).toBe(3); // casters may have moved while it was off
    });
  });

  it('keeps a layer as drawn only once its frame submits, where an encoder alone counts at once', () => {
    const { root, log } = recordingRoot();
    const light = lighting.create(root, { shadow: { size: 256 } });
    const still = { redraw: () => false };
    let dropped = false;
    const loop = frames.create(root, (frame) => {
      light.shadow.record(frame, still);
      if (dropped) throw new Error('dropped');
    });
    const drawn = (record: () => void) => drawnIn(recorded(log, record));
    dropped = true;
    expect(drawn(() => expect(() => loop.run(0)).toThrow('dropped'))).toBe(1);
    dropped = false;
    expect(drawn(() => loop.run(1))).toBe(1);
    expect(drawn(() => loop.run(2))).toBe(0);
    const encoder = root.createCommandEncoder();
    light.shadow.aim([1, 1, 0]);
    expect(drawn(() => light.shadow.record(encoder, still))).toBe(1);
    expect(drawn(() => light.shadow.record(encoder, still))).toBe(0);
    light.shadow.aim([0.4, 1, 0.3]);
    expect(drawn(() => loop.run(3))).toBe(1);
    expect(drawn(() => loop.run(4))).toBe(0);
  });

  describe('point shadows', () => {
    /** Bytes per shadow in the uniform: six view-projections, then slot, first layer, faces, texel and spread. */
    const SHADOW = 400;
    it('draws six faces for a point light or a wide spot and one layer for a narrow spot, through pipelines that do not grow with count', () => {
      const { root, log } = recordingRoot();
      const built = (count: number) => {
        const from = log.pipelines;
        const scene = market(root, count);
        scene.shadow.cast([scene.fire, scene.sign]);
        scene.loop.run(0);
        return { scene, pipelines: log.pipelines - from, drawn: scene.drawn(log, 1) };
      };
      const two = built(2);
      expect([two.drawn, two.scene.shadow.layers]).toEqual([7, 12]);
      expect(built(4).pipelines).toBe(two.pipelines);
      two.scene.shadow.cast([two.scene.fire, two.scene.wide]);
      expect(two.scene.drawn(log, 2)).toBe(12);

      shadeOnce(root, two.scene.light, {
        before: bindings.share(root, [two.scene.shadow]).inject(),
      });
      const wgsl = log.shaders.at(-1)!;
      for (const word of [
        'texture_depth_2d_array',
        'textureSampleCompareLevel',
        'sampler_comparison',
      ])
        expect(wgsl).toContain(word);
    });

    it('redraws only the lights `redraw` picks, and any light given a shadow, moved or back from a frame without shadows', () => {
      const { root, log } = recordingRoot();
      let on = true;
      const { shadow, lamps, fire, sign, wide, drawn, recordWith } = market(root, 2, () => on);
      let picked: typeof fire | undefined;
      recordWith({ redraw: (id) => id === picked });
      shadow.cast([fire, sign]);
      expect(drawn(log, 0)).toBe(7); // both are new
      expect(drawn(log, 1)).toBe(0);
      picked = sign;
      expect(drawn(log, 2)).toBe(1);
      picked = undefined;
      lamps.fields.position.set(fire, 1, 1, 0);
      expect(drawn(log, 3)).toBe(6); // the fire moved
      shadow.cast([fire, wide]);
      expect(drawn(log, 4)).toBe(6); // the wide spot takes the sign's shadow
      on = false;
      expect(drawn(log, 5)).toBe(0);
      on = true;
      expect(drawn(log, 6)).toBe(12); // casters may have moved while it was off
    });

    it('draws again into a replaced map, even one the size the light last drew', () => {
      const { root, log } = recordingRoot();
      const { shadow, fire, drawn, recordWith } = market(root);
      bindings.share(root, [shadow]);
      recordWith({ redraw: () => false });
      shadow.cast([fire]);
      drawn(log, 0);
      shadow.setSize(64);
      shadow.setSize(256);
      expect(drawn(log, 1)).toBe(6);
    });

    it("places each shadow at its light's row, keeps it while the light casts, and frees a removed light's", () => {
      const { root, log, bytes } = recordingRoot();
      const { light, shadow, lamps, fire, sign, wide, loop, drawn } = market(root);
      const size = 2 * SHADOW;
      const last = () => bytes(log.writes.findLast((write) => write.size === size)!.buffer);
      const words = () => new Uint32Array(last().slice().buffer);
      const slots = () => [words()[96], words()[SHADOW / 4 + 96]];
      loop.run(0);
      expect(slots()).toEqual([0xffffffff, 0xffffffff]);

      shadow.cast([fire]);
      loop.run(1);
      expect(Array.from(words().subarray(96, 98))).toEqual([0, 6]);
      // The +x face sees a point 2 m along x from the fire in the middle of its view
      const face = new Float32Array(last().slice().buffer, 0, 16);
      const clip = [0, 1, 2, 3].map((row) => face[row] * 2 + face[4 + row] + face[12 + row]);
      expect(clip[0] / clip[3]).toBeCloseTo(0);
      expect(clip[1] / clip[3]).toBeCloseTo(0);

      // Casting the same lights each frame writes and creates nothing
      shadow.cast([fire, sign]);
      loop.run(2);
      expect(slots()).toEqual([lamps.slotOf(fire), lamps.slotOf(sign)]);
      const counts = log.counts();
      const from = log.writes.length;
      for (let i = 3; i < 6; i++) {
        shadow.cast([fire, sign]);
        loop.run(i);
      }
      expect([log.writes.length, log.counts()]).toEqual([from, counts]);
      // The sign gives way to the wide spot, and the fire keeps shadow 0
      shadow.cast([wide, fire]);
      loop.run(6);
      expect(slots()).toEqual([lamps.slotOf(fire), lamps.slotOf(wide)]);

      // A moved light writes once
      lamps.fields.position.set(fire, 1, 1, 0);
      const moved = log.writes.length;
      loop.run(7);
      expect(log.writes.slice(moved).filter((write) => write.size === size)).toHaveLength(1);
      lamps.remove(fire);
      lamps.remove(wide);
      expect(drawn(log, 8)).toBe(0);
      expect(words()[96]).toBe(0xffffffff);
      light.destroy();
      shadow.destroy();
      lamps.destroy();
      expect(log.alive({ uniforms: false })).toEqual([]);
    });

    it("places shadows at a program's own lights as it does at a table's, and frees one that goes", () => {
      const { root, log, bytes } = recordingRoot();
      const { shadow, lamps, fire, sign, loop } = market(root);
      shadow.cast([fire, sign]);
      loop.run(0);
      const size = 2 * SHADOW;
      const last = () => bytes(log.writes.findLast((write) => write.size === size)!.buffer);
      const fromTable = last().slice();
      expect([lamps.slotOf(fire), lamps.slotOf(sign)]).toEqual([0, 1]);

      const held: lighting.Lamp[] = [
        { position: [0, 1, 0], range: 10 },
        { position: [3, 3, 0], range: 8, aim: [0, -1, 0], cone: lighting.cone(0.3, 0.6) },
      ];
      const own = lighting.pointShadow(root, (slot) => held[slot], { count: 2, size: 256 });
      own.cast([0, 1]);
      const manual = frames.create(root, (frame) => own.record(frame));
      manual.run(0);
      expect(last()).toEqual(fromTable);
      held.length = 1;
      manual.run(1);
      expect(new Uint32Array(last().slice().buffer)[SHADOW / 4 + 96]).toBe(0xffffffff);
      // A shadow of slots can join any lights that count the same slots
      lighting.points(lamps, { shadow: own });
    });

    it('casts only from lights the CPU places, as many as it has shadows for', () => {
      const { root } = recordingRoot();
      const movers = table.create(root, lighting.MovingPointLight, { capacity: 4 });
      // @ts-expect-error kernels move these lights, so the CPU can't aim a shadow from them
      void (() => lighting.pointShadow(root, movers));
      const { shadow, lamps, fire, sign, wide } = market(root);
      expect(() => shadow.cast([fire, sign, wide])).toThrow(
        "There are 2 point shadows, so 3 lights can't cast at once.",
      );
      lamps.remove(fire);
      expect(() => shadow.cast([sign, fire])).toThrow();
      shadow.cast([sign]);
      expect(() => lighting.pointShadow(root, lamps, { count: 0 })).toThrow(RangeError);
      expect(() => lighting.pointShadow(root, lamps, { size: 3 })).toThrow(
        "A point shadow's size is above 3 texels with filter 4, got 3.",
      );
      expect(() => shadow.setSize(2)).toThrow(/above 3 texels with filter 4, got 2/);
    });
  });
});

describe('shading on the CPU', () => {
  const up = d.vec3f(0, 1, 0);
  const zero = d.vec2f();
  const facing = shading.Point({ position: d.vec3f(), normal: up, view: up, uv: zero, uv1: zero });

  it('lights a white matte surface facing a light of radiance 1 to about 1, a metal in its colour, and nothing from behind', () => {
    const white = materials.matte(d.vec3f(1));
    const gold = materials.metal(d.vec3f(1, 0.8, 0.3), 0.2);
    const below = d.vec3f(0, -1, 0);
    expect(shading.lambert(white, facing, up, d.vec3f(1)).x).toBe(1);
    expect(shading.pbr(white, facing, up, d.vec3f(1)).x).toBeCloseTo(1, 1);
    expect(shading.pbr(white, facing, below, d.vec3f(1)).x).toBe(0);
    expect(shading.lambert(white, facing, below, d.vec3f(1)).x).toBe(0);
    expect([...shading.lambert(gold, facing, up, d.vec3f(1))]).toEqual([...gold.color]);

    // A smooth metal has a highlight and no diffuse light
    const aside = d.vec3f(0.6, 0.8, 0);
    const mirror = shading.Point({
      position: d.vec3f(),
      normal: up,
      view: d.vec3f(-0.6, 0.8, 0),
      uv: zero,
      uv1: zero,
    });
    expect(shading.pbr(gold, mirror, aside, d.vec3f(1)).x).toBeGreaterThan(1);
    expect(shading.pbr(gold, facing, aside, d.vec3f(1)).x).toBeLessThan(0.1);
  });

  it('eases point lights to zero at their range, and makes materials as plain values', () => {
    expect(shading.falloff(1, 10)).toBeCloseTo(1, 3);
    expect(shading.falloff(2, 10)).toBeCloseTo(0.25, 2);
    expect([shading.falloff(10, 10), shading.falloff(12, 10)]).toEqual([0, 0]);
    const lamp = materials.glow(d.vec3f(1, 0.5, 0), 4);
    expect([...lamp.emission, ...lamp.color]).toEqual([4, 2, 0, 0, 0, 0]);
    expect(materials.glossy(d.vec3f(1), 0.3).roughness).toBeCloseTo(0.3);
    expect(materials.metal(d.vec3f(1), 0.3).metallic).toBe(1);
  });
});
