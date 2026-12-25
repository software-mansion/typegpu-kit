import * as cameras from '../../src/cameras.ts';
import * as passes from '../../src/passes.ts';
import * as targets from '../../src/targets.ts';
import { recordingRoot } from '@typegpu/kit/testing';
import { d, std, tgpu } from 'typegpu';
import { describe, expect, it } from 'vitest';
import * as environment from '../../src/render/environment.ts';
import * as lighting from '../../src/render/lighting.ts';
import * as materials from '../../src/render/materials.ts';
import * as shading from '../../src/render/shading.ts';
import * as images from '../../src/images.ts';
import { recorded } from '../recorded.ts';

const glow = (direction: d.v3f) => {
  'use gpu';
  return std.abs(direction);
};

// The eye stands 0.1 km above a ground of radius 6360 km
const HORIZON = -Math.sqrt(1 - (6360 / 6360.1) ** 2);
/** The width of `sunDisc`'s bright core. */
const CORE = 2 * Math.acos(0.99999);

describe('environment', () => {
  it('bakes in one compute pass of a dispatch per level of both cubes and one for the harmonics, making nothing again', async () => {
    const recording = recordingRoot();
    const { root } = recording;
    const sky = environment.create(root);
    await sky.initAsync();
    expect(recording.log.pipelines).toBe(3);
    const added = sky.add(glow);
    await sky.initAsync();
    // Three shared kernels and the function's
    expect(recording.log.pipelines).toBe(4);
    // Only the first panorama adds a kernel
    const panorama = { width: 8, height: 4, pixels: new Uint16Array(128) };
    for (let i = 0; i < 2; i++) sky.add(images.create(root, panorama, { mips: false }));
    await sky.initAsync();
    expect(recording.log.pipelines).toBe(5);
    const face = { width: 4, height: 4, pixels: new Uint8Array(64) };
    const cube = images.cube(
      root,
      Array.from({ length: 6 }, () => face),
      { mips: false },
    );
    sky.add(cube);
    sky.add(cube);
    await sky.initAsync();
    expect(recording.log.pipelines).toBe(6);
    const bake = () => {
      const encoder = root.createCommandEncoder();
      sky.bake(encoder, added);
      encoder.submit();
    };
    bake();
    const counts = recording.log.counts();
    // The source, 8 halvings of a 256 cube, 5 rougher reflection levels and the harmonics
    expect(recorded(recording.log, bake)).toEqual([
      'begin-compute',
      ...Array.from({ length: 15 }, () => 'dispatch'),
      'end-compute',
      'submit',
    ]);
    expect(recording.log.counts()).toEqual(counts);
  });

  it('lights shaded surfaces through the ambient hook, adding uniforms, a cube and a sampler', () => {
    const { root, log } = recordingRoot();
    const sky = environment.create(root, { size: 16 });
    const light = lighting.create(root, { shading: { ambient: sky.ambient } });
    const size = { width: 8, height: 8 };
    const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 4 });
    const screen = targets.create(root, size, {
      hdr: { format: 'rgba16float' },
      depth: { format: 'depth24plus' },
    });
    screen.fit();
    const scene = passes
      .create(root, { color: screen.hdr, depth: screen.depth })
      .pipe(view.inject())
      .pipe(light.inject());
    const behind = scene.add(sky.background());
    const encoder = root.createCommandEncoder();
    scene.record(encoder, behind);
    encoder.submit();
    expect(log.shaders.some((wgsl) => wgsl.includes('texture_cube<f32>'))).toBe(true);

    const color = root.createMutable(d.vec3f);
    const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      const point = shading.pointAt(d.vec3f(), d.vec3f(0, 1, 0));
      color.$ = shading.shade(materials.matte(d.vec3f(1)), point);
    });
    root
      .pipe(view.inject())
      .pipe(light.inject())
      .createComputePipeline({ compute: kernel })
      .initSync();
    const shaded = log.shaders.at(-1)!;
    // The camera, the lighting, the environment's settings and harmonics
    expect(shaded.match(/var<uniform>/g)).toHaveLength(4);
    expect(shaded.match(/texture_cube<f32>/g)).toHaveLength(1);
    expect(shaded.match(/var<storage/g)).toHaveLength(1);

    // Instance-bound sky.occluded carries the environment fills without extra pipe(sky.inject())
    const occludedLight = lighting.create(root, {
      shading: {
        ambient: (material, point) => {
          'use gpu';
          return sky.occluded(material, point, 0.5);
        },
      },
    });
    root
      .pipe(view.inject())
      .pipe(occludedLight.inject())
      .createComputePipeline({ compute: kernel })
      .initSync();
    expect(log.shaders.at(-1)!.match(/texture_cube<f32>/g)).toHaveLength(1);
  });

  it('puts the noon sun straight up at the equator on an equinox, and the 6h sun to the east', () => {
    const suns = [12, 6, 18].map((hour) => [...environment.sunAt(hour, 0, 0)]);
    const toward = [
      [0, 1, 0],
      [1, 0, 0],
      [-1, 0, 0],
    ];

    suns.flat().forEach((c, i) => expect(c).toBeCloseTo(toward.flat()[i], 5));
  });

  it('fades the sun out across its bright core, to exactly 0 at the horizon without a jump', () => {
    const [set, middle, up] = [HORIZON, HORIZON + CORE / 2, HORIZON + CORE + 1e-4].map((y) =>
      environment.sunShown(d.vec3f(Math.sqrt(1 - y * y), y, 0)),
    );
    expect(set).toBe(0);
    expect(middle).toBeCloseTo(0.5, 3);
    expect(up).toBe(1);

    const steps = 1000;
    const red = Array.from({ length: steps + 1 }, (_, i) => {
      const y = 0.004 + (HORIZON - 0.004) * (i / steps);
      const sun = d.vec3f(Math.sqrt(1 - y * y), y, 0);
      return environment.sunColor(sun).x * environment.sunShown(sun);
    });
    for (let i = 1; i <= steps; i++) expect(Math.abs(red[i] - red[i - 1])).toBeLessThan(5e-4);
    expect(red[steps]).toBe(0);
  });

  it('clips the strongest source out of a panorama and returns the light it took as a sun', () => {
    const [width, height, ceiling] = [64, 32, 30];
    const texels = Float16Array.from({ length: width * height * 4 }, () => 2);
    const fill = (xs: number[], ys: number[], rgb: number[]) => {
      for (const y of ys) for (const x of xs) texels.set(rgb, (y * width + x) * 4);
    };
    fill([15, 16], [23, 24], [Infinity, 90, 2]); // a lamp below, facing -z
    fill([46, 47, 48, 49], [7, 8], [4000, 2030, 2]); // a sun above, facing +z

    const taken = environment.clip(
      { width, height, pixels: new Uint16Array(texels.buffer) },
      ceiling,
    );
    const left = new Float16Array(taken.image.pixels.buffer);
    expect(Math.max(...left)).toBe(ceiling);
    expect(taken.direction[0]).toBeCloseTo(0);
    expect(taken.direction[1] / taken.direction[2]).toBeCloseTo(1, 0);

    // What a surface facing the sun loses to the clip, it gets back from the sun
    const lost = [0, 0, 0];
    for (let i = 0; i < width * height; i++) {
      const up = (0.5 - (Math.floor(i / width) + 0.5) / height) * Math.PI;
      const around = (((i % width) + 0.5) / width - 0.5) * 2 * Math.PI;
      const from = [Math.cos(up) * Math.cos(around), Math.sin(up), Math.cos(up) * Math.sin(around)];
      const facing = from.reduce((sum, c, axis) => sum + c * taken.direction[axis], 0);
      if (facing <= 0) continue;
      const share = (facing * Math.cos(up) * 2 * Math.PI) / (width * height);
      for (let c = 0; c < 3; c++) lost[c] += (texels[i * 4 + c] - left[i * 4 + c]) * share;
    }
    taken.color.forEach((c, i) => expect(c * taken.intensity).toBeCloseTo(lost[i], 3));
    expect(Math.max(...taken.color)).toBe(1);
  });
});
