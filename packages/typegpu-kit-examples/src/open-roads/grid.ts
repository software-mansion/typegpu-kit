// The cells of the map: where each lies, what time it is there, and the kernels that visit them all

import type { Inject } from '@typegpu/kit/inject';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { SIDES } from './rules.ts';

export const LARGEST = 256;
export const CELLS = LARGEST * LARGEST;
export const NONE = 0xffffffff;
const WORKGROUP = 64;
const GRADIENTS = 64;

/** The way to the cell on each side. */
export const STEPS = tgpu.const(
  d.arrayOf(d.vec2i, SIDES),
  [
    [0, -1],
    [1, 0],
    [0, 1],
    [-1, 0],
  ].map(([x, y]) => d.vec2i(x, y)),
);

/** 3x3 integer neighbour offsets for `tgpu.unroll`. */
export const BOX9 = [-1, 0, 1].flatMap((y) => [-1, 0, 1].map((x) => [x, y] as const));

/** Whether a set of sides has this one. */
export const crosses = (sides: number, side: number) => {
  'use gpu';
  return ((sides >>> side) & 1) !== 0;
};

/** Builds a bilinear sampler over any vector-valued corner lookup. */
export const bilerp =
  <T extends d.v2f | d.v3f | d.v4f>(at: (c: d.v2i) => T) =>
  (c: d.v2i, s: d.v2f): T => {
    'use gpu';
    const a = std.mix(at(c) as d.v4f, at(c + d.vec2i(1, 0)) as d.v4f, s.x);
    const b = std.mix(at(c + d.vec2i(0, 1)) as d.v4f, at(c + d.vec2i(1, 1)) as d.v4f, s.x);
    return std.mix(a, b, s.y) as T;
  };

const Now = d.struct({ size: d.u32, time: d.f32, dt: d.f32 });

interface KernelOptions {
  readonly more?: number;
  readonly fine?: number;
  readonly count?: number;
}

export interface Kernel {
  run(pass: TgpuComputePass): void;
  initAsync(): Promise<unknown>;
}

export type Grid = ReturnType<typeof createGrid>;

export function createGrid(root: TgpuRoot) {
  const gradients = perlin2d.staticCache({ root, size: d.vec2u(GRADIENTS, GRADIENTS) });
  const inject: Inject = (cfg) =>
    cfg.with(perlin2d.getJunctionGradientSlot, gradients.getJunctionGradient);
  const now = root.createUniform(Now);
  let size = 0;

  return {
    now,
    inject,

    inside: (at: d.v2i) => {
      'use gpu';
      return d.u32(at.x) < now.$.size && d.u32(at.y) < now.$.size;
    },
    indexOf: (at: d.v2i) => {
      'use gpu';
      return d.u32(at.y) * now.$.size + d.u32(at.x);
    },
    cellAt: (i: number) => {
      'use gpu';
      return d.vec2i(d.i32(i % now.$.size), d.i32(std.intdiv(i, now.$.size)));
    },
    cellsAt: (world: d.v2f) => {
      'use gpu';
      return world + d.f32(now.$.size) * 0.5;
    },
    worldAt: (cells: d.v2f) => {
      'use gpu';
      return cells - d.f32(now.$.size) * 0.5;
    },

    kernel(name: string, visit: (i: number) => void, options: KernelOptions = {}): Kernel {
      const { more = 0, fine = 1, count = 0 } = options;
      const pipeline = root
        .pipe(inject)
        .createComputePipeline({
          compute: tgpu.computeFn({
            workgroupSize: [WORKGROUP],
            in: { gid: d.builtin.globalInvocationId },
          })(({ gid }) => {
            'use gpu';
            const across = now.$.size * fine + more;
            if (gid.x >= std.select(across * across, d.u32(count), count > 0)) return;
            visit(gid.x);
          }),
        })
        .$name(name);
      return {
        run(pass) {
          pass.setPipeline(pipeline);
          pass.dispatchWorkgroups(Math.ceil((count || (size * fine + more) ** 2) / WORKGROUP));
        },
        initAsync: () => pipeline.initAsync(),
      };
    },

    pair<S extends d.AnyWgslData>(name: string, schema: S) {
      const room = d.arrayOf(d.u32, d.sizeOf(d.arrayOf(schema, CELLS)) / 4);
      const buffers = [0, 1].map((n) =>
        root.createBuffer(room).$usage('storage').$name(`${name} ${n}`),
      );
      const layout = tgpu.bindGroupLayout({
        before: { storage: d.arrayOf(schema) },
        after: { storage: d.arrayOf(schema), access: 'mutable' },
      });
      const groups = [0, 1].map((n) =>
        root.createBindGroup(layout, {
          before: root.unwrap(buffers[n]),
          after: root.unwrap(buffers[1 - n]),
        }),
      );
      let latest = 0;
      return {
        layout,
        start(pass: TgpuComputePass) {
          latest = 0;
          pass.setBindGroup(layout, groups[1]);
        },
        bind(pass: TgpuComputePass) {
          pass.setBindGroup(layout, groups[latest]);
        },
        swap() {
          latest = 1 - latest;
        },
        destroy() {
          for (const buffer of buffers) buffer.destroy();
        },
      };
    },

    begin(across: number, time: number, dt: number) {
      size = across;
      now.write({ size, time, dt });
    },

    destroy: () => gradients.destroy(),
  };
}
