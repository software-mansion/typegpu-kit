// The cells of the map: where each lies, what time it is there, and the kernels that visit them all

import type { Inject } from '@typegpu/kit/inject';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { SIDES } from './rules.ts';

/** Cells across the largest map. */
export const LARGEST = 256;
export const CELLS = LARGEST * LARGEST;
/** The index of no cell. */
export const NONE = 0xffffffff;
const WORKGROUP = 64;
/** Noise cells the gradients are kept for, along each side, before the noise repeats. */
const GRADIENTS = 64;

/** The way to the cell on each side. */
export const STEPS = tgpu.const(d.arrayOf(d.vec2i, SIDES), [
  d.vec2i(0, -1),
  d.vec2i(1, 0),
  d.vec2i(0, 1),
  d.vec2i(-1, 0),
]);

export const opposite = (side: number) => {
  'use gpu';
  return (side + 2) & 3;
};

/** A side as a bit, for a set of them. */
export const bitOf = (side: number) => {
  'use gpu';
  return d.u32(1) << side;
};

/** Whether a set of sides has this one. */
export const crosses = (sides: number, side: number) => {
  'use gpu';
  return (sides & bitOf(side)) !== 0;
};

const Now = d.struct({
  /** Cells along each side of the map. */
  size: d.u32,
  /** Seconds. */
  time: d.f32,
  dt: d.f32,
});

interface KernelOptions {
  readonly more?: number;
  readonly fine?: number;
  readonly count?: number;
}

/** A kernel that visits every cell. */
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
    /** Fills the gradients that everything with Perlin noise reads. */
    inject,

    inside: (at: d.v2i) => {
      'use gpu';
      const most = d.i32(now.$.size);
      return at.x >= 0 && at.y >= 0 && at.x < most && at.y < most;
    },
    indexOf: (at: d.v2i) => {
      'use gpu';
      return d.u32(at.y) * now.$.size + d.u32(at.x);
    },
    cellAt: (i: number) => {
      'use gpu';
      return d.vec2i(d.i32(i % now.$.size), d.i32(std.intdiv(i, now.$.size)));
    },
    /** A point of the world in cells from the map's corner, and back. */
    cellsAt: (world: d.v2f) => {
      'use gpu';
      return world + d.f32(now.$.size) / 2;
    },
    worldAt: (cells: d.v2f) => {
      'use gpu';
      return cells - d.f32(now.$.size) / 2;
    },

    /**
     * Makes a kernel that visits every cell, or every corner with 1 `more` along each side, `fine`
     * points along each side of every cell, or `count` rows.
     */
    kernel(name: string, visit: (i: number) => void, options: KernelOptions = {}): Kernel {
      const { more = 0, fine = 1, count } = options;
      const rows = count ?? 0;
      const bound =
        count === undefined
          ? () => {
              'use gpu';
              const across = now.$.size * fine + more;
              return across * across;
            }
          : () => {
              'use gpu';
              return d.u32(rows);
            };
      const pipeline = root
        .pipe(inject)
        .createComputePipeline({
          compute: tgpu.computeFn({
            workgroupSize: [WORKGROUP],
            in: { gid: d.builtin.globalInvocationId },
          })(({ gid }) => {
            'use gpu';
            if (gid.x >= bound()) return;
            visit(gid.x);
          }),
        })
        .$name(name);
      return {
        run(pass) {
          pass.setPipeline(pipeline);
          pass.dispatchWorkgroups(Math.ceil((count ?? (size * fine + more) ** 2) / WORKGROUP));
        },
        initAsync: () => pipeline.initAsync(),
      };
    },

    /** Makes two buffers with a value for each cell, which passes read and write in turns. */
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
        /** Binds the pair for a pass that only writes it. */
        start(pass: TgpuComputePass) {
          latest = 0;
          pass.setBindGroup(layout, groups[1]);
        },
        /** Binds what the last pass wrote, to read, and the other, to write. */
        bind(pass: TgpuComputePass) {
          pass.setBindGroup(layout, groups[latest]);
        },
        /** Makes what the pass just recorded wrote the one to read. */
        swap() {
          latest = 1 - latest;
        },
        destroy() {
          for (const buffer of buffers) buffer.destroy();
        },
      };
    },

    /** Starts a frame, on a map `across` cells wide. */
    begin(across: number, time: number, dt: number) {
      size = across;
      now.write({ size, time, dt });
    },

    destroy: () => gradients.destroy(),
  };
}
