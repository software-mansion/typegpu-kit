// What keeps one fold of the cloth off another: particles meet in a hashed grid and push apart

import { d, std, tgpu, type TgpuComputePass, type TgpuMutable, type TgpuRoot } from 'typegpu';
import { PARTICLES } from './stage.ts';
import { at, COLUMNS, kernelOf, over, Points, ROWS, SPACING } from './weave.ts';

/** How far apart two folds lie, in metres, and so the side of a cell. */
const APART = SPACING * 0.9;
/** Cells the grid's hash has, a power of two. */
const HASHED = 32768;
/** Particles read from one cell, at most. */
const CROWD = 6;
/** Particles this near along the weave are one fold's own. */
const OWN = 3;

const Links = d.arrayOf(d.u32, PARTICLES);
const cellOf = (p: d.v3f) => {
  'use gpu';
  return d.vec3i(std.floor(p / APART));
};
const slotOf = (cell: d.v3i) => {
  'use gpu';
  const mixed = (cell.x * 73856093) ^ (cell.y * 19349663) ^ (cell.z * 83492791);
  return d.u32(mixed) & (HASHED - 1);
};

export function createLayers(root: TgpuRoot, main: TgpuMutable<typeof Points>) {
  /** The last particle put in each cell, plus 1, and the one put there before each particle. */
  const heads = root.createMutable(d.arrayOf(d.atomic(d.u32), HASHED));
  const links = root.createMutable(Links);
  /** How far each particle is to move this step. */
  const parted = root.createMutable(Points);

  const clearing = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [64],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      std.atomicStore(heads.$[gid.x], 0);
    }),
  });

  const filing = kernelOf(root, ({ gid }) => {
    'use gpu';
    if (gid.x >= COLUMNS || gid.y >= ROWS) return;
    const i = at(gid.x, gid.y);
    links.$[i] = std.atomicExchange(heads.$[slotOf(cellOf(main.$[i].xyz))], i + 1);
  });

  const parting = kernelOf(root, ({ gid }) => {
    'use gpu';
    if (gid.x >= COLUMNS || gid.y >= ROWS) return;
    const i = at(gid.x, gid.y);
    const p = main.$[i].xyz;
    const cell = cellOf(p);
    let push = d.vec3f();
    let count = d.f32(0);
    for (const x of tgpu.unroll([-1, 0, 1])) {
      for (const y of tgpu.unroll([-1, 0, 1])) {
        for (const z of tgpu.unroll([-1, 0, 1])) {
          let link = std.atomicLoad(heads.$[slotOf(cell + d.vec3i(x, y, z))]);
          for (let n = 0; n < CROWD; n++) {
            if (link === 0) break;
            const other = link - 1;
            link = links.$[other];
            const column = std.abs(d.i32(other % COLUMNS) - d.i32(gid.x));
            const row = std.abs(d.i32(std.intdiv(other, COLUMNS)) - d.i32(gid.y));
            if (column <= OWN && row <= OWN) continue;
            const away = p - main.$[other].xyz;
            const far = std.length(away);
            if (far >= APART || far < 1e-6) continue;
            push += (away / far) * (APART - far);
            count += 1;
          }
        }
      }
    }
    parted.$[i] = d.vec4f(push * (0.35 / std.max(count, 1)), 0);
  });

  return {
    parted,
    /** Finds what lies too near, once the step has been predicted. */
    part(pass: TgpuComputePass) {
      pass.setPipeline(clearing);
      pass.dispatchWorkgroups(HASHED / 64);
      over(pass, filing);
      over(pass, parting);
    },
  };
}
