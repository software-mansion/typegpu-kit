import {
  d,
  std,
  tgpu,
  type TgpuComputePass,
  type TgpuMutable,
  type TgpuRoot,
  type TgpuUniform,
} from 'typegpu';
import { COLS, HALVES, HEM, ROWS } from './layout.ts';
import { BEND, H, threadAt, type Rig } from './rig.ts';

/**
 * How far each kind of thread gives, as XPBD compliance in metres per newton: along the weave,
 * across its diagonal, and against folding tighter than `BEND` threads.
 */
const COMPLIANCE = { weave: 0, bias: 4e-6, fold: 1.4e-5 };

/**
 * The constraints that make a weave of the threads in `now`, coloured into batches no two
 * constraints of which share a thread.
 */
export function createWeave(
  root: TgpuRoot,
  now: TgpuMutable<d.WgslArray<d.Vec4f>>,
  rig: TgpuUniform<typeof Rig>,
) {
  /**
   * One batch of constraints between threads `across` and `down` apart: those whose first thread
   * falls in blocks of `parity`, counted along the axis they span.
   */
  const batch = (options: {
    across: number;
    down: number;
    parity: 0 | 1;
    compliance: number;
    /** Only keeps threads apart, as a fold does. */
    pushes?: boolean;
  }) => {
    const { across, down, parity, compliance, pushes = false } = options;
    const byColumn = across !== 0;
    const stride = byColumn ? Math.abs(across) : down;
    const give = compliance / (H * H);
    // Strands bend where the velvet they hang from would not
    const limp = pushes && !byColumn ? 12 : 1;
    // Threads of the fringe hang free of their neighbours
    const last = byColumn ? HEM : ROWS - 1;
    const solve = tgpu.computeFn({
      workgroupSize: [16, 8],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      const at = d.vec2i(id.xy);
      let first = d.vec2i(at);
      if (byColumn) {
        first = d.vec2i(
          std.intdiv(at.x, stride) * stride * 2 + (at.x % stride) + stride * parity,
          at.y,
        );
      } else {
        first = d.vec2i(
          at.x,
          std.intdiv(at.y, stride) * stride * 2 + (at.y % stride) + stride * parity,
        );
      }
      const second = first + d.vec2i(across, down);
      if (first.x >= COLS || first.y > last) return;
      if (second.x >= COLS || second.y > last || second.y < 0) return;
      const i = threadAt(d.u32(first.x), d.u32(first.y), id.z);
      const j = threadAt(d.u32(second.x), d.u32(second.y), id.z);
      const a = d.vec4f(now.$[i]);
      const b = d.vec4f(now.$[j]);
      const rest = std.length(d.vec2f(across, down) * rig.$.spacing);
      const between = b.xyz - a.xyz;
      const length = std.max(std.length(between), 1e-6);
      if (pushes && length >= rest) return;
      const weights = a.w + b.w + give * std.select(d.f32(1), d.f32(limp), second.y > HEM);
      if (weights <= 0) return;
      const pull = between * ((length - rest) / (length * weights));
      now.$[i] = d.vec4f(a.xyz + pull * a.w, a.w);
      now.$[j] = d.vec4f(b.xyz - pull * b.w, b.w);
    });
    const pipeline = root.createComputePipeline({ compute: solve });
    const columns = byColumn ? COLS / 2 : COLS;
    const lines = byColumn ? ROWS : ROWS / 2;
    return (pass: TgpuComputePass) => {
      pass.setPipeline(pipeline);
      pass.dispatchWorkgroups(Math.ceil(columns / 16), Math.ceil(lines / 8), HALVES);
    };
  };
  const both = (options: {
    across: number;
    down: number;
    compliance: number;
    pushes?: boolean;
  }) => [batch({ ...options, parity: 0 }), batch({ ...options, parity: 1 })];
  const constraints = [
    ...both({ across: BEND, down: 0, compliance: COMPLIANCE.fold, pushes: true }),
    ...both({ across: 0, down: BEND, compliance: COMPLIANCE.fold, pushes: true }),
    ...both({ across: 0, down: 2, compliance: COMPLIANCE.fold, pushes: true }),
    ...both({ across: 1, down: 1, compliance: COMPLIANCE.bias }),
    ...both({ across: 1, down: -1, compliance: COMPLIANCE.bias }),
    ...both({ across: 1, down: 0, compliance: COMPLIANCE.weave }),
    ...both({ across: 0, down: 1, compliance: COMPLIANCE.weave }),
  ];

  return {
    /** Batches solved in each substep. */
    batches: constraints.length,
    /** Records every batch once, the stiffest last. */
    solve(pass: TgpuComputePass) {
      for (const each of constraints) each(pass);
    },
  };
}
