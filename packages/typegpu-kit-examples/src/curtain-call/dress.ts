import { d, std, tgpu, type TgpuMutable, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { COLS, HEM, ROWS } from './layout.ts';
import { kernel, Thread, threadAt, type Rig } from './rig.ts';

/** Threads sampled round one for its occlusion: columns, rows. */
const AROUND = [
  [3, 0],
  [-3, 0],
  [6, 2],
  [-6, -2],
  [10, -3],
  [-10, 3],
  [15, 1],
  [-15, -1],
  [21, 5],
  [-21, -5],
  [28, -4],
  [-28, 4],
  [36, 2],
  [-36, -2],
  [2, 9],
  [-2, -9],
  [8, 14],
  [-8, -14],
  [13, -11],
  [-13, 11],
] as const;
const RINGS = tgpu.const(
  d.arrayOf(d.vec2i, AROUND.length),
  AROUND.map(([c, r]) => d.vec2i(c, r)),
);

/** The kernel that works out what the velvet's shading reads of its `threads`. */
export function createDress(
  root: TgpuRoot,
  now: TgpuMutable<d.WgslArray<d.Vec4f>>,
  threads: TgpuMutable<d.WgslArray<typeof Thread>>,
  rig: TgpuUniform<typeof Rig>,
) {
  /** Thread `c`, `r` of a half, clamped to its edges. */
  const place = tgpu.fn(
    [d.i32, d.i32, d.u32],
    d.vec3f,
  )((c, r, half) => {
    'use gpu';
    const column = d.u32(std.clamp(d.f32(c), 0, COLS - 1));
    const row = d.u32(std.clamp(d.f32(r), 0, ROWS - 1));
    return now.$[threadAt(column, row, half)].xyz;
  });

  /** Finds each thread's normal, how open its fold is, and which way its pile lies. */
  const dress = kernel(({ c, r, half, i }) => {
    'use gpu';
    const x = d.i32(c);
    const y = d.i32(r);
    const side = std.select(d.f32(-1), d.f32(1), half === 0);
    const across = place(x + 1, y, half) - place(x - 1, y, half);
    const down = place(x, y + 1, half) - place(x, y - 1, half);
    const facing = std.cross(down, across) * side;
    // A thread at the turn of a sharp fold faces neither way, and leaves the light to its neighbours
    const area = std.length(facing) / (4 * rig.$.spacing.x * rig.$.spacing.y);
    const normal = facing * (std.smoothstep(0.1, 0.9, area) / std.max(std.length(facing), 1e-7));
    const here = now.$[i].xyz;

    let hidden = d.f32(0);
    for (let k = d.u32(0); k < AROUND.length; k++) {
      const offset = RINGS.$[k];
      const toward = place(x + offset.x, y + offset.y, half) - here;
      const far = std.max(std.length(toward), 1e-5);
      const above = std.saturate(std.dot(normal, toward / far) - 0.12);
      hidden += above * (1 - std.smoothstep(0.06, 0.34, far));
    }
    const open = std.saturate(1 - (hidden / AROUND.length) * 2.6);

    let nap = threads.$[i].nap * std.exp(-0.15 * rig.$.frame);
    const stroke = rig.$.stroke;
    const near = 1 - std.smoothstep(0.02, 0.1, std.distance(here.xy, stroke.xy));
    const touch = near * (1 - std.exp(-90 * rig.$.frame));
    nap += (stroke.zw - nap * std.length(stroke.zw)) * touch * std.saturate(normal.z);
    const pulled = std.max(
      std.select(d.f32(0), std.distance(place(x + 1, y, half), here) / rig.$.spacing.x, r <= HEM),
      std.distance(place(x, y + 1, half), here) / rig.$.spacing.y,
    );
    const strain = std.max(pulled - 1, 0);
    threads.$[i] = Thread({
      normal,
      open: std.mix(threads.$[i].open, open, 1 - std.exp(-55 * rig.$.frame)),
      nap,
      strain: std.mix(threads.$[i].strain, strain, 1 - std.exp(-14 * rig.$.frame)),
    });
  });
  return root.createComputePipeline({ compute: dress });
}
