import { d, std, tgpu, type TgpuComputePass, type TgpuMutable, type TgpuRoot } from 'typegpu';
import { HALF } from './relief.ts';

/** Seconds a step takes, and how often the water moves within it. */
export const STEP = 1 / 60;
const SUBSTEPS = 7;
const TICK = STEP / SUBSTEPS;
const WORKGROUP = 8;

const GRAVITY = 9;
/** Depth past which waves run no faster, which keeps deep water stable. */
const WAVE_DEPTH = 0.26;
/** Drag of the ground on a thin film, and of the air on any water. */
const FILM_DRAG = 0.00016;
const DRAG = 0.9;
/** World units a second. */
const FASTEST = 0.95;

/** The square of cells over the filter, `size` to a side, and the kernels that run on it. */
export function createCells(root: TgpuRoot, size: number) {
  const cell = (2 * HALF) / size;
  const groups = Math.ceil(size / WORKGROUP);

  const indexOf = (x: number, y: number) => {
    'use gpu';
    const last = d.i32(size - 1);
    return std.clamp(d.i32(y), 0, last) * d.i32(size) + std.clamp(d.i32(x), 0, last);
  };
  const placeOf = (gid: d.v3u) => {
    'use gpu';
    return (d.vec2f(gid.xy) + 0.5) * cell - HALF;
  };

  /** Runs `body` for every cell, as one pipeline. */
  const kernel = (body: (gid: d.v3u) => void) =>
    root.createComputePipeline({
      compute: tgpu.computeFn({
        workgroupSize: [WORKGROUP, WORKGROUP],
        in: { gid: d.builtin.globalInvocationId },
      })(({ gid }) => {
        'use gpu';
        if (gid.x >= size || gid.y >= size) return;
        body(gid);
      }),
    });

  return {
    size,
    /** Side of a cell in world units, and how many there are. */
    cell,
    count: size * size,
    indexOf,
    placeOf,
    kernel,
    run(pass: TgpuComputePass, pipeline: ReturnType<typeof kernel>) {
      pipeline.with(pass).dispatchWorkgroups(groups, groups);
    },
  };
}

type Cells = ReturnType<typeof createCells>;

/**
 * Moves the water in `level` downhill through the cells' `sides`, as much out of one cell as into
 * the next, so that none is made or lost.
 */
export function createFlow(
  root: TgpuRoot,
  { cell, count, indexOf, kernel, run, size }: Cells,
  /** Ground height and water depth of each cell. */
  level: TgpuMutable<d.WgslArray<d.Vec2f>>,
  /** Speed through each cell's right and lower side, and the water that passes there. */
  sides: TgpuMutable<d.WgslArray<d.Vec4f>>,
) {
  /** Water may cross most of a cell in a tick, and never outruns `FASTEST`. */
  const fastest = Math.min((0.85 * cell) / TICK, FASTEST);
  /** Share of what a cell would let go that it has, so that it never gives more than its water. */
  const share = root.createMutable(d.arrayOf(d.f32, count));

  /** Speed through the side between two cells after a tick of gravity and drag. */
  const pushed = (speed: number, here: d.v2f, next: d.v2f) => {
    'use gpu';
    const top = std.max(here.x, next.x);
    const depth = std.max(here.x + here.y, next.x + next.y) - top;
    if (depth < 1e-5) return d.f32(0);
    const pull = GRAVITY * std.min(1, WAVE_DEPTH / depth);
    const faster = speed - ((next.x + next.y - here.x - here.y) * pull * TICK) / cell;
    const drag = 1 + TICK * (FILM_DRAG / (depth * depth + 1e-6) + DRAG);
    return std.clamp(faster / drag, -fastest, fastest);
  };

  const push = kernel((gid) => {
    'use gpu';
    const at = indexOf(gid.x, gid.y);
    const old = sides.$[at];
    const here = d.vec2f(level.$[at]);
    const right = d.vec2f(level.$[indexOf(d.i32(gid.x) + 1, d.i32(gid.y))]);
    const below = d.vec2f(level.$[indexOf(d.i32(gid.x), d.i32(gid.y) + 1)]);
    let x = pushed(old.x, here, right);
    let y = pushed(old.y, here, below);
    if (gid.x + 1 >= size) x = 0;
    if (gid.y + 1 >= size) y = 0;
    // The limit is a circle, or water would spread in squares
    const slower = std.min(1, fastest / std.max(std.length(d.vec2f(x, y)), 1e-5));
    x *= slower;
    y *= slower;
    sides.$[at] = d.vec4f(
      x,
      y,
      x * std.select(right.y, here.y, x > 0),
      y * std.select(below.y, here.y, y > 0),
    );
  });

  const ration = kernel((gid) => {
    'use gpu';
    const at = indexOf(gid.x, gid.y);
    const out = sides.$[at].zw;
    let leaving = std.max(0, out.x) + std.max(0, out.y);
    if (gid.x > 0) leaving += std.max(0, -sides.$[at - 1].z);
    if (gid.y > 0) leaving += std.max(0, -sides.$[at - d.i32(size)].w);
    share.$[at] = std.min(1, (level.$[at].y * cell) / std.max(leaving * TICK, 1e-9));
  });

  /** What really passes a side: the giving cell's ration of it. */
  const passing = (flux: number, here: number, next: number) => {
    'use gpu';
    return flux * std.select(share.$[next], share.$[here], flux > 0);
  };

  const fill = kernel((gid) => {
    'use gpu';
    const at = indexOf(gid.x, gid.y);
    const out = sides.$[at].zw;
    const above = d.i32(size);
    let gained = d.f32(0);
    if (gid.x + 1 < size) gained -= passing(out.x, at, at + 1);
    if (gid.y + 1 < size) gained -= passing(out.y, at, at + above);
    if (gid.x > 0) gained += passing(sides.$[at - 1].z, at - 1, at);
    if (gid.y > 0) gained += passing(sides.$[at - above].w, at - above, at);
    level.$[at].y = std.max(0, level.$[at].y + (gained * TICK) / cell);
  });

  return {
    fastest,
    /** Records a step's worth of ticks. */
    move(pass: TgpuComputePass) {
      for (let k = 0; k < SUBSTEPS; k++) {
        run(pass, push);
        run(pass, ration);
        run(pass, fill);
      }
    },
  };
}
