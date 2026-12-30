import { d, std, tgpu } from 'typegpu';
import { COLS, HALVES, HEM, ROWS } from './layout.ts';

/** Threads a fold's constraint spans. */
export const BEND = 4;
/** Seconds of a step, and of each of the solver's substeps in it. */
export const STEP = 1 / 120;
export const SUBSTEPS = 5;
export const H = STEP / SUBSTEPS;

/** What the solver does, for the stats that players keep for nerds. */
export const SOLVER = {
  substeps: SUBSTEPS,
  rate: Math.round(1 / STEP),
  constraints:
    HALVES *
    ((COLS - 1) * (HEM + 1) +
      COLS * (ROWS - 1) +
      2 * (COLS - 1) * HEM +
      (COLS - BEND) * (HEM + 1) +
      COLS * (ROWS - BEND) +
      COLS * (ROWS - 2)),
};

/** Performer's limbs that push the cloth, as round cones. */
export const LIMBS = 5;
export const Limb = d.struct({
  base: d.vec3f,
  baseRadius: d.f32,
  tip: d.vec3f,
  tipRadius: d.f32,
});

/** What moves the cloth, written once a frame. */
export const Rig = d.struct({
  /** Half the window's size, and the spacing of threads across and down. */
  window: d.vec2f,
  spacing: d.vec2f,
  /** How far the cords have hauled each half up, from 0 to 1. */
  hauled: d.vec2f,
  gravity: d.f32,
  time: d.f32,
  /** Share of each half's width that has come off its hooks, from its leading edge. */
  torn: d.vec2f,
  /** How hard the closing cord draws the halves back together, from 0 to 1. */
  drawn: d.f32,
  /** The pulley of the right half's cord. The left one mirrors it. */
  pulley: d.vec3f,
  /** How thick the velvet is where it lies on itself. */
  thick: d.f32,
  /** A gap a performer holds open between the halves: its middle, half width and half height. */
  gap: d.vec4f,
  /** Where the hand holds the velvet, and how hard, from 0 to 1. */
  hand: d.vec4f,
  /** The half the hand pulls at alone, 0 or 1, or -1 for every layer it took hold of. */
  side: d.f32,
  /** The scrubber's knob, and 1 while its reels are locked. */
  knob: d.vec4f,
  /** Where the pointer strokes the pile in x and y, and which way. */
  stroke: d.vec4f,
  /** Seconds of the frame, which the pile and the light in the folds take to settle. */
  frame: d.f32,
  /** Draught from the stage. */
  draught: d.vec3f,
  limbs: d.arrayOf(Limb, LIMBS),
});

/** What the velvet's shading reads of a thread. */
export const Thread = d.struct({
  normal: d.vec3f,
  /** Share of the light around that reaches it past its own folds. */
  open: d.f32,
  /** Which way its pile has been stroked. */
  nap: d.vec2f,
  /** How far the threads at it are pulled past their length, as a share of it. */
  strain: d.f32,
});

/** A thread's column, row and half, and its place in the buffers. */
export const Address = d.struct({ c: d.u32, r: d.u32, half: d.u32, i: d.u32 });

/** Share of a half's height at which its cord is sewn on, at the wall and at the leading edge. */
const SEWN = { wall: 0.46, lead: 0.7 };

/** The thread at column `c` and row `r` of `half`. Columns run from the wall to the leading edge. */
export const threadAt = tgpu.fn(
  [d.u32, d.u32, d.u32],
  d.u32,
)((c, r, half) => {
  'use gpu';
  return (half * ROWS + r) * COLS + c;
});

/** The row a half's cord is sewn to at column `c`. */
export const cordRow = tgpu.fn(
  [d.u32],
  d.f32,
)((c) => {
  'use gpu';
  return std.mix(SEWN.wall, SEWN.lead, d.f32(c) / (COLS - 1)) * HEM;
});

/** A kernel that runs `body` for every thread. */
export const kernel = (body: (thread: d.Infer<typeof Address>) => void) =>
  tgpu.computeFn({ workgroupSize: [16, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
    'use gpu';
    if (id.x >= COLS || id.y >= ROWS) return;
    body(Address({ c: id.x, r: id.y, half: id.z, i: threadAt(id.x, id.y, id.z) }));
  });
