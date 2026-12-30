import { grid } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { COLS, COUNT, FULLNESS, HALVES, HEM, ROWS, type Layout } from './layout.ts';
import { createPleats } from './pleats.ts';

/** Seconds of a step, and of each of the solver's substeps in it. */
export const STEP = 1 / 120;
const SUBSTEPS = 5;
const H = STEP / SUBSTEPS;

/**
 * How far each kind of thread gives, as XPBD compliance in metres per newton: along the weave,
 * across its diagonal, and against folding tighter than `BEND` threads.
 */
const COMPLIANCE = { weave: 0, bias: 4e-6, fold: 1.4e-5 };
const BEND = 4;
/** Inverse masses of the velvet, and of its gold: the braid at the hem and the fringe's strands. */
const LIGHT = 1;
const HEAVY = 0.45;
/** The furthest a limb shoves a thread in a substep, whatever the frame moved it by. */
const SHOVE = 0.009;
/** The fastest a thread moves, in world units a second. */
const FASTEST = 7;
/** Air drag along a thread's normal and in every direction, per second. */
const DRAG = { broadside: 3.2, all: 0.55 };
/** Columns by the wall, which always hang behind the card. */
const WALL = COLS * 0.4;
/** Rows of the heading that keep their pleats, stiffened as buckram is. */
const BUCKRAM = 9;

/** What the solver does, for the stats that players keep for nerds. */
export const SOLVER = {
  batches: 14,
  substeps: SUBSTEPS,
  rate: Math.round(1 / STEP),
  constraints:
    HALVES *
    ((COLS - 1) * (HEM + 1) + COLS * (ROWS - 1) +
      2 * (COLS - 1) * HEM +
      (COLS - BEND) * (HEM + 1) + COLS * (ROWS - BEND) + COLS * (ROWS - 2)),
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
});

/** A thread's column, row and half, and its place in the buffers. */
const Address = d.struct({ c: d.u32, r: d.u32, half: d.u32, i: d.u32 });

/** Share of a half's height at which its cord is sewn on, at the wall and at the leading edge. */
const SEWN = { wall: 0.46, lead: 0.7 };
/** Threads either side of a leading corner that a reel's cord holds. */
const CORNER = { cols: 7, rows: 7 };

/** Threads sampled round one for its occlusion: columns, rows. */
const AROUND = [
  [3, 0], [-3, 0], [6, 2], [-6, -2], [10, -3], [-10, 3], [15, 1], [-15, -1],
  [21, 5], [-21, -5], [28, -4], [-28, 4], [36, 2], [-36, -2], [2, 9], [-2, -9],
  [8, 14], [-8, -14], [13, -11], [-13, 11],
] as const;
const RINGS = tgpu.const(
  d.arrayOf(d.vec2i, AROUND.length),
  AROUND.map(([c, r]) => d.vec2i(c, r)),
);

/** The thread at column `c` and row `r` of `half`. Columns run from the wall to the leading edge. */
export const threadAt = tgpu.fn([d.u32, d.u32, d.u32], d.u32)((c, r, half) => {
  'use gpu';
  return (half * ROWS + r) * COLS + c;
});

/** The row a half's cord is sewn to at column `c`. */
export const cordRow = tgpu.fn([d.u32], d.f32)((c) => {
  'use gpu';
  return std.mix(SEWN.wall, SEWN.lead, d.f32(c) / (COLS - 1)) * HEM;
});

/**
 * Both halves of the curtain, as particles held by XPBD constraints: threads down and across that
 * hardly give, softer ones over the diagonals, and folds that resist closing. Each kind is coloured
 * into batches no two constraints of which share a particle, solved one after another in small
 * substeps, so the velvet keeps its length and its swing under any drag.
 */
export function createCloth(root: TgpuRoot) {
  const pleats = createPleats();
  /** Each thread's place, and its inverse mass: 0 for the pins of the heading. */
  const now = root.createMutable(d.arrayOf(d.vec4f, COUNT));
  const before = root.createMutable(d.arrayOf(d.vec4f, COUNT));
  const threads = root.createMutable(d.arrayOf(Thread, COUNT));
  const pins = root.createReadonly(d.arrayOf(d.vec4f, COLS * HALVES));
  /** What the hand holds: each thread's place from the hand, and how firmly. */
  const held = root.createMutable(d.arrayOf(d.vec4f, COUNT));
  /** How much cord each reel has paid out. */
  const reels = root.createMutable(d.arrayOf(d.f32, HALVES));
  const rig = root.createUniform(Rig);

  const kernel = (body: (thread: d.Infer<typeof Address>) => void) =>
    tgpu.computeFn({ workgroupSize: [16, 8], in: { id: d.builtin.globalInvocationId } })(
      ({ id }) => {
        'use gpu';
        if (id.x >= COLS || id.y >= ROWS) return;
        body(Address({ c: id.x, r: id.y, half: id.z, i: threadAt(id.x, id.y, id.z) }));
      },
    );
  const pipelineOf = (body: (thread: d.Infer<typeof Address>) => void) =>
    root.createComputePipeline({ compute: kernel(body) });

  /** Hangs the cloth from its pins, at rest. */
  const hang = pipelineOf(({ c, r, half, i }) => {
    'use gpu';
    const pin = pins.$[half * COLS + c].xyz;
    const weight = std.select(d.f32(LIGHT), d.f32(HEAVY), r >= HEM - 3);
    const down = d.f32(r) * rig.$.spacing.y;
    // Hung a little askew, so it settles as the curtain is first seen
    const askew = std.sin(d.f32(c) * 0.09 + d.f32(half) * 2 + down * 1.3) * 0.012 * down;
    const here = pin + d.vec3f(askew, -down, askew * 0.5);
    now.$[i] = d.vec4f(here, std.select(weight, d.f32(0), r === 0));
    before.$[i] = d.vec4f(here, 0);
    threads.$[i] = Thread({ normal: d.vec3f(0, 0, 1), open: 1, nap: d.vec2f() });
    held.$[i] = d.vec4f();
  });

  /** Moves every thread by its speed, gravity and the air for a substep. */
  const move = pipelineOf(({ c, half, i }) => {
    'use gpu';
    const here = d.vec4f(now.$[i]);
    if (here.w === 0) {
      const pin = pins.$[half * COLS + c].xyz;
      before.$[i] = d.vec4f(here);
      now.$[i] = d.vec4f(std.mix(here.xyz, pin, 0.18), 0);
      return;
    }
    let speed = (here.xyz - before.$[i].xyz) / H;
    speed *= std.min(1, FASTEST / std.max(std.length(speed), 1e-4));
    const normal = threads.$[i].normal;
    const wind = rig.$.draught * std.sin(here.x * 2.1 + here.y * 1.3 + rig.$.time * 1.9);
    speed -= normal * std.dot(speed - wind, normal) * (DRAG.broadside * H);
    speed *= 1 - DRAG.all * H;
    speed.y -= rig.$.gravity * H;
    before.$[i] = d.vec4f(here);
    now.$[i] = d.vec4f(here.xyz + speed * H, here.w);
  });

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
        first = d.vec2i(std.intdiv(at.x, stride) * stride * 2 + (at.x % stride) + stride * parity, at.y);
      } else {
        first = d.vec2i(at.x, std.intdiv(at.y, stride) * stride * 2 + (at.y % stride) + stride * parity);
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
      const weights = a.w + b.w + give;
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
  const both = (options: { across: number; down: number; compliance: number; pushes?: boolean }) => [
    batch({ ...options, parity: 0 }),
    batch({ ...options, parity: 1 }),
  ];
  const constraints = [
    ...both({ across: BEND, down: 0, compliance: COMPLIANCE.fold, pushes: true }),
    ...both({ across: 0, down: BEND, compliance: COMPLIANCE.fold, pushes: true }),
    ...both({ across: 0, down: 2, compliance: COMPLIANCE.fold, pushes: true }),
    ...both({ across: 1, down: 1, compliance: COMPLIANCE.bias }),
    ...both({ across: 1, down: -1, compliance: COMPLIANCE.bias }),
    ...both({ across: 1, down: 0, compliance: COMPLIANCE.weave }),
    ...both({ across: 0, down: 1, compliance: COMPLIANCE.weave }),
  ];

  /** Keeps `point` within `reach` of `anchor`, taking `share` of what it is over. */
  const leash = (point: d.v3f, anchor: d.v3f, reach: number, share: number) => {
    'use gpu';
    const from = point - anchor;
    const length = std.length(from);
    return point - from * ((std.max(length - reach, 0) / std.max(length, 1e-5)) * share);
  };

  /**
   * What holds single threads: the pins above them, the cords, the hand, the scrubber's reels, the
   * performer, and the card round the window.
   */
  const hold = pipelineOf(({ c, r, half, i }) => {
    'use gpu';
    const here = d.vec4f(now.$[i]);
    if (here.w === 0) return;
    const start = before.$[i].xyz;
    const side = std.select(d.f32(1), d.f32(-1), half === 0);
    const haul = std.select(rig.$.hauled.y, rig.$.hauled.x, half === 0);
    const pin = pins.$[half * COLS + c].xyz;
    let point = d.vec3f(here.xyz);

    if (r < BUCKRAM) {
      const stiff = 0.3 * (1 - d.f32(r) / BUCKRAM);
      point.x = std.mix(point.x, pin.x, stiff);
      point.z = std.mix(point.z, pin.z, stiff);
    }

    // The cord runs through rings sewn along a line, and bunches them at its pulley
    const line = cordRow(c);
    const off = std.abs(d.f32(r) - line);
    if (haul > 0.001 && off < 1.5) {
      const pulley = d.vec3f(rig.$.pulley.x * side, rig.$.pulley.yz);
      const s = d.f32(c) / (COLS - 1);
      const down = line * rig.$.spacing.y - (rig.$.window.y - rig.$.pulley.y);
      const slack = std.length(d.vec2f(s * rig.$.window.x + 0.1, down)) + 0.12;
      point = leash(point, pulley, std.mix(slack, 0.045 + 0.13 * s, haul), 0.35);
    }

    if (rig.$.drawn > 0) {
      const home = d.f32(c) / (COLS - 1);
      point.x += std.clamp((pin.x - point.x) * 0.05, -0.006, 0.006) * rig.$.drawn * (0.35 + home);
    }

    const gap = rig.$.gap;
    if (gap.z > 0.005 && d.f32(c) > COLS * 0.72) {
      const up = (point.y - gap.y) / gap.w;
      const wide = gap.z * std.exp(-up * up);
      const past = wide - (point.x - gap.x) * side;
      const lead = std.smoothstep(COLS * 0.72, COLS * 0.92, d.f32(c));
      if (past > 0) {
        point.x += std.min(past * 0.12, 0.004) * side * lead;
      }
    }

    const grip = held.$[i];
    if (rig.$.hand.w > 0 && grip.w > 0) {
      const wanted = rig.$.hand.xyz + grip.xyz;
      const pull = (wanted - point) * (0.3 * grip.w * rig.$.hand.w);
      point += pull * std.min(1, 0.02 / std.max(std.length(pull), 1e-5));
    }

    // Each half's leading corner is tied to the scrubber's knob by a cord on a reel
    if (c >= COLS - CORNER.cols && r <= HEM && r > HEM - CORNER.rows) {
      if (rig.$.knob.w < 0.5) {
        if (c === COLS - 1 && r === HEM) {
          reels.$[half] = std.distance(point, rig.$.knob.xyz) + 0.015;
        }
      } else {
        const pulled = leash(point, rig.$.knob.xyz, reels.$[half], 0.25);
        const pull = pulled - point;
        point += pull * std.min(1, 0.012 / std.max(std.length(pull), 1e-5));
      }
    }

    for (let k = d.u32(0); k < LIMBS; k++) {
      const limb = rig.$.limbs[k];
      if (limb.baseRadius <= 0) continue;
      const along = limb.tip - limb.base;
      const t = std.saturate(
        std.dot(point - limb.base, along) / std.max(std.dot(along, along), 1e-6),
      );
      const out = point - (limb.base + along * t);
      const far = std.length(out);
      const radius = std.mix(limb.baseRadius, limb.tipRadius, t) + rig.$.thick * 0.5;
      if (far < radius) {
        point += out * (std.min(radius - far, SHOVE) / std.max(far, 1e-5));
        const slide = point - start;
        const outward = out / std.max(far, 1e-5);
        point -= (slide - outward * std.dot(slide, outward)) * 0.25;
      }
    }

    // The card is solid beyond the window: cloth is before it or behind it
    const beyond = std.max(std.abs(point.x) - rig.$.window.x, std.abs(point.y) - rig.$.window.y);
    if (beyond > 0 && point.z > -0.07 && point.z < 0.03) {
      const front = point.z > -0.03 && d.f32(c) > WALL;
      point.z = std.select(d.f32(-0.07), d.f32(0.03), front);
    }

    // Nothing hangs lower than its own length of velvet
    point = leash(point, pin, d.f32(r) * rig.$.spacing.y * 1.004, d.f32(1));
    now.$[i] = d.vec4f(point, here.w);
  });

  /** Takes hold of the threads near the hand, all the layers under it. */
  const grasp = pipelineOf(({ i }) => {
    'use gpu';
    const from = now.$[i].xyz - rig.$.hand.xyz;
    const near = std.length(from.xy);
    const firm = 1 - std.smoothstep(0.05, 0.13, near);
    // The fist closes: what it holds draws in
    held.$[i] = d.vec4f(from.xy * 0.45, from.z * 0.6, firm);
  });

  /** Which threads lie near each other, for the velvet to rest on itself. */
  const cells = grid.create(
    root,
    { capacity: COUNT },
    {
      low: d.vec3f(-2.6, -1.7, -0.75),
      size: d.vec3f(5.2, 3.2, 1.9),
      sight: 0.04,
      position: (i) => {
        'use gpu';
        return now.$[i].xyz;
      },
      item: d.vec4f,
      itemOf: (i) => {
        'use gpu';
        return d.vec4f(now.$[i].xyz, d.f32(i));
      },
    },
  );

  /** Parts threads nearer than the velvet is thick, without giving them speed. */
  const part = pipelineOf(({ i }) => {
    'use gpu';
    const here = d.vec4f(now.$[i]);
    if (here.w === 0) return;
    let push = d.vec3f();
    let met = d.f32(0);
    const near = d.ref(cells.around(here.xyz));
    while (cells.next(near)) {
      const other = d.vec4f(cells.neighbour(near));
      if (d.u32(other.w) === i) continue;
      const apart = here.xyz - other.xyz;
      const far = std.length(apart);
      if (far >= rig.$.thick || far < 1e-6) continue;
      push += apart * ((0.5 * (rig.$.thick - far)) / far);
      met += 1;
    }
    if (met === 0) return;
    push = push / std.max(1, met * 0.6);
    const moved = here.xyz - before.$[i].xyz;
    const way = push / std.max(std.length(push), 1e-6);
    // Loses the speed at which the layers met, and some of their sliding
    const kept = (moved - way * std.min(std.dot(moved, way), 0)) * 0.985;
    now.$[i] = d.vec4f(here.xyz + push, here.w);
    before.$[i] = d.vec4f(here.xyz + push - kept, 0);
  });

  /** Thread `c`, `r` of a half, clamped to its edges. */
  const place = tgpu.fn([d.i32, d.i32, d.u32], d.vec3f)((c, r, half) => {
    'use gpu';
    const column = d.u32(std.clamp(d.f32(c), 0, COLS - 1));
    const row = d.u32(std.clamp(d.f32(r), 0, ROWS - 1));
    return now.$[threadAt(column, row, half)].xyz;
  });

  /** Finds each thread's normal, how open its fold is, and which way its pile lies. */
  const dress = pipelineOf(({ c, r, half, i }) => {
    'use gpu';
    const x = d.i32(c);
    const y = d.i32(r);
    const side = std.select(d.f32(-1), d.f32(1), half === 0);
    const across = place(x + 1, y, half) - place(x - 1, y, half);
    const down = place(x, y + 1, half) - place(x, y - 1, half);
    const facing = std.cross(down, across) * side;
    const normal = facing / std.max(std.length(facing), 1e-7);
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
    const touch = 1 - std.smoothstep(0.02, 0.1, std.distance(here.xy, stroke.xy));
    nap += (stroke.zw - nap * std.length(stroke.zw)) * touch * std.saturate(normal.z);
    threads.$[i] = Thread({ normal, open: std.mix(threads.$[i].open, open, 1 - std.exp(-55 * rig.$.frame)), nap });
  });

  const over = (pass: TgpuComputePass, pipeline: ReturnType<typeof pipelineOf>) => {
    pass.setPipeline(pipeline);
    pass.dispatchWorkgroups(COLS / 16, ROWS / 8, HALVES);
  };

  return {
    now,
    threads,
    reels,
    rig,

    /** Writes the window and the velvet's size for it. Follow it with `hang`. */
    fit(layout: Layout) {
      const across = (layout.half * FULLNESS) / (COLS - 1);
      const down = (layout.top - layout.tips) / (ROWS - 1);
      rig.patch({
        window: d.vec2f(...layout.window),
        spacing: d.vec2f(across, down),
        thick: Math.min(across, down) * 0.92,
      });
    },
    /** Slides each half's leading edge `lead` past the middle, negative when parted. */
    slide(layout: Layout, lead: number) {
      if (pleats.lay(layout, lead)) pins.write(pleats.pins);
    },
    hang: (pass: TgpuComputePass) => over(pass, hang),
    grasp: (pass: TgpuComputePass) => over(pass, grasp),

    step(pass: TgpuComputePass) {
      for (let k = 0; k < SUBSTEPS; k++) {
        over(pass, move);
        for (const solve of constraints) solve(pass);
        over(pass, hold);
      }
      cells.sort(pass);
      over(pass, part);
    },
    dress: (pass: TgpuComputePass) => over(pass, dress),
  };
}

export type Cloth = ReturnType<typeof createCloth>;
