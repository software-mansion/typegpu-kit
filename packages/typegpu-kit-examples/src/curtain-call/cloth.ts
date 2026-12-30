import { grid } from '@typegpu/kit';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { COLS, COUNT, FULLNESS, HALVES, HEM, ROWS, type Layout } from './layout.ts';
import { createDress } from './dress.ts';
import { createPleats } from './pleats.ts';
import { cordRow, H, kernel, LIMBS, Rig, SUBSTEPS, Thread, type Address } from './rig.ts';
import { createWeave } from './weave.ts';

/** Inverse masses of the velvet, and of its gold: the braid at the hem and the fringe's strands. */
const LIGHT = 1;
const HEAVY = 0.45;
/** The furthest a limb shoves a thread in a substep, whatever the frame moved it by. */
const SHOVE = 0.009;
/** The fastest a thread moves, in world units a second. */
const FASTEST = 7;
/** Air drag along a thread's normal and in every direction, per second. */
const DRAG = { broadside: 3.2, all: 0.55 };
/** Height over the sill at which fallen velvet lies, on the footlights. */
const HEAP = 0.08;
/** The furthest a hook carries its velvet in a substep, back to its place on the rail. */
const CARRY = 0.007;
/** Columns by the wall, which always hang behind the card. */
const WALL = COLS * 0.4;
/** Rows of the heading that keep their pleats, stiffened as buckram is. */
const BUCKRAM = 9;

/** Threads either side of a leading corner that a reel's cord holds. */
const CORNER = { cols: 7, rows: 7 };

/** Keeps `point` within `reach` of `anchor`, taking `share` of what it is over. */
const leash = (point: d.v3f, anchor: d.v3f, reach: number, share: number) => {
  'use gpu';
  const from = point - anchor;
  const length = std.length(from);
  return point - from * ((std.max(length - reach, 0) / std.max(length, 1e-5)) * share);
};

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

  /** Columns of `half` still on their hooks, counted from the wall. */
  const hooked = (half: number) => {
    'use gpu';
    return (1 - std.select(rig.$.torn.y, rig.$.torn.x, half === 0)) * COLS;
  };

  const weave = createWeave(root, now, rig);
  const dress = createDress(root, now, threads, rig);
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
    threads.$[i] = Thread({ normal: d.vec3f(0, 0, 1), open: 1, nap: d.vec2f(), strain: 0 });
    held.$[i] = d.vec4f();
  });

  /** Moves every thread by its speed, gravity and the air for a substep. */
  const move = pipelineOf(({ c, r, half, i }) => {
    'use gpu';
    const here = d.vec4f(now.$[i]);
    if (r === 0) {
      here.w = std.select(d.f32(LIGHT), d.f32(0), d.f32(c) < hooked(half));
    }
    if (here.w === 0) {
      const way = (pins.$[half * COLS + c].xyz - here.xyz) * 0.18;
      before.$[i] = d.vec4f(here);
      now.$[i] = d.vec4f(here.xyz + way * std.min(1, CARRY / std.max(std.length(way), 1e-6)), 0);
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

    const on = hooked(half);
    const hangs = d.f32(c) < on;

    if (hangs && r < BUCKRAM) {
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

    if (hangs && rig.$.drawn > 0) {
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

    // A half that comes off its hooks leaves the other to swing back
    const torn = std.select(rig.$.torn.y, rig.$.torn.x, half === 0);
    const chosen = rig.$.side < 0 || rig.$.side === d.f32(half);
    const grip = held.$[i];
    if (rig.$.hand.w > 0 && grip.w > 0 && chosen) {
      const wanted = rig.$.hand.xyz + grip.xyz;
      const pull = (wanted - point) * (0.3 * grip.w * rig.$.hand.w);
      point += pull * std.min(1, 0.02 / std.max(std.length(pull), 1e-5));
    }

    // Each half's leading corner is tied to the scrubber's knob by a cord on a reel, till it falls
    if (torn === 0 && c >= COLS - CORNER.cols && r <= HEM && r > HEM - CORNER.rows) {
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
      const wanted = std.select(d.f32(-0.07), d.f32(0.03), front);
      before.$[i].z += wanted - point.z;
      point.z = wanted;
    }

    if (hangs) {
      // Nothing hangs lower than its own length of velvet
      point = leash(point, pin, d.f32(r) * rig.$.spacing.y * 1.004, d.f32(1));
    } else {
      // Off its hooks it hangs from the last that holds, and lies in a heap on the sill
      const last = std.max(std.ceil(on) - 1, 0);
      const reach = std.length(d.vec2f(d.f32(c) - last, d.f32(r)) * rig.$.spacing);
      point = leash(point, pins.$[half * COLS + d.u32(last)].xyz, reach * 1.004, d.f32(1));
      const floor = -rig.$.window.y + HEAP;
      if (point.y < floor && point.z < 0) {
        point = d.vec3f(std.mix(point.x, start.x, 0.4), floor, std.mix(point.z, start.z, 0.4));
      }
    }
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

  const over = (pass: TgpuComputePass, pipeline: ReturnType<typeof pipelineOf>) => {
    pass.setPipeline(pipeline);
    pass.dispatchWorkgroups(COLS / 16, ROWS / 8, HALVES);
  };

  return {
    now,
    threads,
    reels,
    rig,
    /** Batches of constraints solved in each substep. */
    batches: weave.batches,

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
        weave.solve(pass);
        over(pass, hold);
      }
      cells.sort(pass);
      over(pass, part);
    },
    /** Records what the velvet's shading reads of its threads. */
    prepare: (pass: TgpuComputePass) => over(pass, dress),
  };
}

export type Cloth = ReturnType<typeof createCloth>;
