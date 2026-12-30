import { grid, type Frame } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { APPS, BEAD, DOTS, FOLDER, POST, type BoardGpu } from './board.ts';
import { KINDS, type Matrix } from './species.ts';

const WORKGROUP = 64;
const GROUPS = Math.ceil(DOTS / WORKGROUP);
/** Seconds a step simulates. */
export const STEP = 1 / 120;

/** How far a dot feels others. */
const REACH = BEAD * 12.5;
/** The distance two dots keep, as a share of `REACH`. */
const NEAR = 0.155;
/** Pull at a taste of 1 and push of two dots on top of each other. */
const PULL = 2.1;
const PUSH = 15;
/** Neighbours at which pulls start to share, so that bodies keep their dots side by side. */
const FULL = 20;
/** Neighbours at which pulls weaken further, and at which they stop, so that no body is crushed. */
const PACKED = 190;
const CRUSHED = 460;
/** Seconds in which drag halves a dot's speed. */
const HALVING = 0.045;
/** The same for a dot just thrown from its badge. */
const THROWN = 0.26;
/** The fastest a dot goes. */
const FASTEST = 2.6;
/** How far from an icon dots feel its edge, and how hard it pushes. */
const SHY = BEAD * 2.4;
const WALL = 26;
/** The last dot's size, which its children share out, and how much harder they keep apart. */
const GIANT = 9;
const FIRST = 2.2;
/** How far a dot is from its badge when it goes in. */
const DOOR = 0.026;
/** How far a finger is felt. */
const FINGER = 0.17;
/** Where the eyes look for a body, and the fewest dots one has. */
const BODY = 0.052;
const FEWEST = 40;
/** The fewest neighbours that draw the eyes to a new body. */
const WORTHY = 80;
/** An eye's radius on the smallest and the largest body, and on the last dot. */
const SMALL = 0.0098;
const LARGE = 0.0225;
const LONE = 0.0125;
const COLONY = 0.046;
/** Fixed point for summing offsets as integers. */
const FIXED = 2e5;

/** A dot's life: gone, inside a badge, loose on the screen, or being read. */
const [GONE, HELD, LOOSE, READ] = [0, 1, 2, 3];

const Dot = d.struct({
  position: d.vec2f,
  velocity: d.vec2f,
  state: d.u32,
  /** The app whose badge holds it. */
  home: d.u32,
  /** Its share of full size, and how far it has turned from badge red to its own colour. */
  size: d.f32,
  tint: d.f32,
});

/** What a slot keeps for good: its species, and the app whose badge it starts in. */
const Fate = d.struct({ kind: d.u32, app: d.u32 });

/** What a neighbour sees of a dot. */
const Seen = d.struct({ position: d.vec2f, kind: d.u32, size: d.f32 });

export const Eyes = d.struct({
  position: d.vec2f,
  velocity: d.vec2f,
  radius: d.f32,
  /** From 0 to 1. */
  open: d.f32,
});

const Tally = d.struct({
  apps: d.arrayOf(d.atomic(d.u32), APPS.length),
  mass: d.atomic(d.u32),
  x: d.atomic(d.i32),
  y: d.atomic(d.i32),
  /** The dot with the most neighbours: their number above 13 bits of its index. */
  crowd: d.atomic(d.u32),
});

/** What the story and the visitor do to the dots. */
export const Will = d.struct({
  /** Where a finger is, and its pull, below 0 to scare. */
  finger: d.vec2f,
  pull: d.f32,
  /** The app that calls its dots home, or `APPS.length` for none. */
  calling: d.u32,
  /** The chance this frame that a held dot leaves its badge, by app. */
  leaving: d.arrayOf(d.vec4f, 4),
  /** The wave that reads: its middle, radius, and 1 while it runs. */
  wave: d.vec2f,
  radius: d.f32,
  reading: d.f32,
  /** Dots born: slots from `parents` below `living` copy the slots from 0. */
  parents: d.u32,
  living: d.u32,
  /** 1 while the last dot waits alone in the open. */
  alone: d.f32,
  /** 1 while the last dot's children stay one red colony. */
  colony: d.f32,
  /** 1 while every dot flies back to the badge it started in, and 2 to put the late ones there. */
  homing: d.f32,
  /** 1 as the colony bursts. */
  scatter: d.f32,
  energy: d.f32,
  /** Seconds this frame simulates, and its random seed, which its steps share. */
  elapsed: d.f32,
  tick: d.f32,
});

/** Slots shuffled into kinds by share, so any run of slots has every kind; slot 0 is red. */
function kindsOf() {
  const kinds: number[] = [];
  const given = KINDS.map(() => 0);
  for (let i = 0; i < DOTS; i++) {
    let next = 0;
    KINDS.forEach(({ share }, k) => {
      if (share * (i + 1) - given[k] > KINDS[next].share * (i + 1) - given[next]) next = k;
    });
    given[next]++;
    kinds.push(next);
  }
  return kinds;
}

/** The dots: Particle Life in a neighbour grid, with badges that hold them and icons in the way. */
export function createLife(root: TgpuRoot, { board, appAt, badgeAt, iconAt, solid }: BoardGpu) {
  const homes = APPS.flatMap(({ unread }, app) => Array.from({ length: unread }, () => app));
  const rest = { position: d.vec2f(), velocity: d.vec2f(), size: 0, tint: 0 };
  const dots = root.createMutable(
    d.arrayOf(Dot, DOTS),
    homes.map((home) => ({ ...rest, state: HELD, home })),
  );
  const fates = root.createReadonly(
    d.arrayOf(Fate, DOTS),
    kindsOf().map((kind, i) => ({ kind, app: homes[i] })),
  );
  const tastes = root.createUniform(d.arrayOf(d.vec4f, 7));
  const will = root.createUniform(Will);
  const eyes = root.createMutable(Eyes);
  const tally = root.createMutable(Tally);
  const shown = dots.buffer.as('readonly');

  const cells = grid.create(
    root,
    { capacity: DOTS },
    {
      low: d.vec3f(-1.2, -1.2, 0),
      size: d.vec3f(2.4, 2.4, REACH),
      sight: REACH,
      item: Seen,
      // Dots nobody can feel wait in a far corner
      position: (i: number) => {
        'use gpu';
        if (shown.$[i].state !== LOOSE) return d.vec3f(1.19, 1.19, 0);
        return d.vec3f(shown.$[i].position, 0);
      },
      itemOf: (i: number) => {
        'use gpu';
        const dot = shown.$[i];
        return Seen({ position: dot.position, kind: fates.$[i].kind, size: dot.size });
      },
    },
  );

  /** What kind `a` feels for kind `b`. */
  const tasteOf = (a: number, b: number) => {
    'use gpu';
    const at = a * KINDS.length + b;
    return tastes.$[at >>> 2][at & 3];
  };

  const kernel = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  });

  const living = kernel(({ gid }) => {
    'use gpu';
    const i = gid.x;
    if (i >= DOTS) return;
    const dot = Dot(dots.$[i]);
    if (dot.state === GONE) return;
    randf.seed2(d.vec2f(d.f32(i) * 0.618, will.$.tick));

    // The wave reads what it reaches, but always leaves one
    const crest = std.length(dot.position - will.$.wave) - will.$.radius;
    const reads = will.$.reading > 0 && i > 0;
    if (dot.state === HELD && i === 0 && will.$.alone > 0) dot.state = LOOSE;
    if (dot.state === HELD) {
      if (will.$.homing > 0) dot.home = fates.$[i].app;
      dot.position = badgeAt(dot.home);
      dot.size = 0;
      dot.tint = 0;
      if (reads && std.length(dot.position - will.$.wave) < will.$.radius) {
        dot.state = GONE;
      } else if (randf.sample() < will.$.leaving[dot.home >>> 2][dot.home & 3]) {
        // Out through the badge's rim, and a little towards the middle of the screen
        const way = randf.inUnitCircle();
        dot.state = LOOSE;
        dot.size = 0.45;
        dot.position += way * d.vec2f(0.032, 0.014);
        dot.velocity = (way * 1.5 + d.vec2f(-0.14, 0.24)) * (0.35 + 1.35 * randf.sample());
      }
      dots.$[i] = Dot(dot);
      return;
    }
    if (dot.state === READ) {
      dot.size -= STEP * 4;
      dot.position += dot.velocity * STEP;
      if (dot.size <= 0) dot.state = GONE;
      dots.$[i] = Dot(dot);
      return;
    }
    if (reads && crest < 0) {
      dot.state = READ;
      dots.$[i] = Dot(dot);
      return;
    }

    // Particle Life: everyone too near pushes, and further out tastes decide
    const kind = fates.$[i].kind;
    const lone = will.$.alone + will.$.colony;
    const position = d.vec3f(dot.position, 0);
    let push = d.vec2f();
    let pull = d.vec2f();
    let close = d.u32(0);
    const near = d.ref(cells.around(position));
    while (cells.next(near)) {
      const other = cells.neighbour(near);
      const offset = other.position - dot.position;
      const distance = std.length(offset) / REACH;
      if (distance >= 1 || distance < 1e-5) continue;
      const toward = offset / (distance * REACH);
      close += 1;
      // Only the last dot's first children are larger than 1
      const room = NEAR * std.max(1, (dot.size + other.size) * 0.36);
      if (distance < room) {
        const firm = PUSH * std.mix(1, FIRST, will.$.colony);
        push -= toward * (1 - distance / room) * firm * std.min(other.size, 1);
      } else {
        const swell = 1 - std.abs(2 * distance - 1 - room) / (1 - room);
        pull +=
          toward *
          std.mix(tasteOf(kind, other.kind), 0.12, will.$.colony) *
          swell *
          std.min(other.size, 1);
      }
    }
    // A dot just thrown flies over everything before it feels anything
    const awake = std.smoothstep(0.2, 0.6, dot.tint + lone);
    const crowd = d.f32(close);
    const share = (FULL / std.max(FULL, crowd)) * std.smoothstep(CRUSHED, PACKED, crowd);
    push += pull * PULL * share * will.$.energy * awake;

    // A finger feeds them or frightens them
    const finger = will.$.finger - dot.position;
    const far = std.max(std.length(finger), 1e-4);
    if (far < FINGER) push += (finger / far) * will.$.pull * std.smoothstep(FINGER, 0.02, far);

    // A called dot spirals home, and its badge swallows it
    const homing = will.$.homing > 0;
    const caller = std.select(will.$.calling, fates.$[i].app, homing);
    const called = homing || (caller < APPS.length && appAt(dot.position) === caller);
    if (called) {
      const way = badgeAt(caller % APPS.length) - dot.position;
      const left = std.max(std.length(way), 1e-4);
      const ahead = way / left;
      const swirl = d.vec2f(-ahead.y, ahead.x) * std.min(left * 2.4, 0.8);
      const eager = 1.05 + 0.6 * std.fract(d.f32(i) * 0.618);
      push += ((ahead + swirl) * (eager + left) - dot.velocity) * 11;
      if (left < DOOR || will.$.homing > 1) {
        dot.state = HELD;
        dot.home = caller;
      }
    }

    // Dots flee the wave before it takes them
    if (will.$.reading > 0) {
      const away = std.normalize(dot.position - will.$.wave + d.vec2f(1e-4));
      push += away * std.smoothstep(0.13, 0, crest) * 16;
    }

    // The last one waits in the open beside the middle icon, and its children stay round there
    const open = iconAt(POST) + d.vec2f(board.$.cell.x * 0.47, 0);
    if (i === 0) push += (open - dot.position) * 90 * will.$.alone;
    push += (open - dot.position) * 34 * will.$.colony;

    // Icons and the button are solid, and the folder holds on a little
    const e = BEAD * 0.25;
    const edge = solid(dot.position);
    if (edge < SHY && !called && lone === 0) {
      const slope = d.vec2f(
        solid(dot.position + d.vec2f(e, 0)) - solid(dot.position - d.vec2f(e, 0)),
        solid(dot.position + d.vec2f(0, e)) - solid(dot.position - d.vec2f(0, e)),
      );
      const out = slope / std.max(std.length(slope), 1e-6);
      push += out * WALL * awake * std.min((SHY - edge) / SHY, 1.6);
    }
    if (appAt(dot.position) === FOLDER) {
      const inside = iconAt(FOLDER) - dot.position;
      push +=
        inside * 14 * std.smoothstep(board.$.icon * 1.5, board.$.icon * 0.6, std.length(inside));
    }
    const room = board.$.half - BEAD * 3;
    push += (std.clamp(dot.position, room * -1, room) - dot.position) * 900;

    // Once, however many steps this frame has: a colony's tint is 0 until it bursts
    if (will.$.scatter > 0 && dot.tint === 0) {
      dot.velocity = (dot.position - open) * 11 + randf.inUnitCircle() * 1.1;
    }

    let velocity = (dot.velocity + push * STEP) * 0.5 ** (STEP / std.mix(THROWN, HALVING, awake));
    const speed = std.length(velocity);
    if (speed > FASTEST) velocity *= FASTEST / speed;
    dot.velocity = d.vec2f(velocity);
    dot.position = std.clamp(dot.position + velocity * STEP, board.$.half * -1, board.$.half);
    // Sizes settle at 1, but the last dot grows into a giant, whose area its children share
    // until they are as small as any dot
    let full = d.f32(1);
    if (lone > 0) full = std.max(1, GIANT / std.sqrt(d.f32(will.$.living)));
    dot.size += std.clamp(full - dot.size, STEP * -12, STEP * std.mix(3.2, 24, will.$.alone));
    if (lone > 0) dot.tint = 0;
    else if (homing) dot.tint = std.max(0, dot.tint - STEP * 2.4);
    else dot.tint = std.min(1, dot.tint + STEP * (0.9 + 1.1 * randf.sample()));
    dots.$[i] = Dot(dot);
    // The eyes would rather have a body near the middle
    const wide = dot.position / board.$.half;
    const middling = 1 - 0.6 * std.min(1, std.dot(wide, wide));
    std.atomicMax(tally.$.crowd, (d.u32(std.min(crowd, 400) * awake * middling) << 13) | i);
  });

  /** Splits every living dot in two. */
  const dividing = kernel(({ gid }) => {
    'use gpu';
    const i = gid.x;
    if (i < will.$.parents || i >= will.$.living || i >= DOTS) return;
    randf.seed2(d.vec2f(d.f32(i) * 0.618, will.$.tick));
    const child = Dot(dots.$[i - will.$.parents]);
    const way = randf.onUnitCircle();
    child.position += way * BEAD * 0.6 * child.size;
    child.velocity += way * 0.12;
    child.size *= 0.7;
    dots.$[i] = Dot(child);
  });

  /** Counts the dots in each app's land, and sums the body round the eyes. */
  const counting = kernel(({ gid }) => {
    'use gpu';
    const i = gid.x;
    if (i >= DOTS) return;
    const dot = Dot(dots.$[i]);
    if (dot.state === GONE || dot.state === READ) return;
    let app = dot.home;
    if (dot.state === LOOSE) app = appAt(dot.position);
    std.atomicAdd(tally.$.apps[app], 1);
    const offset = dot.position - eyes.$.position;
    if (
      dot.state === LOOSE &&
      dot.tint + will.$.colony + will.$.reading > 0.6 &&
      std.length(offset) < BODY
    ) {
      std.atomicAdd(tally.$.mass, 1);
      std.atomicAdd(tally.$.x, d.i32(offset.x * FIXED));
      std.atomicAdd(tally.$.y, d.i32(offset.y * FIXED));
    }
  });

  /** The eyes ride the middle of their body, and close to look for another when it falls apart. */
  const looking = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const eye = Eyes(eyes.$);
    const mass = d.f32(std.atomicLoad(tally.$.mass));
    const sum = d.vec2f(d.f32(std.atomicLoad(tally.$.x)), d.f32(std.atomicLoad(tally.$.y)));
    // Shares and speeds below are for a 60th of a second
    const time = will.$.elapsed * 60;
    const grown = std.saturate((mass - 60) / 280);
    let radius = std.mix(std.mix(SMALL, LARGE, grown), LONE, will.$.alone);
    if (will.$.colony > 0) {
      radius = std.mix(LONE, COLONY, std.sqrt(d.f32(will.$.living) / DOTS));
    }
    eye.radius = std.mix(radius, eye.radius, 0.94 ** time);
    const best = std.atomicLoad(tally.$.crowd);
    const most = d.f32(best >>> 13);
    const settled = mass > FEWEST && will.$.homing === 0;
    if (will.$.alone > 0) {
      // The last dot has a face of its own
      const last = Dot(dots.$[0]);
      eye.position = d.vec2f(last.position);
      eye.open = std.select(0, std.min(1, eye.open + 0.16 * time), last.size > GIANT * 0.6);
      eye.velocity = d.vec2f();
    } else if (will.$.colony > 0 || (settled && mass > most * 0.5)) {
      const move = (sum / FIXED / std.max(mass, 1)) * 0.3;
      eye.velocity = std.mix(move, eye.velocity, 0.55 ** time);
      eye.position += eye.velocity * time;
      eye.open = std.min(1, eye.open + 0.04 * time);
    } else {
      eye.open = std.max(0, eye.open - 0.08 * time);
      if (eye.open === 0 && most > WORTHY) {
        eye.position = d.vec2f(dots.$[best & 8191].position);
        eye.velocity = d.vec2f();
      }
    }
    eyes.$ = Eyes(eye);
  });

  const pipelines = {
    living: root.createComputePipeline({ compute: living }),
    dividing: root.createComputePipeline({ compute: dividing }),
    counting: root.createComputePipeline({ compute: counting }),
    looking: root.createComputePipeline({ compute: looking }),
  };
  const run = (pass: TgpuComputePass, pipeline: (typeof pipelines)[keyof typeof pipelines]) => {
    pass.setPipeline(pipeline);
    pass.dispatchWorkgroups(pipeline === pipelines.looking ? 1 : GROUPS);
  };

  return {
    dots: shown,
    fates,
    eyes: eyes.buffer.as('readonly'),
    tally: tally.buffer,
    will,

    setMatrix(matrix: Matrix) {
      const flat = matrix.flat();
      tastes.write(
        Array.from({ length: 7 }, (_, k) =>
          d.vec4f(
            ...([0, 1, 2, 3].map((c) => flat[k * 4 + c] ?? 0) as [number, number, number, number]),
          ),
        ),
      );
    },

    /** Runs `steps` steps, dividing first when `births` says so, then counts. */
    record(frame: Frame, steps: number, births: boolean) {
      if (steps > 0) tally.buffer.clear(frame.encoder);
      const pass = frame.encoder.beginComputePass({ label: 'badge life' });
      if (births) run(pass, pipelines.dividing);
      for (let i = 0; i < steps; i++) {
        cells.sort(pass);
        run(pass, pipelines.living);
      }
      if (steps > 0) {
        run(pass, pipelines.counting);
        run(pass, pipelines.looking);
      }
      pass.end();
    },
  };
}
export type Life = ReturnType<typeof createLife>;
