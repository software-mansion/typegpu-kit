import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Grounds } from './grounds.ts';
import { GRAIN, HALF, paperAt, puffOf, uvOf } from './relief.ts';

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
/** Depth below which a cell counts as damp rather than under water. */
const FILM = 0.0015;

/**
 * Radius of the falling water, and how it pushes and digs in a second. The timer runs fast, so
 * what it brings wells up over `SPREAD`, `FILL` deep a second, rather than in a tower.
 */
const JET = 0.085;
const THRUST = 1.6;
const DIG = 1.1;
const SPREAD = 0.27;
const FILL = 1.9;
/** Depth of the deepest crater. */
const DEEPEST = -0.42;

/** Drain through the thickest bed and per unit of depth, and through bare paper. */
const SEEP = 0.008;
const HEAD = 0.16;
const BYPASS = 0.05;
/** Water a column of dry grounds drinks. */
const THIRST = 0.022;
/** Rate at which the wet front runs through the dry bed, and at which gas leaves it. */
const CREEP = 9;
const DEGAS = 0.24;
/** Cells between the samples that spread the wet front. */
const REACH = 6;

/** The falling water and the clock, for a step. */
export const Pour = d.struct({
  at: d.vec2f,
  /** World units a second that the stream moves over the bed. */
  moving: d.vec2f,
  /** From 0 to 1. */
  flow: d.f32,
  time: d.f32,
  /** Radius inside which the bed is replaced by fresh grounds. */
  fresh: d.f32,
  /** Multiplies how fast the bed drains, from the grind. */
  grind: d.f32,
});

/**
 * Shallow water over a bed of coffee. Water moves between cells through their shared sides, as
 * much out of one as into the next, so none is made or lost. The bed drinks it, swells, cracks,
 * is dug, washed away and dropped again, and lets the water through faster where it is worn.
 */
export function createWater(
  root: TgpuRoot,
  { grounds, size }: { readonly grounds: Grounds; readonly size: number },
) {
  const cell = (2 * HALF) / size;
  const cells = size * size;
  /** Water may cross most of a cell in a tick, and never outruns `FASTEST`. */
  const fastest = Math.min((0.85 * cell) / TICK, FASTEST);

  const texture = () =>
    root.createTexture({ size: [size, size], format: 'rgba16float' }).$usage('storage', 'sampled');
  const reading = (from: ReturnType<typeof texture>) => from.createView(d.texture2d(d.f32));
  const writing = (to: ReturnType<typeof texture>) =>
    to.createView(d.textureStorage2d('rgba16float', 'write-only'));

  /** Ground height and water depth. */
  const level = root.createMutable(d.arrayOf(d.vec2f, cells));
  /** Speed through each cell's right and lower side, and the water that passes there. */
  const sides = root.createMutable(d.arrayOf(d.vec4f, cells));
  /** Share of what a cell would let go that it has, so that it never gives more than its water. */
  const share = root.createMutable(d.arrayOf(d.f32, cells));
  /** The bed's top, what has drained through, wear, and the fines left on the paper. */
  const land = root.createMutable(d.arrayOf(d.vec4f, cells));
  const slumped = root.createMutable(d.arrayOf(d.vec4f, cells));
  /** Ground and water levels as shown, finer than a texture of halves holds them for slopes. */
  const shown = root.createMutable(d.arrayOf(d.vec2f, cells));
  /** Foam, fines in the water, wetness and gas. */
  const matter = texture();
  const carried = texture();
  /** Velocity at the middle of cells, for carrying things. */
  const drift = texture();
  /** What the picture reads: ground, water level, foam and wetness; slopes; and the bed's past. */
  const shape = texture();
  const slope = texture();
  const past = texture();

  const matterIn = reading(matter);
  const matterOut = writing(matter);
  const carriedIn = reading(carried);
  const carriedOut = writing(carried);
  const driftIn = reading(drift);
  const driftOut = writing(drift);
  const shapeIn = reading(shape);
  const shapeOut = writing(shape);
  const slopeIn = reading(slope);
  const slopeOut = writing(slope);
  const pastIn = reading(past);
  const pastOut = writing(past);
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const pour = root.createUniform(Pour, {
    at: d.vec2f(),
    moving: d.vec2f(),
    flow: 0,
    time: 0,
    fresh: 0,
    grind: 1,
  });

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

  /** Ground height for a bed whose top, wetness roundabout and gas are given. */
  const groundOf = (place: d.v2f, top: number, swollen: number, gas: number) => {
    'use gpu';
    const uv = uvOf(place);
    const lie = grounds.lieAt(uv);
    const puff = puffOf(swollen, gas, place);
    // The crust splits as it rises, and heaves while gas pushes through it
    const split = lie.y * std.min(puff * 0.42, 0.055);
    const heave = std.sin(pour.$.time * 3.1 + lie.w * 40) * puff * 0.05;
    const grain = (grounds.grainAt(uv).x - 0.4) * GRAIN;
    return std.max(paperAt(place), top + puff - split + heave + grain);
  };

  const lay = kernel((gid) => {
    'use gpu';
    const place = placeOf(gid);
    const at = indexOf(gid.x, gid.y);
    const top = grounds.lieAt(uvOf(place)).x;
    land.$[at] = d.vec4f(top, 0, 0, 0);
    level.$[at] = d.vec2f(groundOf(place, top, d.f32(0), d.f32(1)), 0);
    sides.$[at] = d.vec4f();
    std.textureStore(matterOut.$, gid.xy, d.vec4f(0, 0, 0, 1));
  });

  const speedAt = (x: number, y: number) => {
    'use gpu';
    const here = sides.$[indexOf(x, y)];
    return d.vec2f(
      (here.x + sides.$[indexOf(d.i32(x) - 1, d.i32(y))].x) * 0.5,
      (here.y + sides.$[indexOf(d.i32(x), d.i32(y) - 1)].y) * 0.5,
    );
  };

  /** Publishes the velocity at the middle of each cell. */
  const measure = kernel((gid) => {
    'use gpu';
    const speed = speedAt(gid.x, gid.y);
    const depth = level.$[indexOf(gid.x, gid.y)].y;
    std.textureStore(driftOut.$, gid.xy, d.vec4f(speed, depth, 0));
  });

  const driftAt = (uv: d.v2f) => {
    'use gpu';
    return std.textureSampleLevel(driftIn.$, smooth.$, uv, 0);
  };

  /** Lets the water carry its own speed along, which makes eddies, and adds the stream's push. */
  const swirl = kernel((gid) => {
    'use gpu';
    const at = indexOf(gid.x, gid.y);
    const place = placeOf(gid);
    const right = uvOf(place + d.vec2f(cell / 2, 0));
    const below = uvOf(place + d.vec2f(0, cell / 2));
    const hereX = driftAt(right).xy;
    const hereY = driftAt(below).xy;
    const back = STEP / (2 * HALF);
    // Adds only the change, so that standing eddies are not blurred away
    let push = d.vec2f(
      driftAt(right - hereX * back).x - hereX.x,
      driftAt(below - hereY * back).y - hereY.y,
    );
    const off = place - pour.$.at;
    const near = std.exp(-std.dot(off, off) / (JET * JET * 2)) * pour.$.flow;
    const away = off / (std.length(off) + 0.01);
    push += (away * THRUST + pour.$.moving * 2.2) * (near * STEP);
    const old = sides.$[at];
    // A little of the smoothed speed damps what the cells can't resolve
    push += (d.vec2f(hereX.x, hereY.y) - old.xy) * 0.12;
    const speed = std.clamp(old.xy + push, d.vec2f(-fastest), d.vec2f(fastest));
    sides.$[at] = d.vec4f(speed, old.zw);
  });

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

  /** Moves foam and fines with the water, runs the wet front and lets steep grounds slump. */
  const carry = kernel((gid) => {
    'use gpu';
    const at = indexOf(gid.x, gid.y);
    const place = placeOf(gid);
    const uv = uvOf(place);
    const speed = std.textureLoad(driftIn.$, d.vec2i(gid.xy), 0).xy;
    const from = uv - speed * (STEP / (2 * HALF));
    const moved = std.textureSampleLevel(matterIn.$, smooth.$, from, 0);
    const here = std.textureLoad(matterIn.$, d.vec2i(gid.xy), 0);

    // The ring of samples turns from step to step, so that the front runs round, not square
    const turn = pour.$.time * 97;
    let around = d.f32(0);
    for (const k of tgpu.unroll(std.range(6))) {
      const angle = turn + (k * Math.PI) / 3;
      const way = d.vec2f(std.cos(angle), std.sin(angle)) * (d.f32(REACH) / size);
      around += std.textureSampleLevel(matterIn.$, smooth.$, uv + way, 0).z;
    }
    const wet = std.mix(here.z, around / 6, 0.35);
    std.textureStore(carriedOut.$, gid.xy, d.vec4f(moved.xy, wet, here.w));

    const old = d.vec4f(land.$[at]);
    const x = d.i32(gid.x);
    const y = d.i32(gid.y);
    // Grounds steeper than they can stand slide to the next cell
    const stand = cell * std.mix(1.15, 0.75, here.z);
    let slid = d.f32(0);
    for (const way of tgpu.unroll([d.vec2i(1, 0), d.vec2i(-1, 0), d.vec2i(0, 1), d.vec2i(0, -1)])) {
      const drop = land.$[indexOf(x + way.x, y + way.y)].x - old.x;
      slid += std.sign(drop) * std.max(0, std.abs(drop) - stand) * 0.2 + drop * 0.006;
    }
    slumped.$[at] = d.vec4f(old.x + slid, old.yzw);
  });

  /** What happens within a cell: pouring, drinking, swelling, digging, draining and foaming. */
  const settle = kernel((gid) => {
    'use gpu';
    const at = indexOf(gid.x, gid.y);
    const place = placeOf(gid);
    const old = d.vec4f(slumped.$[at]);
    const mixed = std.textureLoad(carriedIn.$, d.vec2i(gid.xy), 0);
    const speed = std.length(std.textureLoad(driftIn.$, d.vec2i(gid.xy), 0).xy);
    const lie = grounds.lieAt(uvOf(place));
    const paper = paperAt(place);
    let top = old.x;
    let through = old.y;
    let worn = old.z;
    let stain = old.w;
    let foam = mixed.x;
    let fines = mixed.y;
    let wet = mixed.z;
    let gas = mixed.w;
    let depth = level.$[at].y;
    const bed = std.smoothstep(0, 0.03, top - paper);

    // The bed swells behind the wet front in a slope that grounds can lie on, not in a cliff
    let swollen = wet;
    for (const k of tgpu.unroll(std.range(6))) {
      const angle = (k * Math.PI) / 3 + lie.w;
      const way = d.vec2f(std.cos(angle), std.sin(angle)) / (2 * HALF);
      swollen += std.textureSampleLevel(carriedIn.$, smooth.$, uvOf(place) + way * 0.075, 0).z;
      swollen += std.textureSampleLevel(carriedIn.$, smooth.$, uvOf(place) - way * 0.17, 0).z;
    }
    swollen /= 13;

    // The stream
    const off = place - pour.$.at;
    const ring = std.dot(off, off) / (JET * JET);
    const jet = std.exp(-ring) * pour.$.flow;
    depth += std.exp(-std.dot(off, off) / (SPREAD * SPREAD)) * (pour.$.flow * FILL * STEP);
    const cushion = 1 / (1 + depth * 7);
    const reach = std.dot(off, off) / (JET * JET * 3);
    const crater = (1 - reach) * std.exp(-reach) * pour.$.flow;
    const room = std.smoothstep(DEEPEST, DEEPEST + 0.25, top);
    top -= crater * DIG * STEP * cushion * room * bed * 0.4;
    // It froths in a ring where it plunges, and keeps the middle clear
    const plunge = std.dot(off, off) / (JET * JET * 5);
    foam +=
      plunge * std.exp(-plunge) * pour.$.flow * STEP * 5.5 * std.smoothstep(0.02, 0.12, depth);
    foam *= 1 - STEP * 6 * std.exp(-plunge * 1.6) * pour.$.flow;
    fines += jet * STEP * 4 * bed;
    worn += jet * STEP * 0.8 * bed;

    // The wet front, which paper draws up more slowly
    const under = depth > FILM;
    const dry = wet;
    if (under) wet += STEP * 9 * (1 - wet);
    const rush = CREEP * (0.2 + lie.z) * bed;
    wet = std.saturate(wet + STEP * std.max(0, wet - 0.02) * (1 - wet) * rush);
    if (bed < 0.5 && !under) wet *= 1 - STEP * 0.12;
    depth = std.max(0, depth - std.max(0, wet - dry) * THIRST * bed);

    // Gas leaves wet grounds as bubbles, which water keeps as foam
    const lost = gas * wet * DEGAS * STEP * bed;
    gas -= lost;
    if (under) foam += lost * 0.55 * (0.25 + lie.y * 1.5);

    // Running water picks grounds up, and slow water drops them
    const pick = std.min(0.0012, std.max(0, speed - 0.1) * 0.16 * STEP) * bed * wet;
    if (under) {
      top -= pick;
      fines += pick * 26;
      worn += pick * 1.3;
    }
    const drop = fines * STEP * 0.32 * std.saturate(1 - speed * 6);
    fines -= drop;
    top += drop * 0.012 * bed;
    stain += drop * 0.9 * (1 - bed);
    if (!under) {
      stain += (fines * 0.9 + foam * 0.12) * (1 - bed) * STEP * 10;
      fines *= 1 - STEP * 10;
      foam *= 1 - STEP * 1.1;
    }
    foam = std.clamp(foam * (1 - STEP * (0.15 + 0.2 * std.smoothstep(0.06, 0.3, depth))), 0, 1.2);
    worn = std.saturate(worn * (1 - STEP * 0.05));

    // The drain: thin and worn places let the most through
    const thick = std.max(0.12, top - paper);
    const pace = (SEEP + depth * HEAD) * (0.5 + 0.35 / thick) * (1 + worn * 4) * pour.$.grind;
    const sunk = std.min(depth, STEP * std.mix(BYPASS * depth * 6, pace, bed));
    depth -= sunk;
    through += sunk * bed;

    // A fresh dose falls in from the middle outwards
    const renewed = std.smoothstep(0.02, -0.12, std.length(place) - pour.$.fresh + lie.z * 0.1);
    const keep = 1 - renewed * 0.14;
    top = std.mix(lie.x, top, keep);
    through *= keep;
    worn *= keep;
    stain *= keep;
    foam *= keep;
    fines *= keep;
    wet *= keep;
    depth *= keep;
    gas = std.mix(1, gas, keep);

    land.$[at] = d.vec4f(top, through, worn, std.min(stain, 1.5));
    level.$[at] = d.vec2f(groundOf(place, top, swollen, gas), depth);
    std.textureStore(matterOut.$, gid.xy, d.vec4f(foam, std.min(fines, 1.5), wet, gas));
  });

  /** Water level of a cell, or none (0 in y) where it is damp at most. */
  const waterOf = (x: number, y: number) => {
    'use gpu';
    const here = level.$[indexOf(x, y)];
    return std.select(d.vec2f(), d.vec2f(here.x + here.y, 1), here.y > FILM);
  };

  /**
   * Writes the picture's textures. A dry cell beside water takes the water's level, below its
   * own ground, so that the shoreline runs between cells instead of along them.
   */
  const show = kernel((gid) => {
    'use gpu';
    const x = d.i32(gid.x);
    const y = d.i32(gid.y);
    const at = indexOf(x, y);
    const here = d.vec2f(level.$[at]);
    let sum = d.vec2f();
    for (let j = -2; j <= 2; j++) {
      for (let i = -2; i <= 2; i++) {
        sum += waterOf(x + i, y + j);
      }
    }
    const mean = sum.x / std.max(sum.y, 1);
    let water = here.x - 0.02;
    if (here.y > FILM) {
      water = std.mix(here.x + here.y, mean, std.mix(0.35, 1, std.saturate(here.y * 20)));
    } else if (sum.y > 0) {
      water = std.min(mean, here.x - 0.0005);
    }
    const mixed = std.textureLoad(matterIn.$, gid.xy, 0);
    const ground = land.$[at];
    shown.$[at] = d.vec2f(here.x, water);
    std.textureStore(shapeOut.$, gid.xy, d.vec4f(here.x, water, mixed.x, mixed.z));
    std.textureStore(pastOut.$, gid.xy, d.vec4f(ground.w, ground.z, mixed.y, ground.y));
  });

  const slopes = kernel((gid) => {
    'use gpu';
    const x = d.i32(gid.x);
    const y = d.i32(gid.y);
    const across = (shown.$[indexOf(x + 1, y)] - shown.$[indexOf(x - 1, y)]) / (2 * cell);
    const down = (shown.$[indexOf(x, y + 1)] - shown.$[indexOf(x, y - 1)]) / (2 * cell);
    std.textureStore(slopeOut.$, gid.xy, d.vec4f(across.x, down.x, across.y, down.y));
  });

  const groups = Math.ceil(size / WORKGROUP);
  const run = (pass: TgpuComputePass, pipeline: typeof fill) =>
    pipeline.with(pass).dispatchWorkgroups(groups, groups);
  const sampled = (view: typeof shapeIn) => (uv: d.v2f) => {
    'use gpu';
    return std.textureSampleLevel(view.$, smooth.$, uv, 0);
  };

  return {
    size,
    pour,
    /** Ground height, water level, foam and wetness at texture coordinates. */
    shapeAt: sampled(shapeIn),
    /** Slopes along x and z of the ground, then of the water. */
    slopeAt: sampled(slopeIn),
    /** Fines on the paper, wear, fines in the water, and what has drained through. */
    pastAt: sampled(pastIn),
    /** Velocity in world units a second, and depth. */
    driftAt,

    /** Lays fresh, dry grounds. */
    lay(pass: TgpuComputePass) {
      run(pass, lay);
    },

    step(pass: TgpuComputePass) {
      run(pass, measure);
      run(pass, swirl);
      run(pass, carry);
      run(pass, settle);
      for (let k = 0; k < SUBSTEPS; k++) {
        run(pass, push);
        run(pass, ration);
        run(pass, fill);
      }
    },

    /** Writes what the picture reads, once a frame. */
    prepare(pass: TgpuComputePass) {
      run(pass, show);
      run(pass, slopes);
    },
  };
}

export type Water = ReturnType<typeof createWater>;
