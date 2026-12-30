// Shallow water on the page. Staggered fluxes between neighbouring cells follow the local inertial
// form of the shallow water equations, and are scaled so that no cell gives more than it holds,
// which keeps every drop and never leaves a depth below zero. A dry cell holds the water back
// until it stands high enough, and a wet one lets it pass: that is why it bulges over a rim,
// breaks through at one place and runs in rivulets

import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { roundedBox, type Relief } from './relief.ts';
import { CELLS, GRID, type SheetState } from './sheet.ts';

/** Seconds a step takes. */
export const STEP = 1 / 480;
const GROUP = 16;
const GRAVITY = 3.4;
/** Drag of the page on a thin film and on a deep, quick flow. */
const VISCOUS = 1.2e-5;
const ROUGH = 0.03;
/** How much a shallow flow takes on the speed of what flows beside it, each step. */
const SHEAR = 0.25;
/** Largest square of cells a wave may cross in a step. A staggered grid is stable below a half. */
const FASTEST = 0.36;
/** Depth under which a cell counts as dry, in units. */
export const FILM = 0.0006;
/** Share of a spot's surroundings that is wet where water ends. */
const EDGE = 0.36;
/** Springs and drains at once. */
export const SPOTS = 6;

/**
 * Where water comes from or goes: `rate` is height a second at the middle of a spot `radius`
 * wide, and `push` how hard it presses the surface down.
 */
export const Spot = d.struct({ at: d.vec2f, radius: d.f32, rate: d.f32, push: d.size(16, d.f32) });

/** What the water does this frame besides flow. */
export const Weather = d.struct({
  spots: d.arrayOf(Spot, SPOTS),
  /** The finger's ridge: where it goes from and to, how wide and how high. */
  strokeFrom: d.vec2f,
  strokeTo: d.vec2f,
  ridge: d.f32,
  width: d.f32,
  /** Height water must stand above a dry cell before it wets it. */
  tension: d.f32,
  /** The field's middle and half size, and how high the lid's walls stand on its rim. */
  field: d.vec4f,
  wall: d.f32,
  /** How far the gate in the rim is open, from 0 to 1, and where, by x. */
  gate: d.f32,
  gateAt: d.f32,
  /** Height a second that dries off everywhere. */
  dry: d.f32,
  /** The drain's middle and how hard it whirls. */
  whirl: d.vec3f,
  /** Seconds this frame. */
  span: d.f32,
  /** Level to fill the field to, over the page at its foot. Below -0.5 leaves it. */
  fill: d.f32,
  /** Height a second that wells up everywhere in the field. */
  swell: d.f32,
});

export function createWater(root: TgpuRoot, options: { sheet: SheetState; relief: Relief }) {
  const { sheet, relief } = options;
  const field = () => root.createMutable(d.arrayOf(d.f32, CELLS));
  /** Ground height with the page's lean in it. */
  const bed = field();
  const depth = field();
  /** Flux to the right and down, in square units a second. */
  const flux = root.createMutable(d.arrayOf(d.vec2f, CELLS));
  /** The fluxes of the next step, before they are rationed. */
  const fresh = root.createMutable(d.arrayOf(d.vec2f, CELLS));
  /** The share of what a cell would give that it has. */
  const share = field();
  /** How high water must stand to enter a cell while it is dry. */
  const hold = field();
  const ridge = field();
  /** How wet the page is, and the line water left as it dried. */
  const mark = root.createMutable(d.arrayOf(d.vec2f, CELLS));
  /** How far the surface sags under its level near an edge it clings to. */
  const sag = [field(), field()] as const;
  const weather = root.createUniform(Weather);

  const sheetU = sheet.uniform;
  const at = sheet.index;
  const outside = (cell: d.v3u) => {
    'use gpu';
    return d.i32(cell.x) >= sheetU.$.cells.x || d.i32(cell.y) >= sheetU.$.cells.y;
  };
  const middleOf = (cell: d.v2i) => {
    'use gpu';
    return (d.vec2f(cell) + 0.5) * sheetU.$.cell;
  };
  /** Height the page's lean adds at a spot. */
  const leanAt = (p: d.v2f) => {
    'use gpu';
    return std.dot(p - sheetU.$.size * 0.5, sheetU.$.lean);
  };
  const kernel = tgpu.computeFn({
    workgroupSize: [GROUP, GROUP],
    in: { gid: d.builtin.globalInvocationId },
  });

  /** Distance to the middle line of the field's rim, and how far along it the gate lies. */
  const wallAt = (p: d.v2f) => {
    'use gpu';
    const q = std.abs(p - weather.$.field.xy) - weather.$.field.zw - 0.009;
    const away = std.abs(std.max(q.x, q.y));
    return std.step(away, 0.006);
  };

  /** The rim and a little more, where the gate cuts through it. */
  const wallNear = (p: d.v2f) => {
    'use gpu';
    const q = std.abs(p - weather.$.field.xy) - weather.$.field.zw - 0.009;
    return std.smoothstep(0.022, 0.014, std.abs(std.max(q.x, q.y)));
  };

  /** Shapes the ground, springs, drains and drying, once a frame. */
  const shape = kernel(({ gid }) => {
    'use gpu';
    if (outside(gid)) return;
    const cell = d.vec2i(gid.xy);
    const i = at(cell);
    const p = middleOf(cell);
    const now = weather.$;

    // The finger's ridge, which melts back into the page
    const stroke = now.strokeTo - now.strokeFrom;
    const along = std.saturate(
      std.dot(p - now.strokeFrom, stroke) / std.max(std.dot(stroke, stroke), 1e-9),
    );
    const away = std.distance(p, now.strokeFrom + stroke * along) / now.width;
    const raised = now.ridge * std.exp(-away * away * away * away);
    const kept = ridge.$[i] * std.exp(-now.span * 0.45);
    ridge.$[i] = std.max(kept, std.min(raised, kept + now.span * 0.7));

    let ground = relief.at(p).x + ridge.$[i];
    const wall = wallAt(p);
    ground += wall * now.wall;
    const gate = (p.x - now.gateAt) / 0.035;
    const foot = std.step(now.field.y, p.y);
    ground -=
      wallNear(p) * foot * now.gate * (now.wall + 0.014) * std.exp(-gate * gate * gate * gate);
    const rim = std.any(std.lt(cell, d.vec2i(1))) || std.any(std.ge(cell, sheetU.$.cells - 1));
    if (rim) ground = -0.2;
    bed.$[i] = ground + leanAt(p);

    let deep = depth.$[i];
    let pressed = d.f32(0);
    for (let k = 0; k < SPOTS; k++) {
      const spot = Spot(now.spots[k]!);
      const far = std.distance(p, spot.at) / spot.radius;
      const near = std.exp(-far * far);
      // A drain takes no more than there is
      deep = std.max(deep + spot.rate * near * now.span, 0);
      pressed += spot.push * near * (1 - far * far);
    }
    if (deep > FILM * 4) deep = std.max(deep + std.clamp(pressed, -deep * 0.4, 0.02), 0);
    // Drying is quickest where little is left
    if (deep < 0.0035) deep = std.max(deep - now.dry * now.span, 0);
    const q = std.abs(p - now.field.xy) - now.field.zw;
    if (std.max(q.x, q.y) < 0) deep = std.max(deep + now.swell * now.span, 0);
    if (now.fill > -0.5) {
      const low = leanAt(d.vec2f(p.x, now.field.y + now.field.w));
      deep = 0;
      if (roundedBox(p - now.field.xy, now.field.zw, 0.04) < 0.013) {
        deep = std.max(now.fill + low - bed.$[i]!, 0);
      }
    }
    if (rim) deep = 0;
    depth.$[i] = deep;

    const wet = std.select(d.f32(0), 1, deep > FILM);
    const was = d.vec2f(mark.$[i]);
    const damp = std.max(wet, was.x - now.span * 0.09);
    // A line stays where the water's edge stood
    let shore = d.f32(0);
    if (wet > 0) {
      if (depth.$[at(cell + d.vec2i(2, 0))]! < FILM) shore = 1;
      if (depth.$[at(cell - d.vec2i(2, 0))]! < FILM) shore = 1;
      if (depth.$[at(cell + d.vec2i(0, 2))]! < FILM) shore = 1;
      if (depth.$[at(cell - d.vec2i(0, 2))]! < FILM) shore = 1;
    }
    const line = std.saturate(was.y + now.span * (shore * 0.35 - 0.022));
    mark.$[i] = d.vec2f(damp, line);

    const grain = perlin2d.sample(p * 6.5) + 0.5 * perlin2d.sample(p * 23);
    // Surface tension rounds a front: a gap fills early, and a point waits
    let wets = d.f32(0);
    for (let k = 0; k < 8; k++) {
      const angle = (d.f32(k) / 8) * Math.PI * 2;
      const way = d.vec2i(std.round(d.vec2f(std.cos(angle), std.sin(angle)) * 4));
      const near = std.clamp(cell + way, d.vec2i(0), sheetU.$.cells - 1);
      wets += std.step(FILM, depth.$[at(near)]!);
    }
    const round = std.mix(1.7, 0.35, std.smoothstep(1, 6, wets));
    // Water clings to the rim's edge, least where the rim dips
    const brink = std.saturate(
      1 - std.abs(roundedBox(p - now.field.xy, now.field.zw, 0.04) - 0.02) / 0.012,
    );
    const slack = std.step(now.field.y, p.y) * relief.dipAt(p.x);
    const cling = 1 + std.saturate(brink * 3) * (1.5 - 1.35 * slack - 0.35 * grain);
    hold.$[i] =
      now.tension * std.max(1 + 1.1 * grain, 0.3) * round * cling * std.mix(1, 0.07, damp);
  });

  /** Speeds every flux up or down by the slope of the surface across it. */
  const push = kernel(({ gid }) => {
    'use gpu';
    if (outside(gid)) return;
    const cell = d.vec2i(gid.xy);
    const i = at(cell);
    const last = sheetU.$.cells - 1;
    const here = depth.$[i];
    const ground = bed.$[i];
    const p = middleOf(cell);
    const width = sheetU.$.cells.x;
    const old = d.vec2f(flux.$[i]);
    // Neighbouring flows drag on each other, shallow ones the most
    const around =
      (flux.$[std.max(i - 1, 0)]! +
        flux.$[i + 1]! +
        flux.$[std.max(i - width, 0)]! +
        flux.$[std.min(i + width, CELLS - 1)]!) *
      0.25;
    const eased = std.mix(
      old,
      around,
      std.mix(SHEAR, SHEAR * 0.1, std.smoothstep(0.004, 0.03, here)),
    );
    let next = d.vec2f(0);

    const swirl = p - weather.$.whirl.xy;
    const pull = weather.$.whirl.z * std.exp(-std.dot(swirl, swirl) / 0.0028);

    for (let axis = 0; axis < 2; axis++) {
      const step = std.select(d.vec2i(0, 1), d.vec2i(1, 0), axis === 0);
      if ((axis === 0 && cell.x >= last.x) || (axis === 1 && cell.y >= last.y)) continue;
      const j = at(cell + step);
      const there = depth.$[j];
      if (here + there <= 0) continue;
      const mine = ground + here;
      const theirs = bed.$[j] + there;
      const deep = std.max(mine, theirs) - std.max(ground, bed.$[j]);
      if (deep <= 1e-5) continue;
      // A dry cell keeps the water out until it stands high enough
      const ahead = std.select(here, there, mine > theirs);
      const needs = std.select(hold.$[i], hold.$[j], mine > theirs);
      if (ahead < FILM && deep < needs) continue;

      let q = std.select(eased.y, eased.x, axis === 0);
      // Waves on very deep water would outrun the grid, so they go no faster than it can follow
      const pace = sheetU.$.cell / STEP;
      const heft = std.min(GRAVITY * deep, FASTEST * pace * pace);
      q -= (heft * (theirs - mine) * STEP) / sheetU.$.cell;
      q += std.select(swirl.x, -swirl.y, axis === 0) * pull * deep * STEP;
      q /= 1 + (STEP * (VISCOUS + ROUGH * std.abs(q))) / (deep * deep);
      if (axis === 0) {
        next.x = q;
      } else {
        next.y = q;
      }
    }
    fresh.$[i] = d.vec2f(next);
  });

  /** The four fluxes of a cell: out to the right and down, and in from the left and above. */
  const fluxes = (cell: d.v2i) => {
    'use gpu';
    const i = at(cell);
    const own = fresh.$[i]!;
    const left = std.select(d.f32(0), fresh.$[std.max(i - 1, 0)]!.x, cell.x > 0);
    const above = std.select(d.f32(0), fresh.$[std.max(i - sheetU.$.cells.x, 0)]!.y, cell.y > 0);
    return d.vec4f(own, left, above);
  };

  const ration = kernel(({ gid }) => {
    'use gpu';
    if (outside(gid)) return;
    const cell = d.vec2i(gid.xy);
    const q = fluxes(cell);
    const out = std.max(q.x, 0) + std.max(q.y, 0) + std.max(-q.z, 0) + std.max(-q.w, 0);
    const i = at(cell);
    const gives = (out * STEP) / sheetU.$.cell;
    share.$[i] = std.select(d.f32(1), std.min(1, depth.$[i]! / std.max(gives, 1e-12)), gives > 0);
  });

  const move = kernel(({ gid }) => {
    'use gpu';
    if (outside(gid)) return;
    const cell = d.vec2i(gid.xy);
    const i = at(cell);
    const last = sheetU.$.cells - 1;
    const width = sheetU.$.cells.x;
    const q = fluxes(cell);
    const mine = share.$[i]!;
    // Each flux by the share of the cell it leaves. The outermost cells let nothing past them
    const right = q.x * std.select(share.$[i + 1]!, mine, q.x > 0);
    const down = q.y * std.select(share.$[std.min(i + width, CELLS - 1)]!, mine, q.y > 0);
    const left = q.z * std.select(mine, share.$[std.max(i - 1, 0)]!, q.z > 0);
    const above = q.w * std.select(mine, share.$[std.max(i - width, 0)]!, q.w > 0);
    flux.$[i] = d.vec2f(right, down);
    let deep = std.max(depth.$[i]! + ((left + above - right - down) * STEP) / sheetU.$.cell, 0);
    // The outermost cells hang over the page's edge
    if (std.any(std.eq(cell, d.vec2i(0))) || std.any(std.eq(cell, last))) deep = 0;
    depth.$[i] = deep;
  });

  /**
   * The rounded edge that surface tension gives water: a screened Poisson solve for how far it
   * sags, held at dry edges, a few steps a frame.
   */
  const sagging = (from: 0 | 1) =>
    kernel(({ gid }) => {
      'use gpu';
      if (outside(gid)) return;
      const cell = d.vec2i(gid.xy);
      const i = at(cell);
      const deep = depth.$[i];
      if (deep <= FILM) {
        sag[(1 - from) as 0 | 1].$[i] = 0;
        return;
      }
      const level = bed.$[i] + deep;
      const own = sag[from].$[i];
      const top = sheetU.$.cells - 1;
      const reach = 1.6 + std.min(deep, 0.05) * 190;
      const stiff = 1 / (reach * reach);
      let sum = d.f32(0);
      for (let k = 0; k < 4; k++) {
        const way = std.select(d.vec2i(0, k * 2 - 5), d.vec2i(k * 2 - 1, 0), k < 2);
        const j = at(std.clamp(cell + way, d.vec2i(0), top));
        if (depth.$[j]! > FILM) {
          sum += sag[from].$[j]!;
        } else if (bed.$[j]! < level) {
          sum += level - bed.$[j]!;
        } else {
          // Water climbs a little up a wall
          sum += own - 0.0006;
        }
      }
      sag[(1 - from) as 0 | 1].$[i] = std.clamp(sum / (4 + stiff * 4), -0.002, deep * 0.98);
    });

  const texture = () =>
    root.createTexture({ size: [GRID, GRID], format: 'rgba16float' }).$usage('storage', 'sampled');
  /** Surface height, its slope along x and y, and the depth. */
  const skin = texture();
  /** Velocity, the ridge's height and how wet and marked the page is, packed as 2 and 2. */
  const flow = texture();
  const marks = texture();
  const surface = root.createMutable(d.arrayOf(d.f32, CELLS));

  /** Surface height without the lean, reaching under the ground next to the water. */
  const level = kernel(({ gid }) => {
    'use gpu';
    if (outside(gid)) return;
    const cell = d.vec2i(gid.xy);
    const i = at(cell);
    const top = sheetU.$.cells - 1;
    const lean = leanAt(middleOf(cell));
    // Over the page's edge the water curls down out of sight
    if (std.any(std.lt(cell, d.vec2i(2))) || std.any(std.gt(cell, top - 2))) {
      surface.$[i] = -0.03;
      return;
    }
    const ground = bed.$[i];
    const wet = depth.$[i] > FILM;
    const own = std.select(ground, ground + depth.$[i] - sag[0].$[i], wet);
    // The finest ripples are the grid's own, so near levels are averaged, and an edge follows how
    // much of what lies around it is wet, which hides the cells' corners
    let total = d.f32(0);
    let weight = d.f32(0);
    let cover = d.f32(0);
    let all = d.f32(0);
    for (let y = -2; y <= 2; y++) {
      for (let x = -2; x <= 2; x++) {
        const j = at(cell + d.vec2i(x, y));
        const counts = std.exp(-d.f32(x * x + y * y) * 0.28);
        all += counts;
        if (depth.$[j]! > FILM) {
          cover += counts;
          const other = bed.$[j]! + depth.$[j]! - sag[0].$[j]!;
          if (wet && std.abs(other - own) > 0.004) continue;
          total += other * counts;
          weight += counts;
        } else if (bed.$[j]! > own + 0.001) {
          cover += counts;
        }
      }
    }
    if (weight <= 0) {
      surface.$[i] = ground - 0.0015 - lean;
      return;
    }
    const near = total / weight;
    // Against a wall the level goes on into it
    if (!wet && near < ground) {
      surface.$[i] = near - lean;
      return;
    }
    const part = cover / all;
    surface.$[i] = std.min(near, ground + ((part - EDGE) * 0.012) / (1.001 - part)) - lean;
  });

  const skinStore = skin.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const flowStore = flow.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const marksStore = marks.createView(d.textureStorage2d('rgba16float', 'write-only'));

  const show = kernel(({ gid }) => {
    'use gpu';
    if (outside(gid)) return;
    const cell = d.vec2i(gid.xy);
    const i = at(cell);
    const top = sheetU.$.cells - 1;
    const right = at(d.vec2i(std.min(cell.x + 1, top.x), cell.y));
    const left = at(d.vec2i(std.max(cell.x - 1, 0), cell.y));
    const down = at(d.vec2i(cell.x, std.min(cell.y + 1, top.y)));
    const up = at(d.vec2i(cell.x, std.max(cell.y - 1, 0)));
    const across = surface.$[right]! - surface.$[left]!;
    const along = surface.$[down]! - surface.$[up]!;
    const slope = d.vec2f(across, along) / (2 * sheetU.$.cell);
    std.textureStore(skinStore.$, cell, d.vec4f(surface.$[i], slope, depth.$[i]));

    const q = fluxes(cell);
    const speed = ((q.xy + q.zw) * 0.5) / std.max(depth.$[i], 0.0015);
    std.textureStore(flowStore.$, cell, d.vec4f(speed, 0, 0));
    std.textureStore(marksStore.$, cell, d.vec4f(mark.$[i], ridge.$[i], 1));
  });

  const shaping = root.createComputePipeline({ compute: shape });
  const pushing = root.createComputePipeline({ compute: push });
  const rationing = root.createComputePipeline({ compute: ration });
  const moving = root.createComputePipeline({ compute: move });
  const sagsTo1 = root.createComputePipeline({ compute: sagging(0) });
  const sagsTo0 = root.createComputePipeline({ compute: sagging(1) });
  const levelling = root.createComputePipeline({ compute: level });
  const showing = root.createComputePipeline({ compute: show });

  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const views = [skin, flow, marks].map((t) => t.createView(d.texture2d(d.f32)));
  const [skinView, flowView, marksView] = views as [
    (typeof views)[0],
    (typeof views)[0],
    (typeof views)[0],
  ];
  const sample = {
    /** Surface height, its slope along x and y, and the depth, in units. */
    skin: (p: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(skinView.$, smooth.$, sheet.uv(p), 0);
    },
    /** Velocity in units a second. */
    flow: (p: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(flowView.$, smooth.$, sheet.uv(p), 0).xy;
    },
    /** How wet the page is, the line water left, and the finger's ridge in units. */
    marks: (p: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(marksView.$, smooth.$, sheet.uv(p), 0).xyz;
    },
  };

  const run = (pass: TgpuComputePass, pipeline: typeof shaping) => {
    const [x, y] = sheet.value.cells;
    pass.setPipeline(pipeline);
    pass.dispatchWorkgroups(Math.ceil(x / GROUP), Math.ceil(y / GROUP));
  };

  return {
    ...sample,
    weather,
    /** Runs a frame of `steps` steps. */
    step(pass: TgpuComputePass, steps: number) {
      if (steps > 0) run(pass, shaping);
      for (let i = 0; i < steps; i++) {
        run(pass, pushing);
        run(pass, rationing);
        run(pass, moving);
      }
      for (let i = 0; i < 4; i++) {
        run(pass, sagsTo1);
        run(pass, sagsTo0);
      }
      run(pass, levelling);
      run(pass, showing);
    },
    clear() {
      for (const buffer of [depth, flux, fresh, share, ridge, mark, ...sag]) buffer.buffer.clear();
    },
  };
}

export type Water = ReturnType<typeof createWater>;
