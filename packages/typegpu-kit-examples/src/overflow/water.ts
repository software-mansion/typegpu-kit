// Shallow water on the page. Staggered fluxes between neighbouring cells follow the local inertial
// form of the shallow water equations, and are scaled so that no cell gives more than it holds,
// which keeps every drop and never leaves a depth below zero. A dry cell holds the water back
// until it stands high enough, and a wet one lets it pass: that is why it bulges over a rim,
// breaks through at one place and runs in rivulets

import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuCommandEncoder, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { roundedBox, type Relief } from './relief.ts';
import { CELLS, kernel, type SheetState } from './sheet.ts';
import { createSurface, FILM, fluxesOf } from './surface.ts';

/** Seconds a step takes. */
export const STEP = 1 / 480;
const GRAVITY = 3.4;
/** Drag of the page on a thin film and on a deep, quick flow. */
const VISCOUS = 1.2e-5;
const ROUGH = 0.03;
/** How much a shallow flow takes on the speed of what flows beside it, each step. */
const SHEAR = 0.45;
/** Largest square of cells a wave may cross in a step. A staggered grid is stable below a half. */
const FASTEST = 0.36;
/** Height of the ridge a finger raises. */
export const RIDGE = 0.034;
/** Springs and drains at once. */
export const SPOTS = 6;

/**
 * Where water comes from or goes: `rate` is height a second at the middle of a spot `radius`
 * wide, and `push` how hard it presses the surface down.
 */
export const Spot = d.struct({ at: d.vec2f, radius: d.f32, rate: d.f32, push: d.size(16, d.f32) });

/** A spring of `volume` a second, or a drain below 0. */
export const springOf = (
  at: readonly [number, number],
  radius: number,
  volume: number,
  push: number,
) => ({ at: d.vec2f(...at), radius, rate: volume / (Math.PI * radius * radius), push });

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
  /** How much harder it clings, but for a lobe at each dip of the rim, which hangs out so far. */
  grip: d.f32,
  hang: d.f32,
  /** The field's middle and half size, and how high the lid's walls stand on its rim. */
  field: d.vec4f,
  wall: d.f32,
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
  const cells = () => root.createMutable(d.arrayOf(d.f32, CELLS));
  /** Ground height with the page's lean in it. */
  const bed = cells();
  const depth = cells();
  /** Flux to the right and down, in square units a second. */
  const flux = root.createMutable(d.arrayOf(d.vec2f, CELLS));
  /** The fluxes of the next step, before they are rationed. */
  const fresh = root.createMutable(d.arrayOf(d.vec2f, CELLS));
  /** The share of what a cell would give that it has. */
  const share = cells();
  /** How high water must stand to enter a cell while it is dry. */
  const hold = cells();
  const ridge = cells();
  /** How wet the page is, and the line water left as it dried. */
  const mark = root.createMutable(d.arrayOf(d.vec2f, CELLS));
  const weather = root.createUniform(Weather);

  const sheetU = sheet.uniform;
  const { outside, middleOf, leanAt, run } = sheet;
  const at = sheet.index;
  const surface = createSurface(root, { sheet, bed, depth, flux, mark, ridge });
  const { wasWet } = surface;

  /** 1 on the middle line of the field's rim, where the lid stands. */
  const wallAt = (p: d.v2f) => {
    'use gpu';
    const field = weather.$.field;
    return std.step(std.abs(roundedBox(p - field.xy, field.zw + 0.009, 0.049)), 0.005);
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
    const beside = std.distance(p, now.strokeFrom + stroke * along) / now.width;
    const raised = now.ridge * std.exp(-beside * beside * beside * beside);
    const kept = ridge.$[i] * std.exp(-now.span * 0.45);
    ridge.$[i] = std.max(kept, std.min(raised, kept + now.span * 0.7));

    let ground = relief.at(p).x + ridge.$[i];
    ground += wallAt(p) * now.wall;
    const rim = std.any(std.lt(cell, d.vec2i(1))) || std.any(std.ge(cell, sheetU.$.cells - 1));
    if (rim) ground = -0.2;
    bed.$[i] = ground + leanAt(p);

    let deep = depth.$[i];
    let pressed = d.f32(0);
    for (let k = 0; k < SPOTS; k++) {
      const spot = Spot(now.spots[k]!);
      const far = std.distance(p, spot.at) / spot.radius;
      if (far > 1.7) continue;
      const near = std.exp(-far * far);
      // A drain takes no more than there is
      deep = std.max(deep + spot.rate * near * now.span, 0);
      pressed += spot.push * near * (1 - far * far);
    }
    if (deep > FILM * 4) deep = std.max(deep + std.clamp(pressed, -deep * 0.4, 0.02), 0);
    // What is thin dries, and an engraving keeps its water until the page is wiped
    const keeps = std.step(ground, -0.004) * std.step(now.dry, 0.02);
    if (deep < std.mix(d.f32(0.02), 0.002, keeps)) deep = std.max(deep - now.dry * now.span, 0);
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
    const damp = std.max(wet, was.x - now.span * 0.14);
    // A line stays where the water's edge stood
    let shore = d.f32(0);
    if (wet > 0) {
      const across = wasWet(cell + d.vec2i(2, 0)) * wasWet(cell - d.vec2i(2, 0));
      shore = 1 - across * wasWet(cell + d.vec2i(0, 2)) * wasWet(cell - d.vec2i(0, 2));
    }
    const line = std.saturate(was.y + now.span * (shore * 0.35 - 0.022));
    mark.$[i] = d.vec2f(damp, line);

    const grain = perlin2d.sample(p * 6.5) + 0.5 * perlin2d.sample(p * 23);
    // Surface tension rounds a front: a gap fills early, and a point waits
    let wets = d.f32(0);
    for (let k = 0; k < 8; k++) {
      const angle = (d.f32(k) / 8) * Math.PI * 2;
      const way = d.vec2i(std.round(d.vec2f(std.cos(angle), std.sin(angle)) * 4));
      wets += wasWet(cell + way);
    }
    const round = std.mix(1.7, 0.35, std.smoothstep(1, 6, wets));
    // Water clings to the rim's edge, least where the rim dips
    const away = roundedBox(p - now.field.xy, now.field.zw, 0.04);
    const brink = std.saturate(1 - std.abs(away - 0.02) / 0.012);
    const slack = std.step(now.field.y, p.y) * relief.dipAt(p.x);
    const cling = 1 + std.saturate(brink * 3) * (2 - 1.85 * slack - 0.35 * grain);
    // Once a lobe has given way only the rim itself still clings
    const loose = std.step(1, now.hang) * std.step(0.034, away);
    const grip = std.mix(
      1,
      now.grip,
      std.step(now.hang * slack * slack * slack, away) * (1 - loose),
    );
    hold.$[i] =
      now.tension * grip * std.max(1 + 1.1 * grain, 0.3) * round * cling * std.mix(1, 0.07, damp);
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
  const fluxes = fluxesOf(sheet, fresh);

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

  const shaping = root.createComputePipeline({ compute: shape });
  const pushing = root.createComputePipeline({ compute: push });
  const rationing = root.createComputePipeline({ compute: ration });
  const moving = root.createComputePipeline({ compute: move });
  return {
    skin: surface.skin,
    flow: surface.flow,
    marks: surface.marks,
    weather,
    /** Shapes the ground and applies the weather, once a frame, before its steps. */
    update(pass: TgpuComputePass) {
      run(pass, shaping);
    },
    /** Moves the water `STEP` seconds on. */
    step(pass: TgpuComputePass) {
      run(pass, pushing);
      run(pass, rationing);
      run(pass, moving);
    },
    prepare: surface.prepare,
    /** Takes all water off the page. */
    clear(encoder: TgpuCommandEncoder) {
      for (const buffer of [depth, flux, fresh, share, ridge, mark]) buffer.buffer.clear(encoder);
      surface.clear(encoder);
    },
  };
}

export type Water = ReturnType<typeof createWater>;
