// The land and its water, drawn as one sheet over the grid, and the black glass it is sunk into

import { cameras, passes } from '@typegpu/kit';
import { d, std } from 'typegpu';
import type { DayLight } from './day.ts';
import type { Grain } from './grain.ts';
import { CELLS, floorAt, GRID, insideOval, pointOf, SIZE } from './grid.ts';
import type { LandSurface } from './surface.ts';

// Linear colours
const GRAVEL = d.vec3f(0.5, 0.35, 0.2);
const LIMESTONE = d.vec3f(0.74, 0.47, 0.26);
const STRATA = d.vec3f(0.4, 0.17, 0.08);
const MEADOW = d.vec3f(0.085, 0.2, 0.03);
const PASTURE = d.vec3f(0.2, 0.3, 0.05);
const WHEAT = d.vec3f(0.55, 0.36, 0.08);
const SILT = d.vec3f(0.5, 0.36, 0.2);
const FOAM = d.vec3f(0.95, 0.97, 0.94);
/** What a world unit of water takes from light passing through, and the light it sends back. */
const ABSORB = d.vec3f(11, 2.3, 2.9);
const TURQUOISE = d.vec3f(0.01, 0.34, 0.33);
/** Lamplight, and the glyph's lines. */
export const LAMP = d.vec3f(1, 0.56, 0.2);
const GLYPH = d.vec3f(0.62, 0.19, 0.03);
/** The middle of a line, where the glyph glows hottest. */
const HOT = d.vec3f(1.5, 0.72, 0.22);
const CHANNEL = d.vec3f(0.002, 0.24, 0.27);
const GLASS = d.vec3f(0.0045, 0.0075, 0.011);

const Sheet = d.struct({ position: d.vec4f, world: d.vec3f });

export interface TerrainOptions {
  readonly day: DayLight;
  readonly surface: LandSurface;
  readonly grain: Grain;
}

export function createTerrain({ day, surface, grain }: TerrainOptions) {
  const light = day.uniform;

  /** Air between the eye and a point, which pales what lies far. */
  const haze = (color: d.v3f, world: d.v3f) => {
    'use gpu';
    const eye = cameras.current.$.position;
    const far = std.distance(eye, world);
    const thick = (1 - std.exp(-std.max(0, far - 2.6) * 0.034)) * light.$.relief;
    return std.mix(color, light.$.horizon * 0.8, thick * std.smoothstep(16, 7, far));
  };

  /** The screen's black glass, with the glyph's glow on it. */
  const glass = (p: d.v2f, view: d.v3f) => {
    'use gpu';
    const fresnel = 0.04 + 0.96 * (1 - std.saturate(-view.y)) ** 5;
    const seen = day.sky(d.vec3f(view.x, -view.y, view.z));
    const glint = std.max(0, std.dot(d.vec3f(view.x, -view.y, view.z), light.$.sun)) ** 60;
    const away = std.distance(p, light.$.touch);
    const ring = std.exp(-(((away - light.$.front * 0.8) / 0.22) ** 2)) * light.$.pulse;
    return (
      GLASS * (1 + std.exp(-std.dot(p, p) * 0.03) * 1.6) +
      seen * fresnel * light.$.relief * 0.2 +
      light.$.sunColor * (glint * light.$.relief * 0.02) +
      GLYPH * (ring * 0.05 + std.smoothstep(-1.8, 1.2, insideOval(p)) * 0.008 * light.$.glyph)
    );
  };

  /** The land as it stands: stone where it is steep, fields where it is level. */
  const ground = (q: d.v2f, height: number, traces: d.v4f, normal: d.v3f, dx: d.v2f, dy: d.v2f) => {
    'use gpu';
    const broad = grain.at(q, 5.2, dx, dy);
    const fine = grain.at(q + 1.7, 0.9, dx, dy);
    const up = height - floorAt(q);
    const steep = std.smoothstep(0.87, 0.7, normal.y + fine.y * 0.05);
    const high = std.smoothstep(0.05, 0.12, up + broad.x * 0.02);
    // Fields: crops change from parcel to parcel, in rows that follow the ridge
    const parcel = std.fract(std.floor((broad.x + 1.2) * 7 + std.floor(up * 16) * 2.3) * 0.381);
    const pasture = std.mix(MEADOW, PASTURE, std.saturate(0.5 + fine.x * 0.9));
    let field = d.vec3f(pasture);
    if (parcel > 0.82) {
      field = d.vec3f(WHEAT);
    } else if (parcel > 0.5) {
      field = PASTURE * 1.05;
    }
    const rows = std.fract(traces.x * 13);
    const wide = std.length(dx) + std.length(dy);
    const furrow =
      std.smoothstep(0.5, 0.2, std.abs(rows - 0.5)) * std.smoothstep(0.02, 0.006, wide);
    field *= 1 - 0.32 * furrow * std.step(0.45, parcel);
    // Limestone in beds, darker where it weathers
    const bed = std.fract(up * 21 + broad.x * 0.5);
    const line = std.smoothstep(0.32, 0.1, std.abs(bed - 0.5));
    const stone = std.mix(LIMESTONE, STRATA, line * 0.45 + std.saturate(-fine.x) * 0.5);
    const floor = GRAVEL * (1 + fine.y * 0.35 + fine.x * 0.2);
    let albedo = std.mix(floor, field, high);
    albedo = std.mix(albedo, stone * (1 + fine.y * 0.25), steep);
    // Wet ground drinks light, and keeps a pale line where the water stood
    const moist = traces.y;
    const tide = std.smoothstep(0.1, 0.3, moist) * std.smoothstep(0.75, 0.4, moist) * (1 - high);
    albedo *= std.mix(1, 0.42, moist * (1 - high * 0.6));
    return albedo + d.vec3f(0.12, 0.1, 0.07) * tide;
  };

  const gradient = (p: d.v2f, channel: d.v2f) => {
    'use gpu';
    const e = 1 / CELLS;
    const right = surface.shapeAt(p + d.vec2f(e, 0));
    const left = surface.shapeAt(p - d.vec2f(e, 0));
    const down = surface.shapeAt(p + d.vec2f(0, e));
    const upper = surface.shapeAt(p - d.vec2f(0, e));
    return (
      d.vec2f(std.dot(right.xy - left.xy, channel), std.dot(down.xy - upper.xy, channel)) / (2 * e)
    );
  };

  /** Warm light round the lamps on a crest, once the beam has lit them. */
  const lamplight = (q: d.v2f, ridge: number, dx: d.v2f, dy: d.v2f) => {
    'use gpu';
    const spots = grain.at(q + 0.4, 2.1, dx, dy).x;
    return (
      day.lit(q) *
      light.$.night *
      std.smoothstep(0.1, 0.95, ridge) *
      std.saturate(0.55 + spots * 1.1)
    );
  };

  /** How far a point stands above the land and its water. */
  const above = (at: d.v3f) => {
    'use gpu';
    const shape = surface.shapeAt(at.xz);
    return at.y - std.max(shape.x, shape.y) * day.tall(at.xz);
  };

  /**
   * Where a line of sight truly meets the land. The drawn sheet has corners between its cells, and
   * these would show as teeth along a shore.
   */
  const meet = (world: d.v3f, view: d.v3f) => {
    'use gpu';
    const stride = 0.9 / CELLS;
    let far = -3 * stride;
    let gap = above(world + view * far);
    let found = d.f32(0);
    if (gap > 0) {
      for (let i = 0; i < 6; i++) {
        const next = above(world + view * (far + stride));
        if (next <= 0) {
          found = far + (stride * gap) / (gap - next);
          break;
        }
        far += stride;
        gap = next;
      }
    }
    return world + view * found;
  };

  /** An aeroplane's shadow, soft at its edges. */
  const planeAt = (p: d.v2f) => {
    'use gpu';
    const its = d.vec4f(light.$.plane);
    const to = p - its.xy;
    const x = std.dot(to, its.zw) / 1.7;
    const y = std.abs(std.dot(to, d.vec2f(-its.w, its.z))) / 1.7;
    const body = std.max(std.abs(x + 0.01) - 0.17, y - 0.02);
    const wing = std.max(std.abs(x - 0.035 + y * 0.4) - 0.032, y - 0.19);
    const tail = std.max(std.abs(x + 0.15 + y * 0.35) - 0.017, y - 0.065);
    const shape = std.min(body, std.min(wing, tail));
    return std.smoothstep(0.014, -0.01, shape) * std.dot(its.zw, its.zw);
  };

  const land = (world: d.v3f, view: d.v3f, dx: d.v2f, dy: d.v2f, edge: number) => {
    'use gpu';
    const its = light.$;
    const p = world.xz;
    const here = surface.shapeAt(p);
    const depth = here.y - here.x;
    const covered = std.smoothstep(-edge, edge, depth);
    // Under water the eye meets the ground further on, bent by the surface
    const into = std.refract(view, d.vec3f(0, 1, 0), 1 / 1.33);
    const slide = into.xz / std.max(-into.y, 0.3);
    let q = p + slide * std.clamp(depth, 0, 0.5);
    if (depth > 0) {
      const there = surface.shapeAt(q);
      q = p + slide * std.clamp(here.y - there.x, 0, 0.5);
    }
    const under = surface.shapeAt(q);
    const traces = surface.tracesAt(q);
    const slope = gradient(q, d.vec2f(1, 0)) * its.hills;
    const normal = std.normalize(d.vec3f(-slope.x, 1, -slope.y));
    // The drawn sheet is truer than the texture where the land is steep
    const height = std.mix(world.y / std.max(day.tall(p), 0.05), under.x, covered);
    let albedo = ground(q, height, traces, normal, dx, dy);
    const reach = surface.lightAt(q);
    const veil = grain.at(p + its.time * d.vec2f(0.09, 0.03), 13, dx, dy).x;
    const cloud = (1 - 0.3 * std.smoothstep(0, 0.7, veil)) * (1 - 0.8 * planeAt(p));
    const sunny = std.max(0, std.dot(normal, its.sun)) * reach.x * cloud;
    const skylight = std.mix(its.horizon, its.zenith, 0.5 + 0.5 * normal.y) * reach.y;
    const bounce = its.sunColor * LIMESTONE * (0.07 * (1 - reach.y) * std.saturate(its.sun.y * 2));
    const lamps = LAMP * (lamplight(q, traces.x, dx, dy) * 1.25 * (1 - covered));
    const beam = d.vec3f(1, 0.86, 0.6) * (day.beamAt(q) * (0.3 + 0.7 * normal.y) * 1.4);
    const gloss =
      std.pow(std.max(0, std.dot(normal, std.normalize(its.sun - view))), 60) * traces.y * reach.x;
    // The glass keeps its thickness where the land was cut out of it
    const rim = std.smoothstep(0.05, 0.02, insideOval(p)) * std.smoothstep(-0.13, -0.09, here.x);
    albedo = std.mix(albedo, d.vec3f(0.01, 0.05, 0.05), rim);
    let color =
      albedo * (its.sunColor * sunny + skylight + bounce + lamps + beam) +
      its.sunColor * gloss * 0.25;
    if (covered > 0) {
      const thick = std.clamp(here.y - under.x, 0, 0.5);
      const top = surface.tracesAt(p);
      // Ripples ride the flow in two phases, one fading in as the other starts over
      const speed = std.length(here.zw);
      const flow = here.zw * std.min(1, 0.8 / std.max(speed, 0.01));
      const rate = 2.2;
      const phase = std.fract(its.time * rate);
      const other = std.fract(its.time * rate + 0.5);
      const first = grain.at(p - flow * (phase / rate), 0.62, dx, dy);
      const second = grain.at(p - flow * (other / rate) + 0.31, 0.62, dx, dy);
      const swell = std.mix(first, second, std.abs(phase * 2 - 1));
      const rough = 0.022 + std.min(speed, 2) * 0.03;
      const tilt = gradient(p, d.vec2f(0, 1)) * 0.8 + swell.zw * rough;
      const face = std.normalize(d.vec3f(-tilt.x, 1, -tilt.y));
      const lit = surface.lightAt(p);
      const path = thick * (1 + 1 / std.max(-into.y, 0.4));
      const through = std.exp(-ABSORB * path);
      const caustic =
        1 +
        std.smoothstep(0.02, 0.1, thick) *
          2.2 *
          std.max(0, swell.x) *
          std.smoothstep(0.3, 0.1, thick);
      const murk = std.saturate(top.w * 0.8);
      const deep =
        std.mix(TURQUOISE, SILT * 0.7, murk) *
        (its.sunColor * (lit.x * cloud * std.max(its.sun.y, 0.05) * 0.75) +
          its.zenith * lit.y * 0.7 +
          its.horizon * 0.12);
      let water =
        color * through * caustic * (1 - murk * 0.5) +
        deep * (1 - std.exp(-path * (6 + murk * 14)));
      const facing = std.saturate(std.dot(face, view * -1));
      const fresnel = 0.025 + 0.975 * (1 - facing) ** 5;
      const mirror = std.reflect(view, face);
      // What the water mirrors: the canyon wall if the ray meets one, else the sky
      let wall = d.f32(0);
      let bank = d.vec2f(p);
      const heading = mirror.xz;
      for (let i = 1; i <= 7; i++) {
        const far = d.f32(i) * d.f32(i) * 0.009;
        const over = surface.heightAt(p + heading * far) * its.hills - (world.y + mirror.y * far);
        if (over > 0 && wall === 0) {
          bank = p + heading * far;
        }
        wall = std.max(wall, std.saturate(over * 40));
      }
      // By night the banks are dark but for the lamps along them
      const spot = std.smoothstep(0.15, 0.75, grain.at(bank * 1.7, 0.9, dx, dy).x);
      const lampwall = LAMP * (its.night * day.lit(p) * (0.1 + spot * 1.5));
      const shore = LIMESTONE * (its.sunColor * 0.16 + its.zenith * 0.4) + lampwall;
      water = std.mix(water, std.mix(day.sky(mirror), shore, wall), std.min(1, fresnel * 1.3));
      const half = std.normalize(its.sun - view);
      const sparkle = std.pow(std.max(0, std.dot(face, half)), 1400) * 9;
      water += its.sunColor * (std.min(sparkle, 9) * lit.x * cloud);
      // Foam breaks up into lace as it thins
      const froth = swell.x * 0.42 + swell.y * 0.3;
      const lace = std.smoothstep(0.08, 0.55, top.z * 0.95 - 0.36 + froth * 1.3);
      const shoreline = std.smoothstep(0.022, 0.004, depth) * 0.35 * std.step(0.004, thick);
      const white = std.saturate(lace + shoreline);
      const foamy =
        FOAM *
        (0.66 + froth * 0.9) *
        (its.sunColor * (lit.x * cloud * std.max(its.sun.y, 0.1) * 0.85) +
          its.zenith * lit.y +
          its.horizon * 0.2 +
          beam * 0.12);
      water = std.mix(water, foamy, white * 0.92);
      water += beam * 0.07;
      if (its.night > 0) {
        // Lamps on the far bank draw out into streaks towards the eye
        const away = std.normalize(view.xz) + swell.zw * 0.05;
        let streaks = d.f32(0);
        for (let i = 1; i <= 5; i++) {
          const far = d.f32(i) * 0.075;
          const across = p + away * far;
          streaks += lamplight(across, surface.tracesAt(across).x, dx, dy) * (1 - far * 1.7);
        }
        water += LAMP * (streaks * 0.07);
      }
      color = std.mix(color, water, covered);
    }
    return haze(color, world);
  };

  /** The glyph on the glass: a line along each crest, and the water still in the valleys. */
  const glyphAt = (p: d.v2f) => {
    'use gpu';
    const its = light.$;
    const traces = surface.tracesAt(p);
    const here = surface.shapeAt(p);
    const inside = insideOval(p);
    const soft = std.fwidth(traces.x) * 1.2 + 0.05;
    const kept = std.smoothstep(0, 0.24, inside - 0.05);
    const line = std.smoothstep(0.42 - soft, 0.42 + soft, traces.x - (1 - kept) * 2);
    const run =
      std.smoothstep(-0.55 + soft, -0.75 - soft, traces.x) *
      std.max(its.filled, std.smoothstep(0, 0.03, here.y - here.x));
    const away = std.distance(p, its.touch);
    const wave = std.exp(-(((away - its.front * 0.8) / 0.4) ** 2)) * its.pulse;
    return (
      std.mix(GLYPH, HOT, std.smoothstep(0.5, 1, traces.x) * 0.8) *
        (line * its.glyph * (1 + wave * 3.2)) +
      CHANNEL * (run * kept * its.glyph * (0.6 + wave * 1.2))
    );
  };

  const shade = (world: d.v3f) => {
    'use gpu';
    const p = world.xz;
    const dx = std.dpdx(p);
    const dy = std.dpdy(p);
    const probe = surface.shapeAt(p);
    const edge = std.clamp(std.fwidth(probe.y - probe.x), 0.0005, 0.02);
    const glyph = glyphAt(p);
    const view = std.normalize(world - cameras.current.$.position);
    const risen = std.smoothstep(0.02, 0.55, day.risen(p));
    const outside = std.smoothstep(0.004, -0.004, insideOval(p));
    let color = glass(p, view) + glyph * (1 - risen);
    if (risen * (1 - outside) > 0) {
      // On the climb the land sinks into the dark, and leaves the lines the lamps drew
      const lines = glyph * light.$.kindled;
      const sunk = std.mix(
        land(meet(world, view), view, dx, dy, edge),
        glass(p, view),
        0.95 * light.$.kindled,
      );
      color = std.mix(color, sunk + lines, risen * (1 - outside));
    }
    return d.vec4f(color, 1);
  };

  const sheet = passes.drawing({
    label: 'land',
    Vertex: Sheet,
    primitive: { topology: 'triangle-strip' },
    at: (vertex, row) => {
      'use gpu';
      const cell = d.vec2u(vertex >>> 1, row + (vertex & 1));
      const p = pointOf(cell);
      const shape = surface.shapeOf(cell);
      const world = d.vec3f(p.x, std.max(shape.x, shape.y) * day.tall(p), p.y);
      return Sheet({ position: cameras.toClip(world), world });
    },
    pixelOf: ({ world }) => {
      'use gpu';
      return shade(world);
    },
    draw: (pass) => pass.draw(GRID.x * 2, GRID.z - 1),
  });

  /** The glass round the grid, out to where the eye loses it. */
  const plate = passes.drawing({
    label: 'glass',
    Vertex: Sheet,
    at: (vertex) => {
      'use gpu';
      const corner = d.vec2f(d.f32((vertex << 1) & 2), d.f32(vertex & 2)) * 120 - 60;
      const world = d.vec3f(corner.x, 0, corner.y);
      return Sheet({ position: cameras.toClip(world), world });
    },
    cutout: ({ world }) => {
      'use gpu';
      const out = std.abs(world.xz) - (SIZE * 0.5 - 1.5 / CELLS);
      return std.max(out.x, out.y) < 0;
    },
    pixelOf: ({ world }) => {
      'use gpu';
      const view = std.normalize(world - cameras.current.$.position);
      return d.vec4f(glass(world.xz, view), 1);
    },
    draw: (pass) => pass.draw(3),
  });

  return { drawings: [sheet, plate] };
}
