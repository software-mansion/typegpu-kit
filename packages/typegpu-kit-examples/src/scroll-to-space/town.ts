import { randf } from '@typegpu/noise';
import { d, std } from 'typegpu';
import type { Air } from './air.ts';
import { edge, front } from './front.ts';
import {
  DEEP,
  FRONT,
  grove,
  HIGHEST,
  House,
  houseOf,
  meet,
  NOWHERE,
  ROW,
  Span,
  stack,
  WIDE,
} from './houses.ts';

/** Most cells a ray crosses, and the metres where houses have melted into the map of the town. */
const CELLS = 120;
const REACH = 3300;
const SHADE_CELLS = 7;

const Met = d.struct({ t: d.f32, color: d.vec3f });

/** Rows of town houses to the horizon, met cell by cell, with their windows and shadows. */
export function createTown(air: Air) {
  /** The share of sunlight that the houses around let through to a point. */
  const lit = (point: d.v3f) => {
    'use gpu';
    const along = air.sun();
    if (along.y < 0.01) {
      return d.f32(1);
    }
    let cell = std.floor(d.vec2f(point.x / WIDE, (point.z + FRONT) / ROW)) + d.vec2f(0, 1);
    const turn = std.sign(along.xz + d.vec2f(1e-5));
    const inverse = d.vec2f(WIDE, ROW) / std.max(std.abs(along.xz), d.vec2f(1e-5));
    const inside = std.fract(d.vec2f(point.x / WIDE, (point.z + FRONT) / ROW));
    let next = std.mix(1 - inside, inside, std.step(turn, d.vec2f(0))) * inverse;
    for (let i = 0; i < SHADE_CELLS; i++) {
      const house = houseOf(cell);
      const from = point - d.vec3f(cell.x * WIDE, 0, (cell.y - 1) * ROW + ROW - FRONT);
      if (house.green > 0.5) {
        const span = grove(house, from, along);
        if (span.far > span.near && span.near < NOWHERE) {
          return d.f32(0);
        }
      } else if (house.green > -0.5) {
        const span = meet(house, from, along);
        if (span.far > std.max(span.near, 0.02) && span.far > 0.05) {
          return d.f32(0);
        }
        const pipe = stack(house, from, along);
        if (pipe.far > std.max(pipe.near, 0.02)) {
          return d.f32(0);
        }
      }
      if (point.y + std.min(next.x, next.y) * along.y > HIGHEST) {
        break;
      }
      if (next.x < next.y) {
        cell.x += turn.x;
        next.x += inverse.x;
      } else {
        cell.y += turn.y;
        next.y += inverse.y;
      }
    }
    return d.f32(1);
  };

  /** Colour of the light that a surface sends to the eye, before the air between. */
  const shaded = (color: d.v3f, normal: d.v3f, sunny: number, open: number) => {
    'use gpu';
    const light = air.lightAt(d.f32(0));
    const facing = std.saturate(std.dot(normal, air.sun()));
    const above = std.mix(light.side, light.up, std.saturate(normal.y));
    const bounce =
      (light.sun * (0.09 * std.saturate(air.sun().y)) + light.up * 0.2) *
      (1 - std.max(normal.y, 0));
    return color * (light.sun * ((facing * sunny) / Math.PI) + (above + bounce) * open);
  };

  /** Light from town where a house is under a pixel or two: its quarter's roofs, and a share of its own. */
  const merged = (light: d.v3f, point: d.v3f, footprint: number, kept: number) => {
    'use gpu';
    const share = std.smoothstep(0.2, 0.9, footprint) * (1 - kept);
    if (share <= 0) {
      return d.vec3f(light);
    }
    randf.seed2(std.floor((point.xz + d.vec2f(0, point.x * 0.12)) / d.vec2f(170, 120)));
    randf.sample();
    const roofs = std.mix(d.vec3f(0.27, 0.15, 0.1), d.vec3f(0.33, 0.25, 0.2), randf.sample());
    return std.mix(light, shaded(roofs, d.vec3f(0, 1, 0), d.f32(0.8), d.f32(0.8)), share);
  };

  /** How dark it is, for lamps to be lit: 0 by day, 1 by night. */
  const night = () => {
    'use gpu';
    const light = air.lightAt(d.f32(0));
    return std.smoothstep(0.035, 0.004, light.up.y + light.sun.y * std.saturate(air.sun().y) * 0.3);
  };

  return {
    /**
     * What a ray from the eye, `height` metres up, meets in town: its distance in metres, or -1.
     * `pixel` is the width of a pixel a metre away.
     */
    met: (direction: d.v3f, height: number, pixel: number, sky: d.v3f) => {
      'use gpu';
      const eye = d.vec3f(0, height, 0);
      let start = d.f32(0);
      if (height > HIGHEST) {
        start = (HIGHEST - height) / std.min(direction.y, -1e-6);
      }
      if ((height > HIGHEST && direction.y >= 0) || start > REACH) {
        return Met({ t: -1, color: d.vec3f() });
      }
      const ground = std.select(
        d.f32(NOWHERE),
        height / std.max(-direction.y, 1e-6),
        direction.y < 0,
      );
      const at = eye + direction * (start + 0.001);
      const place = d.vec2f(at.x / WIDE, (at.z + FRONT) / ROW);
      // Row 0 has its fronts at -FRONT and stands behind them
      let cell = std.floor(place) + d.vec2f(0, 1);
      const turn = std.sign(direction.xz + d.vec2f(1e-6));
      const inverse = d.vec2f(WIDE, ROW) / std.max(std.abs(direction.xz), d.vec2f(1e-6));
      const inside = std.fract(place);
      let next = std.mix(1 - inside, inside, std.step(turn, d.vec2f(0))) * inverse + start;
      let best = Span({ near: NOWHERE, far: -1, normal: d.vec3f(0, 1, 0) });
      let found = House();
      let corner = d.vec3f();
      let part = d.u32(0);
      for (let i = 0; i < CELLS; i++) {
        const house = houseOf(cell);
        const origin = d.vec3f(cell.x * WIDE, 0, cell.y * ROW - FRONT);
        const from = eye - origin;
        if (house.green > 0.5) {
          const span = grove(house, from, direction);
          if (span.near < best.near) {
            best = Span(span);
            part = 3;
          }
        } else if (house.green > -0.5) {
          const span = meet(house, from, direction);
          if (span.near > 0 && span.far > span.near && span.near < best.near) {
            best = Span(span);
            part = 1;
          }
          const pipe = stack(house, from, direction);
          if (pipe.near > 0 && pipe.far > pipe.near && pipe.near < best.near) {
            best = Span(pipe);
            part = 2;
          }
        }
        if (best.near < NOWHERE) {
          found = House(house);
          corner = d.vec3f(origin);
          break;
        }
        const t = std.min(next.x, next.y);
        if (t > ground || t > REACH || (direction.y > 0 && height + direction.y * t > HIGHEST)) {
          break;
        }
        if (next.x < next.y) {
          cell.x += turn.x;
          next.x += inverse.x;
        } else {
          cell.y += turn.y;
          next.y += inverse.y;
        }
      }

      if (best.near < std.min(ground, NOWHERE)) {
        const point = eye + direction * best.near;
        const p = point - corner;
        const soft = std.max(best.near * pixel * 1.3, 0.004);
        let color = d.vec3f(found.paint);
        let glow = d.f32(0);
        let open = std.mix(0.55, 1, std.saturate(p.y / 6));
        let shine = d.f32(0);
        if (part === 3) {
          color = std.mix(d.vec3f(0.07, 0.16, 0.04), d.vec3f(0.2, 0.28, 0.06), found.seed);
          open *= 0.6 + 0.4 * best.normal.y;
        } else if (part === 2) {
          color = std.mix(
            d.vec3f(0.42, 0.19, 0.13),
            d.vec3f(0.14, 0.12, 0.12),
            edge(found.walls + found.rise + 0.95 - p.y, soft),
          );
        } else if (best.normal.z > 0.9) {
          const skin = front(found, p.xy, soft, air.sun());
          color = d.vec3f(skin.color);
          glow = skin.glow;
          shine = skin.shine;
        } else if (best.normal.y > 0.1) {
          const slate = std.step(0.5, std.fract(found.seed * 13));
          const tile = std.mix(d.vec3f(0.5, 0.17, 0.09), d.vec3f(0.15, 0.17, 0.21), slate);
          const course = std.fract(p.y * 2.6);
          const told = std.smoothstep(0.35, 0.08, soft);
          color =
            tile *
            (1 - told * 0.3 * std.smoothstep(0.75, 1, course)) *
            (0.85 + 0.3 * std.fract(found.seed * 31));
          open = d.f32(1);
        } else {
          color *= 0.8;
        }
        const sunny = lit(point + best.normal * 0.03);
        let light = shaded(color, best.normal, sunny, open);
        const glance =
          0.05 + 0.6 * std.pow(1 - std.saturate(std.abs(std.dot(direction, best.normal))), 4);
        light += sky * (shine * glance);
        light += d.vec3f(1, 0.55, 0.22) * (glow * night() * 0.045);
        const kept = std.select(d.f32(0.16), d.f32(0.05), part === 3);
        return Met({ t: best.near, color: merged(light, point, best.near * pixel, kept) });
      }
      if (ground > REACH) {
        return Met({ t: -1, color: d.vec3f() });
      }

      // The street: paving by the houses, and setts between
      const point = eye + direction * ground;
      const soft = std.max(ground * pixel * 2, 0.01);
      const row = std.fract((point.z + FRONT) / ROW) * ROW;
      const wall = std.min(row, ROW - DEEP - row);
      const paved = edge(std.abs(row - 2) - 2, soft);
      const told = std.smoothstep(0.5, 0.05, soft);
      const flag = d.vec2f(point.x / 1.2 + std.floor(row) * 0.5, row);
      const joint = std.min(
        std.min(std.fract(flag.x), 1 - std.fract(flag.x)) * 1.2,
        std.min(std.fract(flag.y), 1 - std.fract(flag.y)),
      );
      randf.seed2(std.floor(flag) + 0.5);
      randf.sample();
      const tint = std.mix(0.5, randf.sample(), told);
      let color = d.vec3f(0.56, 0.5, 0.43) * (0.88 + 0.2 * tint);
      color *= 1 - 0.35 * told * edge(joint - 0.025, std.max(soft, 0.02));
      const road = d.vec3f(0.33, 0.31, 0.31) * (0.85 + 0.3 * tint);
      color = std.mix(road, color, paved);
      const kerb = edge(std.abs(row - 4.1) - 0.12, soft);
      color = std.mix(color, d.vec3f(0.62, 0.58, 0.52), kerb);
      const hidden = 1 - 0.55 * std.exp(-std.max(wall, 0) * 0.7);
      const sunny = lit(point + d.vec3f(0, 0.02, 0));
      let light = shaded(color, d.vec3f(0, 1, 0), sunny, hidden);
      const spill = std.exp(-row * 0.35) * night() * 0.02;
      light += color * d.vec3f(1, 0.55, 0.22) * spill;
      return Met({ t: ground, color: merged(light, point, ground * pixel, d.f32(0.05)) });
    },
    /** Metres where the houses give way to the map. */
    reach: REACH,
  };
}
