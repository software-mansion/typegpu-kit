import { cameras, passes, shading, type Taa } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import { PAPER, roomFrom, seenFrom, softLight, SUNLIGHT } from './air.ts';
import { colorOutside, reachOutside } from './dripper.ts';
import type { Grounds } from './grounds.ts';
import { GRAIN, hex, paperAt, RIM, RIM_RADIUS, SLOPE, SUN, uvOf } from './relief.ts';
import type { Water } from './water.ts';

/** Steps of a ray over the relief, and of the light over it. */
const STEPS = 44;
const SHADE_STEPS = 12;
/** Steepest the relief gets, which tells a ray how far it may go. */
const STEEPEST = 1.9;

/** Coffee: dry and wet grounds, chaff, brewed coffee against the light, silt and foam. */
const DRY = [hex(0x1c110b), hex(0x4a2f1f)] as const;
const WET = [hex(0x0d0705), hex(0x2a170d)] as const;
const CHAFF = hex(0xb98a58);
const SOAKED = hex(0xc58d4c);
const SILT = hex(0x2a170e);
const CREMA = [hex(0x93592c), hex(0xe9c08c)] as const;
/** What a unit of coffee takes from red, green and blue. */
const DARKENS = d.vec3f(0.9, 4.2, 13);
const DEEP = hex(0x96380c);

/** Radius of the falling stream. */
const STREAM = 0.021;
/** Cells of large bubbles per world unit. */
const BUBBLES = 6.2;

/** The stream, seen: where it lands, its flow from 0 to 1, its top and the time. */
export const Stream = d.struct({ at: d.vec2f, flow: d.f32, front: d.f32, tail: d.f32, time: d.f32 });

const Seen = d.struct({ color: d.vec4f, depth: d.f32 });
const Bubble = d.struct({ normal: d.vec3f, along: d.f32, id: d.f32, life: d.f32 });

interface PictureOptions {
  readonly water: Water;
  readonly grounds: Grounds;
  /** Undoes the shift that antialiasing gives each frame. */
  readonly aa: Taa;
}

/** Draws the filter with everything flat enough to be a relief: paper, grounds, water and foam. */
export function createPicture(root: TgpuRoot, { water, grounds, aa }: PictureOptions) {
  const stream = root.createUniform(Stream);

  /** Ground height with every grain, and the water's level. */
  const surfaceAt = (place: d.v2f) => {
    'use gpu';
    const uv = uvOf(place);
    const shape = water.shapeAt(uv);
    const paper = paperAt(place);
    const bed = std.smoothstep(0, 0.012, shape.x - paper);
    const grain = grounds.grainAt(uv).x;
    // Grounds washed up the paper stick there, the biggest shards last
    const stuck = std.smoothstep(0.42, 0.7, water.pastAt(uv).x * (0.55 + grain * 0.7));
    const lift = std.mix(stuck * grain * 0.012, (grain - 0.4) * GRAIN * 0.85, bed);
    return d.vec2f(std.max(paper, shape.x) + lift, shape.y);
  };

  /** The way along a ray to the relief inside the filter. */
  const reachRelief = (origin: d.v3f, direction: d.v3f, start: number) => {
    'use gpu';
    const pace = 1 / (-direction.y + STEEPEST * std.length(direction.xz));
    let along = start;
    for (let i = 0; i < STEPS; i++) {
      const point = origin + direction * along;
      const surface = surfaceAt(point.xz);
      const gap = point.y - std.max(surface.x, surface.y);
      if (gap < 0.0006) break;
      along += std.max(gap * pace, 0.0012);
    }
    return along;
  };

  /** Share of the sun that clears the dunes and the crater's rim. */
  const overDunes = (point: d.v3f) => {
    'use gpu';
    let light = d.f32(1);
    for (let i = 1; i <= SHADE_STEPS; i++) {
      const along = 0.03 * d.f32(i) + 0.004 * d.f32(i * i);
      const at = point + SUN * along;
      const shape = water.shapeAt(uvOf(at.xz));
      const clear = at.y - std.max(paperAt(at.xz), shape.x);
      light = std.min(light, 0.5 + clear / (0.13 * along + 0.01));
    }
    return std.smoothstep(0, 1, light);
  };

  /**
   * The nearest of the large gas bubbles that a ray meets before `most`: domes that swell on the
   * wet crust and pop, one at most to a cell.
   */
  const bubbleAt = (origin: d.v3f, direction: d.v3f, most: number, chance: number) => {
    'use gpu';
    const place = (origin + direction * most).xz;
    const cell = std.floor(place * BUBBLES);
    let found = Bubble({ normal: d.vec3f(0, 1, 0), along: most, id: 0, life: 0 });
    let hit = false;
    for (let j = -1; j <= 1; j++) {
      for (let i = -1; i <= 1; i++) {
        const other = cell + d.vec2f(d.f32(i), d.f32(j));
        randf.seed2(other);
        const middle = (other + 0.25 + d.vec2f(randf.sample(), randf.sample()) * 0.5) / BUBBLES;
        const likely = randf.sample();
        const life = std.fract(stream.$.time * (0.3 + randf.sample() * 0.35) + randf.sample());
        if (likely < chance && life < 0.95) {
          const grown = std.smoothstep(0, 0.6, life);
          const radius = ((0.14 + 0.5 * likely * likely) * grown + 0.01) / BUBBLES;
          const shape = water.shapeAt(uvOf(middle));
          const base = std.max(shape.x, shape.y);
          const from = origin - d.vec3f(middle.x, base - radius * 0.25, middle.y);
          const b = std.dot(from, direction);
          const c = std.dot(from, from) - radius * radius;
          const under = b * b - c;
          if (under > 0) {
            const along = -b - std.sqrt(under);
            if (along < found.along) {
              hit = true;
              found = Bubble({
                normal: std.normalize(from + direction * along),
                along,
                id: likely * 7 + randf.sample(),
                life,
              });
            }
          }
        }
      }
    }
    if (!hit) found.along = -1;
    return found;
  };

  /** Froth that turns with the current: two copies of the raft, each let go in turn. */
  const frothAt = (place: d.v2f) => {
    'use gpu';
    const velocity = water.driftAt(uvOf(place)).xy;
    const beat = stream.$.time * 0.7;
    const first = std.fract(beat);
    const second = std.fract(beat + 0.5);
    const one = grounds.frothAt((place - velocity * ((first - 0.5) / 0.7)) * 2.1);
    const two = grounds.frothAt((place - velocity * ((second - 0.5) / 0.7)) * 2.1 + 0.37);
    return std.mix(one, two, std.abs(first * 2 - 1));
  };

  /** Colour of the ground at a point, before any water over it. */
  const groundColor = (point: d.v3f, direction: d.v3f, sun: number, depth: number) => {
    'use gpu';
    const place = point.xz;
    const uv = uvOf(place);
    const shape = water.shapeAt(uv);
    const slope = water.slopeAt(uv).xy;
    const past = water.pastAt(uv);
    const grain = grounds.grainAt(uv);
    const wet = std.saturate(shape.w + std.smoothstep(0, 0.004, depth));
    const above = shape.x - paperAt(place);
    const bed = std.smoothstep(0.001, 0.009, above);
    const stuck = std.smoothstep(0.42, 0.62, past.x * (0.55 + grain.x * 0.7));

    // Paper: laid ribs, soaked amber where coffee has been, silt dried on in tide lines
    const outward = place / std.max(std.length(place), 0.001);
    const turn = std.atan2(place.y, place.x);
    const pulp = grounds.frothAt(place * 3.7).zw * 0.05 + grounds.frothAt(place * 0.9).zw * 0.05;
    const crepe = std.sin((turn * 58 + point.y * 34) * 1) * std.sin((turn * 58 - point.y * 34) * 1);
    const rib = d.vec2f(-outward.y, outward.x) * (crepe * 0.09) + pulp;
    const paperNormal = std.normalize(
      d.vec3f(-outward.x * SLOPE + rib.x, 1 + crepe * 0.07, -outward.y * SLOPE + rib.y),
    );
    const seam = std.smoothstep(0.05, 0.045, std.abs(turn - 0.9) * std.length(place));
    const reach = wet + (grounds.frothAt(place * 0.7).x - 0.5) * 0.12;
    const edge = std.smoothstep(0.16, 0.24, reach) * std.smoothstep(0.42, 0.24, reach);
    const wetted = std.smoothstep(0.18, 0.25, reach) * 0.42 + edge * 0.2 + reach * 0.3;
    const soaked = std.mix(d.vec3f(1), SOAKED, std.saturate(wetted));
    const dirty = std.mix(soaked, SILT * 1.4, std.saturate(past.x * 0.62) * 0.85);
    // Light comes through the paper from behind as well
    const glow = SUNLIGHT * (0.055 + 0.1 * std.saturate(-std.dot(outward, SUN.xz)));
    const facing = std.saturate(std.dot(paperNormal, SUN));
    const onPaper =
      PAPER *
      dirty *
      (1 - seam * 0.14) *
      (SUNLIGHT * (facing * sun * 0.23) + softLight(paperNormal) * 0.5 + glow);

    // Grounds: sharp little flats, dull when dry, each a small mirror when wet
    const tilt = slope * bed + grain.zw * GRAIN * 0.85;
    const normal = std.normalize(d.vec3f(-tilt.x, 1, -tilt.y));
    const shade = grain.y * grain.y;
    let color = std.mix(
      std.mix(DRY[0], DRY[1], shade),
      std.mix(WET[0], WET[1], shade),
      std.smoothstep(0.1, 0.7, wet),
    );
    color = std.mix(color, CHAFF * (1 - wet * 0.7), std.smoothstep(0.975, 0.99, grain.y) * 0.8);
    const crevice = std.smoothstep(-0.05, 0.6, grain.x) * std.smoothstep(-0.6, 0.35, above);
    const lit = std.saturate(std.dot(normal, SUN)) * sun;
    const body = color * (SUNLIGHT * lit * 0.8 + softLight(normal) * crevice);
    const mirrored = std.reflect(direction, normal);
    const fresnel = 0.03 + 0.5 * std.pow(1 - std.saturate(-std.dot(direction, normal)), 5);
    const gloss = std.mix(0.12, 1, wet) * crevice;
    const shine = seenFrom(point, mirrored, std.mix(0.3, 0.06, wet)) * (fresnel * gloss);
    const glint = std.pow(std.saturate(std.dot(mirrored, SUN)), std.mix(18, 130, wet));
    const onBed = body + shine + SUNLIGHT * (glint * sun * std.mix(0.03, 0.9, wet));
    return std.mix(onPaper, onBed, std.max(bed, stuck));
  };

  /** Colour of the water over the ground, with its foam. */
  const waterColor = (point: d.v3f, direction: d.v3f, depth: number, sun: number) => {
    'use gpu';
    const place = point.xz;
    const uv = uvOf(place);
    const shape = water.shapeAt(uv);
    const slopes = water.slopeAt(uv);
    const past = water.pastAt(uv);

    // Capillary ripples where it runs, and the lip that water keeps against its shore
    const speed = std.length(water.driftAt(uv).xy);
    const time = stream.$.time;
    const off = place - stream.$.at;
    const ring = std.length(off);
    const rings =
      std.sin(ring * 95 - time * 26) * std.exp(-ring * 5.5) * stream.$.flow * 0.17;
    const outward = (off / std.max(ring, 0.01)) * rings;
    const fine = grounds.frothAt(place * 1.3 + time * 0.03).zw * (0.006 + speed * 0.05);
    const lip = std.exp(-depth / 0.007);
    const shore = (slopes.xy - slopes.zw) * (lip * 0.35);
    const tilt = std.clamp(slopes.zw, d.vec2f(-0.8), d.vec2f(0.8)) + outward + fine + shore;
    const normal = std.normalize(d.vec3f(-tilt.x, 1, -tilt.y));

    // Bend the ray and find the ground under it
    const bent = std.refract(direction, normal, 1 / 1.33);
    let under = d.vec3f(point);
    let long = d.f32(0);
    for (let i = 0; i < 4; i++) {
      const gap = under.y - surfaceAt(under.xz).x;
      long += std.max(gap, 0) / -bent.y;
      under = point + bent * long;
    }
    const caustic =
      1 + std.clamp(-(rings * 3 + fine.x * 14 + fine.y * 9), -0.5, 1.4) * std.saturate(depth * 14);
    const floor = groundColor(under, bent, sun * caustic, depth);
    const strong = 0.32 + std.smoothstep(0, 0.1, past.w) * 0.55;
    const clear = std.exp(-DARKENS * (strong * (long + depth * 0.6)));
    const silt = std.saturate(past.z * 0.55);
    const light = SUNLIGHT * (0.12 + 0.3 * sun) + softLight(normal) * 0.6;
    const thick = std.mix(DEEP * 0.55, SILT * 1.1, silt) * light;
    let color = std.mix(thick, floor, clear * (1 - silt * 0.7));

    // Foam
    const froth = frothAt(place);
    // Thin foam is lace, only the walls between its bubbles; thick foam is a raft
    const film = shape.z + (froth.x - 0.5) * 0.4;
    const lace = std.mix(
      std.smoothstep(0.2, 0.03, froth.y) * 0.8,
      1,
      std.smoothstep(0.38, 0.85, shape.z),
    );
    const cover = std.smoothstep(0.1, 0.42, film) * lace * std.smoothstep(0.001, 0.012, depth);
    // Foam lies stiff over the small waves
    const calm = std.clamp(slopes.zw, d.vec2f(-0.3), d.vec2f(0.3)) * 0.45;
    const domed = std.normalize(d.vec3f(-froth.z * 0.32 - calm.x, 1, -froth.w * 0.32 - calm.y));
    // Fines streak it darker along the current
    const cream = std.mix(
      CREMA[0], CREMA[1], std.saturate(shape.z * 0.7 + froth.x * 0.6 - 0.2 - silt * 0.42),
    );
    const wall = std.smoothstep(0, 0.1, froth.y);
    const foamLit = SUNLIGHT * (std.saturate(std.dot(domed, SUN)) * sun * 0.26) + softLight(domed) * 0.55;
    const foamy = cream * foamLit * std.mix(0.55, 1, wall);

    const top = std.normalize(std.mix(normal, domed, cover * 0.8));
    const mirrored = std.reflect(direction, top);
    const fresnel = 0.022 + 0.97 * std.pow(1 - std.saturate(-std.dot(direction, top)), 5);
    color = std.mix(color, foamy, cover * 0.94);
    const shine = seenFrom(point, mirrored, 0.02 + cover * 0.08);
    color += shine * (fresnel * (1 - cover * 0.45));
    const glint = std.pow(std.saturate(std.dot(mirrored, SUN)), 900);
    return color + SUNLIGHT * (glint * sun * 5 * (1 - cover * 0.6));
  };

  /** A coffee-brown soap film over what lies behind it. */
  const bubbleColor = (
    point: d.v3f,
    direction: d.v3f,
    bubble: d.Infer<typeof Bubble>,
    sun: number,
    behind: d.v3f,
  ) => {
    'use gpu';
    const edge = 1 - std.saturate(-std.dot(direction, bubble.normal));
    const rim = edge * edge * edge;
    const mirrored = std.reflect(direction, bubble.normal);
    // The far side of the film mirrors the window too, upside down
    const inner = std.reflect(direction, std.normalize(bubble.normal * d.vec3f(-1, 1, -1)));
    const hue = edge * 11 + bubble.id * 6 + bubble.normal.y * 5 + bubble.life * 4;
    const film = 0.5 + 0.5 * std.cos(d.vec3f(0, 2.1, 4.2) + hue);
    const shine =
      seenFrom(point, mirrored, 0.015) * (0.05 + rim * 0.5) +
      roomFrom(inner, 0.03) * 0.012;
    const skin = CREMA[0] * (0.05 + rim * 0.75) * (0.3 + sun * 0.9);
    return behind * (1 - rim * 0.55) * 0.92 + shine * (0.45 + film) + skin;
  };

  /** Lays the glassy stream from the kettle over what lies behind it. */
  const withStream = (origin: d.v3f, direction: d.v3f, along: number, behind: d.v3f) => {
    'use gpu';
    const from = origin.xz - stream.$.at;
    const a = std.dot(direction.xz, direction.xz);
    const nearest = -std.dot(from, direction.xz) / a;
    const height = origin.y + direction.y * nearest;
    if (nearest > along || height < stream.$.front || height > stream.$.tail) return d.vec3f(behind);
    const time = stream.$.time;
    const beads = std.sin(height * 21 + time * 34) * 0.12 + std.sin(height * 47 + time * 61) * 0.06;
    const radius = STREAM * std.sqrt(stream.$.flow) * (1 + beads) * (1.35 - 0.25 * std.saturate(height));
    const side = from + direction.xz * nearest;
    const across = std.length(side) / std.max(radius, 0.0001);
    if (across >= 1) return d.vec3f(behind);
    const sign = std.sign(side.x * direction.z - side.y * direction.x);
    const bulge = std.sqrt(1 - across * across);
    const view = std.normalize(direction.xz);
    const right = d.vec2f(-view.y, view.x);
    const flat = right * (-sign * across) - view * bulge;
    const normal = std.normalize(d.vec3f(flat.x, 0.25 * beads, flat.y));
    const mirrored = std.reflect(direction, normal);
    const edge = std.pow(across, 5);
    const through = behind * std.mix(d.vec3f(0.98, 0.95, 0.9), d.vec3f(0.35, 0.28, 0.24), edge);
    const shine = seenFrom(d.vec3f(0, RIM, 0), std.normalize(mirrored + d.vec3f(0, 0.9, 0)), 0.05);
    return through + shine * (0.07 + 0.35 * edge) + d.vec3f(0.5) * std.smoothstep(0.75, 0.95, bulge) * 0.25;
  };

  const drawing = passes
    .drawing({
      ...passes.fullScreen,
      label: 'pour-over',
      pixelOf: (corner) => {
        'use gpu';
        const uv = aa.unjitter(corner.uv);
        const camera = cameras.current.$;
        const ray = cameras.rayOf(camera, d.vec2f(uv.x, 1 - uv.y) * 2 - 1);
        const origin = ray.origin;
        const direction = ray.direction;
        const rim = (RIM - origin.y) / direction.y;
        const entry = origin + direction * rim;
        let along = rim;
        let color = d.vec3f();
        if (std.length(entry.xz) < RIM_RADIUS - 0.006) {
          along = reachRelief(origin, direction, rim);
          const point = origin + direction * along;
          const surface = surfaceAt(point.xz);
          const depth = surface.y - surface.x;
          const lit = shading.sunShare(shading.pointAt(point, d.vec3f(0, 1, 0)));
          const sun = lit * overDunes(point);
          const shape = water.shapeAt(uvOf(point.xz));
          if (depth > 0) {
            color = waterColor(point, direction, depth, sun);
          } else {
            color = groundColor(point, direction, sun, d.f32(0));
          }
          const gas = shape.w * std.smoothstep(0.004, 0.05, shape.x - paperAt(point.xz));
          const chance = gas * bubbling.$ * 0.75;
          if (chance > 0.01) {
            const bubble = bubbleAt(origin, direction, along, chance);
            if (bubble.along > 0) {
              color = bubbleColor(origin + direction * bubble.along, direction, bubble, sun, color);
              along = bubble.along;
            }
          }
        } else {
          along = reachOutside(origin, direction, std.max(0, rim - 0.05));
          color = colorOutside(origin + direction * along, direction);
        }
        color = withStream(origin, direction, along, color);
        const clip = camera.viewProjection * d.vec4f(origin + direction * along, 1);
        return Seen({ color: d.vec4f(color, 1), depth: std.saturate(clip.z / clip.w) });
      },
      depthOf: (seen) => {
        'use gpu';
        return seen.depth;
      },
    });

  /** How lively the big bubbles are, from 0 to 1. */
  const bubbling = root.createUniform(d.f32, 0);

  return { drawing, stream, bubbling, overDunes };
}
