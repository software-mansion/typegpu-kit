import { d, std } from 'typegpu';
import type { Ground } from './ground.ts';
import { MOON, type Skin } from './skin.ts';
import {
  AWAY,
  CANDLE_DEPTH,
  DEPTH,
  DOWN,
  FLARE,
  gridAt,
  hex,
  type StageView,
  UP,
} from './stage.ts';
import { onWhale, whaleTop } from './whale.ts';

const MOONLIGHT = d.vec3f(2.5, 2.15, 1.75);
const SKYLIGHT = d.vec3f(0.223, 0.322, 0.484);
const ROCK = hex('#3a4150');
const ROCK_DARK = hex('#1a1e28');
const SKIN = hex('#2d6590');
const BELLY = hex('#c9d6da');
/** Colour water takes from light on its way through, a unit of depth. */
const ABSORB = d.vec3f(2.1, 0.42, 0.3);
const SHALLOW = d.vec3f(0.01, 0.66, 0.74);
const DEEP = d.vec3f(0.004, 0.14, 0.38);
const FOAM = d.vec3f(0.82, 0.96, 1.0);
/** Steps through water to the ground, and along a reflection. */
const THROUGH = 11;
const MIRROR = 9;

export const SKY_LOW = hex('#2f6f8f');
export const SKY_HIGH = hex('#0a1020');
export const DUSK = hex('#f2a36b');

/** The sky along a direction, for what reflects it. */
export const skyAlong = (way: d.v3f) => {
  'use gpu';
  const up = std.saturate(way.y);
  let sky = std.mix(SKY_LOW * 0.75, SKY_HIGH, std.sqrt(up));
  const toMoon = std.saturate(std.dot(way, MOON));
  sky += DUSK * (toMoon ** 5 * 0.26 + std.smoothstep(0.975, 0.99, toMoon) * 0.9);
  return sky;
};

/** Materials of the land and the water, shared by the relief and its cut front. */
export function createLook(stage: StageView, ground: Ground, skin: Skin) {
  const { uniform } = stage;

  const heightAt = (p: d.v3f) => {
    'use gpu';
    return skin.fieldAt(gridAt(p.x, p.z));
  };

  const colourOf = (index: number) => {
    'use gpu';
    return std.select(DOWN, UP, ground.candles.$[index].way > 0);
  };

  /** Glass of a candle, `edge` inside its side and `down` below its top. */
  const glass = (index: number, edge: number, down: number) => {
    'use gpu';
    const candle = ground.candles.$[index];
    const colour = colourOf(index);
    const rim = std.exp(-edge * 26) + std.exp(-down * 22);
    const live = 1 + candle.live * 0.5;
    return (colour * (0.3 + 0.55 * std.exp(-down * 1.4)) + colour * rim * 0.75) * live;
  };

  /** Rock, candle or whale at a point of the land, lit. `wet` darkens it and makes it shine. */
  const rock = (p: d.v3f, uv: d.v2f, wet: number, toEye: d.v3f) => {
    'use gpu';
    const slopes = skin.slopeAt(uv);
    const back = -p.z;
    const grid = (uv.x - 0.5) * 16;
    const grain = ground.grainLevel(d.vec2f(grid, back + p.y * 0.8) * 0.45, back * 0.3);
    const n = std.normalize(d.vec3f(-slopes.z - grain.y * 0.045, 1, slopes.w - grain.z * 0.045));
    const lights = skin.lightAt(uv);

    // Beds of rock, folded
    const rough = ground.roughAt(uv);
    const bed = p.y * 5 + rough.y * 3.2 + rough.w * 2;
    const line = std.smoothstep(0.35, 0.5, std.abs(std.fract(bed) - 0.5));
    let base = std.mix(ROCK_DARK, ROCK, std.saturate(0.5 + grain.x * 1.2 + n.y * 0.3 - 0.2));
    base = std.mix(base, ROCK_DARK * 0.75, line * 0.4);
    // The candles' colour runs back into the mountains as veins
    const found = ground.candleAt(grid);
    let glow = d.vec3f();
    if (found.index >= 0) {
      const colour = colourOf(found.index);
      const inside = std.smoothstep(-0.1, 0.12, found.inside);
      const vein = std.smoothstep(0.62, 0.82, rough.x + grain.x * 0.35) * std.exp(-back * 1.1);
      base = std.mix(base, colour * 0.5, vein * 0.75 * inside);
      glow = colour * std.exp(-(back - CANDLE_DEPTH) * 1.9) * 0.42 * inside;
    }
    let shine = d.f32(0.12);
    let sharp = d.f32(24);
    let front = d.f32(0);

    const whale = uniform.$.whale;
    const spot = d.vec2f(grid, back);
    if (
      whale.y > AWAY &&
      std.max(whaleTop(spot, whale), whaleTop(spot + d.vec2f(0, 0.12), whale)) > p.y - 0.12
    ) {
      const on = onWhale(spot, whale.x);
      const above = p.y - whale.y;
      const belly = std.smoothstep(0.52, 0.4, above + on.x * 0.25);
      const groove = std.smoothstep(0.25, 0.45, std.abs(std.fract(above * 6) - 0.5));
      base = std.mix(SKIN * (0.8 + grain.x * 0.5), BELLY * (1 - groove * 0.22), belly);
      // Its bulk fades into the depth
      base = std.mix(base, SKIN * 0.4, std.smoothstep(-0.05, -0.5, above));
      // An eye on the side that faces the glass, looking worried
      const eye = d.vec2f(on.x * 2.55 + 1.52, above - 0.62);
      const around = std.length(eye);
      if (on.y < 0) {
        base = std.mix(base, d.vec3f(1.7), std.smoothstep(0.2, 0.185, around));
        const pupil = std.length(eye - d.vec2f(0.03, -0.025));
        base = std.mix(base, d.vec3f(0.004), std.smoothstep(0.11, 0.095, pupil));
        const spark = std.length(eye - d.vec2f(0.0, 0.03));
        base = std.mix(base, d.vec3f(2.4), std.smoothstep(0.04, 0.03, spark));
        const smile = std.abs(above - 0.18 - (on.x + 0.85) ** 2 * 1.6);
        const lip = std.smoothstep(0.035, 0.015, smile) * std.step(on.x, -0.45);
        base = std.mix(base, SKIN * 0.12, lip);
      }
      glow = d.vec3f();
      front = d.f32(1);
      shine = 0.6;
      sharp = 70;
    } else if (back < CANDLE_DEPTH + 0.02 && found.index >= 0 && found.inside > -0.02) {
      const down = std.max(ground.candles.$[found.index].top - p.y, 0);
      const lid = glass(found.index, found.inside, down);
      return std.min(lid * (0.55 + 0.35 * lights.x + 0.15 * lights.y), d.vec3f(1));
    }

    base *= 1 - 0.5 * wet;
    const facing = std.saturate(std.dot(n, MOON));
    const half = std.normalize(MOON + toEye);
    const gleam = std.saturate(std.dot(n, half)) ** (sharp * (1 + wet * 3));
    const open = lights.y * lights.y;
    const rim = (1 - std.saturate(std.dot(n, toEye))) ** 3;
    const sky = SKYLIGHT * (0.45 + 0.55 * n.y) * open;
    let colour =
      base * (MOONLIGHT * facing * lights.x + sky) + glow * (0.35 + 0.65 * open) * base * 6;
    // The screen itself lights what looks out of it
    colour += base * d.vec3f(0.5, 0.62, 0.7) * front * std.saturate(std.dot(n, toEye) + 0.25);
    colour += glow * 0.12 + SKYLIGHT * rim * 0.12 * open;
    colour += MOONLIGHT * gleam * lights.x * (shine + wet * 0.08) * facing;
    return std.min(colour, d.vec3f(3));
  };

  /** What is seen from `p` in the water along `way`: the ground, through all the water before it. */
  const through = (p: d.v3f, way: d.v3f, toEye: d.v3f) => {
    'use gpu';
    let far = d.f32(0);
    let step = d.f32(0.05);
    let at = d.vec3f(p);
    let last = d.f32(0);
    let hit = d.f32(0);
    let over = d.f32(0);
    for (let i = 0; i < THROUGH; i++) {
      last = far;
      far += step;
      step *= 1.4;
      at = p + way * far;
      const here = heightAt(at);
      const under = here.x - at.y;
      if (under > 0) {
        // Back to where the ray met the ground
        far = std.mix(last, far, over / (over + under));
        at = p + way * far;
        hit = 1;
        break;
      }
      over = -under;
      if (at.z > 0 || (at.y > here.x + here.y && way.y > 0)) {
        break;
      }
    }
    const uv = gridAt(at.x, std.min(at.z, -0.01));
    const lights = skin.lightAt(uv);
    let colour = d.vec3f();
    if (hit > 0) {
      const field = skin.fieldAt(uv);
      // Ripples above gather the moonlight into threads
      const drift = d.vec2f(uniform.$.time * 0.05, uniform.$.time * -0.035);
      const one = ground.grainLevel(d.vec2f(at.x, at.z) * 0.32 + drift, 1).w;
      const two = ground.grainLevel(d.vec2f(at.z, at.x) * 0.27 - drift, 1).w;
      const threads =
        std.smoothstep(0.075, 0, one + two * 0.6) *
        std.exp(-field.y * 1.3) *
        std.smoothstep(0.02, 0.3, field.y);
      colour = rock(at, uv, d.f32(1), toEye) * (1 + threads * 5 * lights.x);
      colour += d.vec3f(0.1, 0.5, 0.5) * threads * (0.12 + 0.5 * lights.x);
    }
    const kept = std.exp(ABSORB * -far);
    const lit = 0.4 + 0.75 * lights.x;
    const body =
      std.mix(SHALLOW, DEEP, 1 - std.exp(-far * 1.15)) *
      (1 - std.exp(-far * far * 18)) *
      (1 - std.exp(-far * 2.6));
    return d.vec4f(colour * kept + body * lit, far);
  };

  /** What the water's surface mirrors along `way`. */
  const mirror = (p: d.v3f, way: d.v3f) => {
    'use gpu';
    let step = d.f32(0.08);
    let at = p + way * 0.05;
    for (let i = 0; i < MIRROR; i++) {
      at += way * step;
      step *= 1.55;
      if (-at.z > DEPTH || at.z > 0) {
        break;
      }
      const uv = gridAt(at.x, at.z);
      const here = skin.fieldAt(uv);
      if (here.x > at.y) {
        const found = ground.candleAt(at.x / (1 - at.z * FLARE));
        let colour = ROCK * 0.35 * skin.lightAt(uv).y;
        if (-at.z < CANDLE_DEPTH + 0.1 && found.index >= 0) {
          colour = colourOf(found.index) * 0.6;
        }
        return colour;
      }
    }
    return skyAlong(way);
  };

  /** The surface of the water at `p`, over ground at `uv`. */
  const surface = (p: d.v3f, uv: d.v2f, field: d.v4f, toEye: d.v3f) => {
    'use gpu';
    const slopes = skin.slopeAt(uv);
    const look = skin.skinAt(uv);
    const speed = std.length(field.zw);
    // Ripples ride the current: two copies take turns, so neither stretches far
    const time = uniform.$.time;
    const turn = std.fract(time * 0.9);
    const other = std.fract(time * 0.9 + 0.5);
    const flow = field.zw * 0.55;
    // Down a steep face they run with the height, so they do not stretch there
    const spot = d.vec2f(p.x, p.y * 0.7 - p.z);
    const one = ground.grainLevel((spot - flow * turn) * 0.5, spot.y * 0.3);
    const two = ground.grainLevel((spot - flow * other) * 0.5 + 0.37, spot.y * 0.3);
    const blend = std.abs(turn * 2 - 1);
    const ripple = std.mix(one, two, blend);
    const calm = std.smoothstep(0.0, 0.35, field.y);
    const rough = (0.012 + 0.03 * std.saturate(speed * 0.6)) * (0.35 + 0.65 * calm);
    const tilt = d.vec2f(slopes.x, slopes.y) * 0.8 + ripple.yz * rough;
    const n = std.normalize(d.vec3f(-tilt.x, 1, tilt.y));

    const cosine = std.saturate(std.dot(n, toEye));
    const fresnel = 0.02 + 0.98 * (1 - cosine) ** 5;
    const down = std.refract(toEye * -1, n, 1 / 1.33);
    const seen = through(p, down, toEye);
    const mirrored = mirror(p, std.reflect(toEye * -1, n));
    let colour = std.mix(seen.xyz, mirrored, std.saturate(fresnel * 2.2) * (0.35 + 0.65 * calm));

    const lights = skin.lightAt(uv);
    const half = std.normalize(MOON + toEye);
    const glint = std.saturate(std.dot(n, half));
    // Moonlight breaks up on the ripples, and hardly shows on a film over rock
    const broken = std.smoothstep(-0.1, 0.25, ripple.x);
    const shining = std.min(glint ** 700 * 12 * broken + glint ** 90 * 0.14, 1.1);
    colour += MOONLIGHT * shining * lights.x * (0.03 + 0.97 * calm);

    // A bright line where it meets the rock
    const level = std.smoothstep(0.4, 0.12, std.length(slopes.xy));
    // Shallows of a pool keep the colour of water up to its edge; films on rock have none
    colour += SHALLOW * level * std.exp(-field.y * 4) * (0.12 + 0.26 * lights.x);
    const shelf = std.length(slopes.xy - slopes.zw);
    const ashore = field.y / std.max(shelf, 0.02);
    const rim = std.smoothstep(0.06, 0.025, ashore) * std.smoothstep(2, 0.9, shelf) * level;
    colour +=
      d.vec3f(0.12, 0.62, 0.7) * rim * std.saturate(1.2 - speed * 0.8) * (0.08 + 0.22 * lights.x);

    // Foam breaks into lace as it thins
    const lace = std.mix(one.w, two.w, blend);
    const thick = look.x + std.smoothstep(0.05, 0.01, field.y) * std.saturate(speed * 0.5) * 0.5;
    const foam = std.smoothstep(0.02, 0.5, thick - lace * 1.5 - 0.06);
    colour = std.mix(colour, FOAM * (0.42 + 0.75 * lights.x), foam * 0.92);
    return colour;
  };

  return { rock, through, surface, glass, colourOf };
}

export type Look = ReturnType<typeof createLook>;
