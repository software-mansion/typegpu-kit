import { cameras, passes, pipelines } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std } from 'typegpu';
import type { Ground } from './ground.ts';
import { DUSK, SKY_HIGH, SKY_LOW, type Look } from './look.ts';
import type { Skin } from './skin.ts';
import { AMBER, cover, hex, landAt, LAYER, NIGHT, type StageView, WIDTH } from './stage.ts';

/** Rows of cells behind the glass drawn at full detail, for the edges of the candles. */
const NEAR_ROWS = 32;
/** Cells across a triangle behind them: slopes and shores come from textures, by the pixel. */
const COARSE = 4;
/** Heights between lines of the price grid. */
const GRID = 0.8;
const MEAN = hex('#7c6cff');
const CHALK = hex('#8fa3c4');
/** Top of the cut face, above every candle and wave. */
const TOP = 6;

const Point = d.struct({ position: d.vec4f, world: d.vec3f, uv: d.vec2f });
const Face = d.struct({ position: d.vec4f, at: d.vec2f });

const gridLine = (y: number, thin: number) => {
  'use gpu';
  const off = std.abs(std.fract(y / GRID + 0.5) - 0.5) * GRID;
  return cover(off - thin * 0.5, thin);
};

/** The relief, the sky behind it and the cut face in front, which is the chart. */
export function createLand(stage: StageView, ground: Ground, skin: Skin, look: Look) {
  const { uniform } = stage;
  const { columns, rows } = ground;
  const cell = WIDTH / columns;
  const nearRows = Math.min(NEAR_ROWS, rows / 4);

  /** A sheet of triangles over the grid, a strip a row, whose cells are `step` of the solver's. */
  const sheet = (step: number, from: number, to: number) => {
    const across = columns / step;
    const down = (to - from) / step;
    return passes.drawing({
      label: step === 1 ? 'near land' : 'far land',
      Vertex: Point,
      primitive: { topology: 'triangle-strip' },
      draw: (pass) => pass.draw((across + 1) * 2, down),
      at: (vertex, row) => {
        'use gpu';
        const column = std.min(std.intdiv(vertex, 2) * step, columns - 1);
        const line = std.min((row + (vertex % 2)) * step + from, rows - 1);
        const at = d.vec2i(d.i32(column), d.i32(line));
        const field = skin.load(at);
        let uv = (d.vec2f(at) + 0.5) / d.vec2f(columns, rows);
        // The front row comes up to the glass, and the outer ones to the edges
        if (line === 0) {
          uv = d.vec2f(uv.x, 0);
        }
        const spot = landAt(uv);
        const deep = std.select(d.f32(0), field.y, field.y > 0.003);
        const world = d.vec3f(spot.x, field.x + deep, spot.y);
        return Point({ position: cameras.toClip(world), world, uv });
      },
      pixelOf: ({ world, uv }) => {
        'use gpu';
        const field = skin.fieldAt(uv);
        const toEye = std.normalize(uniform.$.eye - world);
        // A crisp shore: a thin dark line of wet rock, then water
        const shore = std.smoothstep(0.004, 0.011, field.y);
        let colour = d.vec3f();
        if (shore < 1) {
          colour = look.rock(world, uv, skin.skinAt(uv).y, toEye);
        }
        if (shore > 0) {
          colour = std.mix(colour, look.surface(world, uv, field, toEye), shore);
        }
        // Night air between the ridges
        const haze = 1 - std.exp(-std.max(-world.z - 2, 0) * 0.075);
        colour = std.mix(colour, SKY_LOW * 0.42, haze * 0.6);
        return d.vec4f(std.mix(NIGHT, colour, std.smoothstep(0, 0.25, uniform.$.lift)), 1);
      },
    });
  };

  const sky = passes.drawing({
    ...passes.fullScreen,
    label: 'sky',
    only: 'color',
    depthStencil: LAYER,
    pixelOf: ({ uv }) => {
      'use gpu';
      const size = uniform.$.size;
      const origin = uniform.$.origin;
      const scale = uniform.$.scale;
      const lift = uniform.$.lift;
      const at = (uv * size - origin) * d.vec2f(scale, -scale);
      const up = std.saturate((origin.y - uv.y * size.y) / origin.y);
      let colour = std.mix(SKY_LOW * 0.55, SKY_HIGH * 0.7, std.smoothstep(0.62, 0.98, up));
      // The moon the price is always going to comes up behind the ridge
      const middle = d.vec2f(uniform.$.moon.x, uniform.$.moon.y);
      const off = std.length(at - middle);
      const radius = uniform.$.moon.z;
      const grain = ground.grainAt((at - middle) * 0.11 + 0.3);
      const seas = std.smoothstep(-0.12, 0.2, grain.x) * 0.3 + 0.7;
      const disc = cover(off - radius, scale / uniform.$.pixelRatio);
      colour *= 0.25 + 0.75 * std.smoothstep(0.35, 0.68, up);
      colour += DUSK * (std.exp(-std.max(off - radius, 0) * 0.95) * 0.34) * (1 - disc);
      colour = std.mix(colour, d.vec3f(1.25, 1.06, 0.84) * seas, disc);
      colour = std.mix(NIGHT, colour, lift * lift);
      const lines =
        gridLine(at.y, scale) + cover(std.abs(std.fract(at.x / 2) - 0.5) * 2 - scale * 0.5, scale);
      colour += CHALK * std.saturate(lines) * 0.045 * (1 - lift * 0.6) * std.step(0, at.y);
      return d.vec4f(colour, 1);
    },
  });

  /** The average of the last few prices. */
  const meanAt = (x: number) => {
    'use gpu';
    return (ground.priceAt(x) + ground.priceAt(x - 0.8) + ground.priceAt(x - 1.6)) / 3;
  };

  /** The chart itself: candles in section, the water behind the glass, and the support line. */
  const face = passes.drawing({
    label: 'cut face',
    Vertex: Face,
    blend: pipelines.blend.over,
    depthStencil: LAYER,
    draw: (pass) => pass.draw(6),
    at: (vertex) => {
      'use gpu';
      const right = vertex === 1 || vertex === 3 || vertex === 4;
      const high = vertex === 2 || vertex === 4 || vertex === 5;
      const at = d.vec2f(
        std.select(d.f32(-WIDTH / 2), d.f32(WIDTH / 2), right),
        std.select(d.f32(0), d.f32(TOP), high),
      );
      return Face({ position: cameras.toClip(d.vec3f(at, 0)), at });
    },
    pixelOf: ({ at }) => {
      'use gpu';
      const lift = uniform.$.lift;
      const scale = uniform.$.scale;
      const support = uniform.$.support;
      const broken = uniform.$.broken;
      const hot = uniform.$.hot;
      const time = uniform.$.time;
      const thin = scale / uniform.$.pixelRatio;
      const uv = d.vec2f(at.x / WIDTH + 0.5, 0.5 / rows);
      const field = skin.fieldAt(uv);
      const top = field.x;
      const level = top + field.y;
      const p = d.vec3f(at, 0);
      const toEye = std.normalize(uniform.$.eye - p);
      const found = ground.candleAt(at.x);
      const lifted = std.smoothstep(0, 0.4, lift);

      // The cut rock: an area under the prices while flat, beds of stone once lit
      let colour = d.vec3f(NIGHT);
      let alpha = d.f32(0);
      const inRock = cover(at.y - top, thin);
      const grain = ground.grainAt(at * 0.45);
      const rough = ground.roughAt(d.vec2f(uv.x, at.y / 9 + 0.1));
      const bed = at.y * 2.6 + rough.y * 1.7 + rough.w * 1.5;
      const line = std.smoothstep(0.36, 0.5, std.abs(std.fract(bed) - 0.5));
      const deep = std.saturate(at.y / std.max(top, 0.3));
      let stone = std.mix(hex('#0d1119'), hex('#252c3a'), deep * deep);
      stone += d.vec3f(0.018, 0.022, 0.032) * (line * 1.6 + grain.x * 0.6);
      stone += SKY_LOW * std.exp(std.min(at.y - top, 0) * 14) * 0.18;
      const flat = NIGHT + CHALK * gridLine(at.y, scale) * 0.045 + SKY_LOW * deep * deep * 0.09;
      colour = std.mix(flat, stone, lifted);
      // Nothing lies under prices still to come, until it proves to be land
      const past = std.step(ground.candles.$[0].end + 0.1, at.x);
      alpha = inRock * (1 - past * (1 - lifted));

      // Water behind the glass
      if (at.y > top - thin && at.y < level + thin * 8 && field.y > 0.004) {
        const ray = std.refract(toEye * -1, d.vec3f(0, 0, 1), 1 / 1.33);
        const seen = look.through(p, ray, toEye);
        const inWater = cover(at.y - level, thin) * (1 - inRock);
        const skinLine = std.exp(-std.abs(level - at.y) / (thin * 2.4));
        let water = seen.xyz * 1.08 + d.vec3f(0.35, 0.95, 1.0) * skinLine * 0.75;
        water += d.vec3f(0.03, 0.2, 0.22) * std.exp(std.min(at.y - level, 0) * 5);
        colour = std.mix(colour, water, inWater / std.max(inWater + inRock, 1e-4));
        alpha = std.max(alpha, inWater);
      }

      // The average shows while it is only a chart
      if (lift < 0.3 && at.x < ground.candles.$[0].end) {
        const mean = meanAt(at.x);
        const steep = (meanAt(at.x + 0.05) - mean) / 0.05;
        const lean = std.sqrt(1 + steep * steep);
        const average = cover(std.abs(at.y - mean) / lean - scale * 0.8, thin);
        const plainly = average * (1 - std.smoothstep(0, 0.25, lift)) * 0.85;
        colour = std.mix(colour, MEAN, plainly);
        alpha = std.max(alpha, plainly);
      }

      // Candles
      if (found.index >= 0) {
        const candle = ground.candles.$[found.index];
        const sink = 1 - uniform.$.crash * 0.62 * (1 - candle.live);
        const high = candle.top * sink;
        const low = candle.bottom * sink;
        const middle = d.vec2f(candle.x, (high + low) / 2);
        const half = d.vec2f(candle.half, std.max((high - low) / 2, 0.03));
        const body = sdRoundedBox2d(at - middle, half, 0.03);
        const wick = std.max(
          std.abs(at.x - candle.x) - 0.022,
          std.max(at.y - candle.high * sink, candle.low * sink - at.y),
        );
        const plain = look.colourOf(found.index);
        const facet = std.smoothstep(-0.2, 0.2, (at.x - candle.x) / candle.half + 0.25);
        const inner = look.glass(found.index, std.max(-body, 0), std.max(high - at.y, 0));
        const lit = inner * (1.05 + 0.35 * facet);
        const paint = std.mix(plain, lit, lifted);
        const wicked = cover(wick, thin);
        colour = std.mix(colour, std.mix(plain, plain * 1.3, lifted), wicked);
        const covered = cover(body, thin);
        colour = std.mix(colour, paint, covered);
        alpha = std.max(alpha, std.max(wicked, covered));
      }

      // The pane that holds the water, up to the support line
      const pane = cover(at.y - support, thin) * (1 - alpha) * (1 - broken) * lifted;
      const sheen = std.smoothstep(0.985, 1, std.sin((at.x - at.y * 0.55) * 1.3));
      colour = std.mix(
        d.vec3f(0.3, 0.55, 0.65),
        colour,
        std.saturate(alpha / std.max(alpha + pane * 0.06, 1e-4)),
      );
      alpha = std.max(alpha, pane * (0.05 + 0.05 * sheen));
      const off = at.y - support;
      const dash = std.step(std.fract(at.x * 3.6 + time * 0.15), 0.62);
      const rail =
        cover(std.abs(off) - scale * (0.9 + hot * 0.7), thin) * std.max(dash, lifted * 0.75);
      const halo = std.exp(-std.abs(off) * 24) * (0.1 + 0.3 * hot);
      const shown = (rail + halo * lifted) * (1 - broken);
      colour = std.mix(colour, AMBER * (1 + hot * 1.6), std.saturate(shown));
      alpha = std.max(alpha, std.saturate(shown));
      return d.vec4f(colour * alpha, alpha);
    },
  });

  return {
    sky,
    near: sheet(1, 0, nearRows),
    far: sheet(COARSE, nearRows - COARSE, rows),
    face,
    cell,
  };
}
