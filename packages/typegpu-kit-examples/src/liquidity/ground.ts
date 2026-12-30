import { perlin2d } from '@typegpu/noise';
import {
  d,
  std,
  tgpu,
  type TgpuCommandEncoder,
  type TgpuComputePass,
  type TgpuRoot,
} from 'typegpu';
import { type Market, SLOT, SLOTS } from './market.ts';
import { CANDLE_DEPTH, DEPTH, type StageView, WIDTH } from './stage.ts';
import { whaleTop } from './whale.ts';

/** Share of its slot a candle fills, and the width of its wick in world units. */
const BODY = 0.66;
const WICK = 0.055;
/** Width of the candle that crashes, in slots. */
const GIANT = 1.9;
/** Gradient cells across a tile of the fine noise, and its texels. */
const CELLS = 16;
const GRAIN = 512;

export const Candle = d.struct({
  /** Top and bottom of the body, and ends of the wick, as heights. */
  top: d.f32,
  bottom: d.f32,
  high: d.f32,
  low: d.f32,
  /** Middle of the body, which the land behind follows. */
  mid: d.f32,
  /** 1 for a rise, -1 for a fall, 0 for a slot still to come. */
  way: d.f32,
  /** World x of its middle and half its width. */
  x: d.f32,
  half: d.f32,
  volume: d.f32,
  /** Glow of the live candle. */
  live: d.f32,
  /** World x of the right side of the live candle, past which nothing has happened yet. */
  end: d.f32,
  /** Fills the stride a uniform array needs. */
  pad: d.f32,
});

/** The candle nearest a point of the chart, and how far inside its sides the point lies. */
export const Found = d.struct({ index: d.i32, inside: d.f32 });

/**
 * The relief: the candles in front, and behind them a land whose valleys start at the chart's dips.
 * Its heights are worked out again each frame, since the market never stops.
 */
export function createGround(
  root: TgpuRoot,
  stage: StageView,
  size: { columns: number; rows: number },
) {
  const { columns, rows } = size;
  const candles = root.createUniform(d.arrayOf(Candle, SLOTS + 1));
  const written = Array.from({ length: SLOTS + 1 }, () => ({
    top: 0,
    bottom: 0,
    high: 0,
    low: 0,
    mid: 0,
    way: 0,
    x: 0,
    half: 0,
    volume: 0,
    live: 0,
    end: 0,
    pad: 0,
  }));

  const heights = root
    .createTexture({ size: [columns, rows], format: 'r32float' })
    .$usage('storage', 'sampled');
  const old = root.createTexture({ size: [columns, rows], format: 'r32float' }).$usage('sampled');
  const writing = heights.createView(d.textureStorage2d('r32float', 'write-only'));
  const rough = root
    .createTexture({ size: [columns / 2, rows / 2], format: 'rgba16float' })
    .$usage('storage', 'sampled');
  const roughWriting = rough.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const roughReading = rough.createView(d.texture2d(d.f32));
  const grain = root
    .createTexture({ size: [GRAIN, GRAIN], format: 'rgba16float', mipLevelCount: 8 })
    .$usage('storage', 'sampled', 'render');
  const grainWriting = grain.createView(d.textureStorage2d('rgba16float', 'write-only'), {
    mipLevelCount: 1,
  });
  const grainReading = grain.createView(d.texture2d(d.f32));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const tiled = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    addressModeU: 'repeat',
    addressModeV: 'repeat',
    maxAnisotropy: 4,
  });

  const { uniform } = stage;

  const candleAt = (x: number) => {
    'use gpu';
    let index = d.i32(-1);
    let inside = d.f32(-9);
    const near = d.i32(std.floor((x - candles.$[0].x) / SLOT + 0.5));
    for (let i = std.max(near - 1, 0); i <= std.min(near + 1, SLOTS); i++) {
      const candle = candles.$[i];
      const edge = candle.half - std.abs(x - candle.x);
      if (candle.way !== 0 && edge > inside) {
        inside = edge;
        index = i;
      }
    }
    return Found({ index, inside });
  };

  /** The price at `x`, smoothed over the candles beside it. */
  const priceAt = (x: number) => {
    'use gpu';
    const at = (x - candles.$[0].x) / SLOT;
    const near = d.i32(std.floor(at));
    let sum = d.f32(0);
    let weights = d.f32(0);
    for (let i = near - 1; i <= near + 2; i++) {
      const off = at - d.f32(i);
      const weight = std.exp(-off * off * 1.7);
      sum += candles.$[std.clamp(i, 0, SLOTS)].mid * weight;
      weights += weight;
    }
    return sum / weights;
  };

  /** Ridges, bumps and bends of the land, baked once. */
  const roughen = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const at = (d.vec2f(gid.xy) + 0.5) / d.vec2f(columns / 2, rows / 2);
    const p = at * d.vec2f(WIDTH, DEPTH);
    const bend = d.vec2f(perlin2d.sample(p * 0.5 + 7.3), perlin2d.sample(p * 0.5 + 31.7));
    let ridge = d.f32(0);
    let bumps = d.f32(0);
    let q = p * 0.52 + bend * 0.55;
    let share = d.f32(0.5);
    let carry = d.f32(1);
    for (let i = 0; i < 6; i++) {
      const n = perlin2d.sample(q);
      const sharp = 1 - std.abs(n) * 1.9;
      const fold = std.max(sharp, 0) * std.max(sharp, 0) * carry;
      ridge += fold * share;
      carry = std.saturate(fold * 1.6);
      bumps += n * share;
      q = d.vec2f(q.x * 1.62 + q.y * 1.17, q.y * 1.62 - q.x * 1.17) + 3.1;
      share *= 0.5;
    }
    const meander = perlin2d.sample(d.vec2f(p.x * 0.16, p.y * 0.42) + 51.3);
    std.textureStore(roughWriting.$, gid.xy, d.vec4f(ridge, bumps, meander, bend.x));
  });

  /** A tile of fine noise: its value, its slope and the cells that foam breaks into. */
  const cache = perlin2d.staticCache({ root, size: d.vec2u(CELLS, CELLS) });
  const speckle = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const at = ((d.vec2f(gid.xy) + 0.5) / GRAIN) * CELLS;
    let value = d.f32(0);
    let slope = d.vec2f();
    let lace = d.f32(1);
    let share = d.f32(0.5);
    let scale = d.f32(1);
    for (let i = 0; i < 4; i++) {
      const n = perlin2d.sampleWithGradient(at * scale + d.f32(i) * 3);
      value += n.x * share;
      slope += n.yz * share * scale;
      lace = std.min(lace, std.abs(n.x) + d.f32(i) * 0.05);
      share *= 0.5;
      scale *= 2;
    }
    std.textureStore(grainWriting.$, gid.xy, d.vec4f(value, slope, lace));
  });

  /** Bare rock where the market has yet to go. */
  const unwritten = (x: number, n: d.v2f) => {
    'use gpu';
    const past = std.smoothstep(0, 0.9, x - candles.$[0].end - 0.1);
    return past * ((n.x - 0.35) * 0.9 + n.y * 0.5) * uniform.$.lift;
  };

  const heightOf = (x: number, z: number) => {
    'use gpu';
    const at = d.vec2f(x / WIDTH + 0.5, z / DEPTH);
    const n = std.textureSampleLevel(roughReading.$, smooth.$, at, 0);
    const back = std.saturate(z / DEPTH);
    const lift = uniform.$.lift;
    const crash = uniform.$.crash;

    // Valleys wind on their way back, and what lies between them grows into peaks
    const price = priceAt(x + n.z * 2.6 * back);
    const far = 0.75 + 2.7 * std.smoothstep(0.75, 2.5, price);
    let land = std.mix(price - 0.18, far, std.smoothstep(1.2, 5.2, z));
    land += z * 0.1 + z * z * 0.014;
    const high = std.smoothstep(0.2, 2.2, land - z * z * 0.014 - 0.7);
    land += (n.x - 0.45) * (0.3 + 1.5 * back) * (0.16 + high) + n.y * 0.12;
    // The rim that nothing runs over
    land += std.smoothstep(DEPTH - 0.6, DEPTH, z) * (0.35 + n.x * 0.6);
    // The market takes the land down with it, tilting it towards the viewer
    land = std.mix(land, land * 0.42 + z * 0.2 - 0.2, crash);
    // It comes up from the front to the back
    const risen = std.smoothstep(0, 1, lift * 1.7 - back * 0.7 + n.y * 0.25);
    land = std.mix(d.f32(0.05), land, risen);

    const gap = std.mix(price - 0.42, (price - 0.42) * 0.25, crash) + unwritten(x, n.xy);
    if (z > CANDLE_DEPTH) {
      return std.mix(gap, land, std.smoothstep(CANDLE_DEPTH, CANDLE_DEPTH + 0.5, z));
    }
    const found = candleAt(x);
    if (found.index < 0) {
      return gap;
    }
    const candle = candles.$[found.index];
    if (found.inside < 0) {
      return gap;
    }
    // History falls over, but the candle that did it stands
    const sink = 1 - crash * 0.62 * (1 - candle.live);
    const wick = std.abs(x - candle.x) < WICK / 2 && std.abs(z - CANDLE_DEPTH / 2) < 0.05;
    return std.select(candle.top, candle.high, wick) * sink;
  };

  const raise = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const at = (d.vec2f(gid.xy) + 0.5) / d.vec2f(columns, rows);
    const x = (at.x - 0.5) * WIDTH;
    const z = at.y * DEPTH;
    // The whale lies on the bottom, and the water makes way for it
    const whale = whaleTop(d.vec2f(x, z), uniform.$.whale);
    const height = std.max(heightOf(x, z), whale);
    std.textureStore(writing.$, gid.xy, d.vec4f(height, 0, 0, 1));
  });

  const roughening = root.createComputePipeline({ compute: roughen });
  const speckling = root.pipe(cache.inject()).createComputePipeline({ compute: speckle });
  const raising = root.createComputePipeline({ compute: raise });
  let baked = false;

  return {
    columns,
    rows,
    heights,
    /** The heights of the frame before. */
    old,
    candles,
    candleAt,
    priceAt,
    /** The fine noise at `uv`, one tile a unit: its value, slope and foam cells. */
    grainAt: (uv: d.v2f) => {
      'use gpu';
      return std.textureSample(grainReading.$, tiled.$, uv);
    },
    /** As `grainAt`, where pixels branch. */
    grainLevel: (uv: d.v2f, level: number) => {
      'use gpu';
      return std.textureSampleLevel(grainReading.$, tiled.$, uv, d.f32(level));
    },
    roughAt: (uv: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(roughReading.$, smooth.$, uv, 0);
    },
    /** Bakes the noise. Call it once, after compiling. */
    bake() {
      if (baked) return;
      baked = true;
      const encoder = root.createCommandEncoder();
      const pass = encoder.beginComputePass();
      roughening.with(pass).dispatchWorkgroups(columns / 16, rows / 16);
      speckling.with(pass).dispatchWorkgroups(GRAIN / 8, GRAIN / 8);
      pass.end();
      encoder.submit();
      grain.generateMipmaps();
    },
    write({ candles: list, scroll }: Market, crash: number) {
      const last = list.at(-1)!;
      written.forEach((slot, i) => {
        const candle = list[i];
        slot.x = (i + 0.5 - scroll) * SLOT - WIDTH / 2;
        const shown = candle ?? last;
        const { open, close, grown } = shown;
        const giant = candle?.fell ? crash : 0;
        slot.top = Math.max(open, close, Math.min(open, close) + 0.05) * (0.4 + 0.6 * grown);
        slot.bottom = Math.min(open, close) * (0.4 + 0.6 * grown);
        slot.high = shown.high * (0.4 + 0.6 * grown);
        slot.low = shown.low;
        slot.mid = candle ? (open + close) / 2 : close;
        if (giant) slot.mid += (close - slot.mid) * giant;
        slot.way = candle ? (close >= open ? 1 : -1) : 0;
        slot.half = (SLOT * (BODY + (GIANT - BODY) * giant)) / 2;
        slot.volume = shown.volume * grown;
        slot.live = candle === last || giant > 0 ? 1 : 0;
      });
      const live = written[list.length - 1]!;
      written[0]!.end = live.x + live.half;
      candles.write(written);
    },
    /** Keeps the last heights of the first rows. Call it before `record`, outside passes. */
    keep(encoder: TgpuCommandEncoder, kept: number) {
      root
        .unwrap(encoder)
        .copyTextureToTexture({ texture: root.unwrap(heights) }, { texture: root.unwrap(old) }, [
          columns,
          Math.min(kept, rows),
        ]);
    },
    record(pass: TgpuComputePass) {
      raising.with(pass).dispatchWorkgroups(Math.ceil(columns / 8), Math.ceil(rows / 8));
    },
  };
}

export type Ground = ReturnType<typeof createGround>;
