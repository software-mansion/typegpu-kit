// The matcher: for every cell, the glyph whose ink is laid out most like the picture under it

import { bindings, type Scope } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import {
  d,
  std,
  tgpu,
  type TgpuComputePass,
  type TgpuMutable,
  type TgpuReadonly,
  type TgpuUniform,
} from 'typegpu';
import { ACROSS, CANDIDATES, DOWN, FIRST_CURSE, FIRST_MARK, Shape } from './alphabet.ts';
import { AIR, FINE, STAGE, type createStage, type Sampler } from './stage.ts';
import { Cell, PARTS, spotOf, tileOf, type Tile, type Tiles } from './tiles.ts';

const WORKGROUP = 64;
const SIZE = d.vec2f(...STAGE);
/** Regions read for a cell: its own and the ones round it. */
const WIDE = ACROSS + 2;
const HIGH = DOWN + 2;
/** The dimmest cell that gets a glyph. */
const FAINT = 0.07;

export const Match = d.struct({
  /** The exponents that push a cell's regions apart, against its neighbours and in itself. */
  edges: d.f32,
  /** How much a cell of even light prefers the letter its speaker's sentence has there. */
  words: d.f32,
  /** How much worse a letter fits that the sentence does not have. */
  foreign: d.f32,
  /** How much better a glyph must fit than the one shown to replace it. */
  hold: d.f32,
  /** The contrast inside a cell that splits it into quarters. */
  split: d.f32,
});

/** The first and the last texel of a tile's picture, past which its neighbours' begin. */
const boundsOf = (tile: d.InferGPU<typeof Tile>) => {
  'use gpu';
  const size = d.vec2f(d.f32(tile.columns - 1) * ACROSS, d.f32(tile.rows) * DOWN) * FINE;
  return d.vec4f(tile.stage + 0.5, tile.stage + size - 0.5);
};

/** Matches the cells of `tiles` to `stage`, spelling `letters` where the picture has no say. */
export function createMatcher(
  root: Scope,
  options: {
    readonly tiles: TgpuUniform<typeof Tiles>;
    readonly cells: TgpuMutable<d.WgslArray<typeof Cell>>;
    readonly shapes: TgpuReadonly<d.WgslArray<typeof Shape>>;
    /** Every line there is to say, one glyph index a letter. */
    readonly letters: TgpuReadonly<d.WgslArray<d.U32>>;
    readonly stage: ReturnType<typeof createStage>;
    readonly sampler: Sampler;
  },
) {
  const { tiles, cells, shapes, letters, stage, sampler: linear } = options;
  const match = root.createUniform(Match);
  /** Instances in use. */
  const count = root.createUniform(d.u32);
  const shared = bindings.share(root, [stage.ink, stage.form]);
  const tileAt = tileOf(tiles);

  const formAt = (texel: d.v2f) => {
    'use gpu';
    return std.textureSampleLevel(stage.form.$, linear.$, texel / SIZE, 0).xy;
  };

  /**
   * Whether the cell whose picture starts at `start` holds more than one glyph can say: a feature,
   * or an edge inside the body.
   */
  const splitAt = (tile: d.InferGPU<typeof Tile>, start: d.v2f) => {
    'use gpu';
    const bounds = boundsOf(tile);
    let feature = d.f32(0);
    let solid = d.f32(AIR);
    let darkest = d.f32(1);
    let lightest = d.f32(0);
    for (let i = d.u32(0); i < ACROSS * DOWN; i++) {
      const from = d.vec2f(d.f32(i % ACROSS), d.f32(std.intdiv(i, ACROSS))) + 0.5;
      const uv = std.clamp(start + from * FINE, bounds.xy, bounds.zw) / SIZE;
      const seen = std.textureSampleLevel(stage.ink.$, linear.$, uv, 0).w;
      const form = std.textureSampleLevel(stage.form.$, linear.$, uv, 0).xy;
      const lit = form.x;
      solid = std.max(solid, form.y);
      feature += std.saturate(1 - std.abs(seen - 0.5) * 4);
      darkest = std.min(darkest, lit);
      lightest = std.max(lightest, lit);
    }
    // What hangs in the air stays whole, one glyph a flake
    return solid > AIR / 2 && (feature > 0.8 || lightest - darkest > match.$.split);
  };

  /** Matches part `index` of a tile, counted from its first cell. */
  const matchAt = (tile: d.InferGPU<typeof Tile>, index: number) => {
    'use gpu';
    const instance = tile.first + 1 + index;
    const spot = spotOf(tile, index);
    const corner = spot.corner;
    // A region's size in texels, of a whole cell or a quarter
    const grain = spot.size * FINE;
    const origin = tile.stage + corner * d.vec2f(ACROSS, DOWN) * FINE;
    const whole = index % PARTS === 0;

    // The light in each region of the cell, and of the cells round it
    const near = d.arrayOf(d.f32, WIDE * HIGH)();
    let height = d.f32(0);
    let brightest = d.f32(0);
    let total = d.f32(0);
    const bounds = boundsOf(tile);
    let solid = d.f32(AIR);
    for (let i = d.u32(0); i < WIDE * HIGH; i++) {
      const x = d.f32(i % WIDE) - 1;
      const y = d.f32(std.intdiv(i, WIDE)) - 1;
      const seen = formAt(std.clamp(origin + (d.vec2f(x, y) + 0.5) * grain, bounds.xy, bounds.zw));
      near[i] = seen.x;
      if (x >= 0 && x < ACROSS && y >= 0 && y < DOWN) {
        solid = std.max(solid, seen.y);
        height += seen.x * std.max(seen.y, 0);
        total += seen.x;
        brightest = std.max(brightest, seen.x);
      }
    }
    if (brightest < FAINT) {
      cells.$[instance] = Cell({ glyph: 0, tone: 0, ink: 0, height: 0 });
      return;
    }

    // The letter the sentence has here, once it has got this far from the mouth
    const middleAt = (corner + spot.size / 2) * tile.cell;
    const away = std.distance(middleAt, tile.mouth) / tile.rect.w;
    let line = d.vec2u(tile.line);
    let alphabet = d.vec2u(tile.own);
    let marks = (tile.muted & 1) === 1;
    if (away > tile.reach) {
      line = d.vec2u(tile.before);
      alphabet = d.vec2u(tile.owned);
      marks = (tile.muted & 2) === 2;
    }
    let said = line.y & 0xffff;
    if (!whole) {
      // Quarters are too small to spare a gap
      line.x += said;
      said = line.y >>> 16;
    }
    const wanted = letters.$[line.x + (spot.letter % std.max(said, 1))];
    // Regions darker than their neighbours outside the cell are pushed darker, so an edge that
    // grazes a cell still shows in it; then the cell is stretched to its own brightest region
    const own = d.arrayOf(d.f32, ACROSS * DOWN)();
    let most = d.f32(0);
    let least = d.f32(1);
    for (let i = d.u32(0); i < ACROSS * DOWN; i++) {
      const x = i % ACROSS;
      const at = x + 1 + (std.intdiv(i, ACROSS) + 1) * WIDE;
      let outside = near[at];
      if (x === 0) {
        outside = std.max(outside, near[at - 1]);
      }
      if (x === ACROSS - 1) {
        outside = std.max(outside, near[at + 1]);
      }
      if (i < ACROSS) {
        outside = std.max(outside, near[at - WIDE]);
      }
      if (i >= ACROSS * (DOWN - 1)) {
        outside = std.max(outside, near[at + WIDE]);
      }
      const value = std.pow(near[at] / std.max(outside, 0.001), match.$.edges) * outside;
      own[i] = value;
      most = std.max(most, value);
      least = std.min(least, value);
    }
    const power = match.$.edges;
    // Marks alone tell light from dark by how much they ink; letters do it by their weight
    const level = std.max(most, std.select(d.f32(0.001), d.f32(0.85), marks));
    const top = std.pow(d.vec4f(own[0], own[1], own[2], own[3]) / level, d.vec4f(power));
    const middle = std.pow(d.vec4f(own[4], own[5], own[6], own[7]) / level, d.vec4f(power));
    const bottom = std.pow(d.vec4f(own[8], own[9], own[10], own[11]) / level, d.vec4f(power));

    const even = std.pow(std.max(least, 0) / level, power);
    let want = std.smoothstep(0.1, 0.4, even) * match.$.words;
    if (marks) {
      want *= 0.05;
    }

    const shown = cells.$[instance].glyph;
    let first = d.u32(0);
    let last = d.u32(FIRST_CURSE);
    if (marks) {
      first = d.u32(FIRST_MARK);
      last = d.u32(CANDIDATES.length);
    }
    randf.seed(d.f32(spot.letter));
    let best = d.f32(1e3);
    let glyph = d.u32(0);
    for (let i = first; i < last; i++) {
      const shape = shapes.$[i];
      const a = top - shape.top;
      const b = middle - shape.middle;
      const c = bottom - shape.bottom;
      let miss = std.dot(a, a) + std.dot(b, b) + std.dot(c, c);
      if (shape.glyph === wanted) {
        miss -= want;
      }
      if (!marks && ((alphabet[i >>> 5] >>> (i & 31)) & 1) === 0) {
        miss += match.$.foreign;
      }
      if (!marks && i >= FIRST_MARK) {
        miss += match.$.foreign * 0.4;
      }
      // A little chance keeps an edge from repeating one letter all along it
      miss += randf.sample() * 0.7;
      if (shape.glyph === shown) {
        miss -= match.$.hold;
      }
      if (miss < best) {
        best = miss;
        glyph = shape.glyph;
      }
    }
    // Between words, even light keeps the gap
    if (wanted === 0 && even > 0.3 && whole && match.$.words > 0.5 && !marks) {
      glyph = 0;
    }

    if (solid < AIR / 2) {
      // A flake shows in the one cell it is in the middle of
      const core = std.max(near[WIDE * 2 + 2], near[WIDE * 3 + 2]);
      glyph = std.select(d.u32(0), tile.flake, core > 0.3);
    }

    // The ink of the lit part of the cell
    let ink = d.vec4f();
    let sum = d.f32(0);
    for (let i = d.u32(0); i < 4; i++) {
      const from = d.vec2f(0.5 + 2 * d.f32(i & 1), 1 + 2 * d.f32(i >>> 1));
      const texel = std.clamp(origin + from * grain, bounds.xy, bounds.zw);
      const lit = formAt(texel).x + 0.001;
      const color = std.textureSampleLevel(stage.ink.$, linear.$, texel / SIZE, 0);
      ink += color * lit;
      sum += lit;
    }
    // What the cell is part of, which neighbours must not blend into something else
    const center = std.clamp(origin + (d.vec2f(ACROSS, DOWN) / 2) * grain, bounds.xy, bounds.zw);
    const part = std.textureLoad(stage.ink.$, d.vec2i(center), 0).w;
    cells.$[instance] = Cell({
      glyph,
      tone: std.mix(total / (ACROSS * DOWN), brightest, 0.6),
      ink: std.pack4x8unorm(d.vec4f(ink.rgb / sum, part)),
      height: height / std.max(total, 0.001),
    });
  };

  const matching = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const instance = gid.x;
    if (instance >= count.$) {
      return;
    }
    const tile = tiles.$[tileAt(instance)];
    if (instance === tile.first) {
      return;
    }
    // The invocation of a whole cell matches its quarters too, so that it splits only once
    const index = instance - tile.first - 1;
    if (index % PARTS !== 0) {
      return;
    }
    const start = tile.stage + spotOf(tile, index).corner * d.vec2f(ACROSS, DOWN) * FINE;
    const split = splitAt(tile, start);
    for (let part = d.u32(0); part < PARTS; part++) {
      if ((part === 0) === split) {
        cells.$[instance + part] = Cell({ glyph: 0, tone: 0, ink: 0, height: 0 });
      } else {
        matchAt(tile, index + part);
      }
    }
  });

  const pipeline = root.pipe(shared.inject()).createComputePipeline({ compute: matching });

  return {
    settings: match,
    /** Records the match of the first `instances` instances. */
    record(pass: TgpuComputePass, instances: number) {
      count.write(instances);
      shared.bind(pass);
      pass.setPipeline(pipeline);
      pass.dispatchWorkgroups(Math.ceil(instances / WORKGROUP));
    },
  };
}
