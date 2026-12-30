import { bindings, type Font } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { BODY, edgeOf, FLAT, Mark, type Marks } from './glyphs.ts';
import { LEFT, Page, PITCH, REGIONS, ROW, SLOTS, TEXELS, TOP } from './layout.ts';
import type { Picture } from './membrane.ts';

/** What a sheet's cells hold: digits first, then the signs of figures and formulas. */
const CHARACTERS = '0123456789$%#&=+-.,:;\'"/\\()[]<>*_^~|! ';
/** Points to an em across and down, and em of weight added, from a faint figure to a heavy one. */
const LEVELS = [
  [11.5, 11.5, -0.034],
  [13, 13.5, -0.012],
  [13.5, 16, 0.016],
  [13.4, 18.5, 0.036],
  [13.4, 20.5, 0.056],
] as const;
/** Samples across each region of a slot, to measure a glyph's coverage. */
const FINE = 8;
/** The coverage that full ink asks for, about what the heaviest digits reach. */
const FULL = 0.7;
/** Powers of the contrast against the next slots, and across a slot. */
const EDGES = 2.6;
const CONTRAST = 1.45;
/** What a sign costs over a digit, so that signs only stand where their shape is needed. */
const SIGN = { flat: 0.9, edge: 0.035 };
/** How much each slot prefers some characters over others that fit as well. */
const WHIM = { flat: 1.3, edge: 0.05 };
/** What a slot saves by keeping the character it has. */
const LOYAL = 0.07;
/** Ink under which a slot stays empty. */
const BLANK = 0.035;
/** Cover from which the creature takes a slot. */
const TAKEN = 0.1;
/** Colours in display values: the creature's ink from light to dark, and its open mouth. */
const PALE = d.vec3f(0.36, 0.41, 0.46);
const INK = d.vec3f(0.055, 0.075, 0.1);
const JAW = d.vec3f(0.5, 0.05, 0.09);

const COUNT = REGIONS.x * REGIONS.y;
/** The regions' values, four to a vector. */
const VECTORS = Math.ceil(COUNT / 4);
const Regions = d.arrayOf(d.vec4f, VECTORS);

/** What the creature's picture has in a slot. */
const Slot = d.struct({
  ink: Regions,
  /** The parts of it that the creature, its eyes and its mouth cover. */
  cover: d.vec4f,
});

/**
 * Finds the character, size and weight for each slot of the page from the shape of what is in it.
 * It measures the font's glyphs once, region by region, then each frame measures the picture in
 * the same regions and takes the nearest glyph.
 */
export function createMatcher(
  root: TgpuRoot,
  options: { font: Font; page: TgpuUniform<typeof Page>; picture: Picture },
) {
  const { font, page, picture } = options;
  const glyphs = [...CHARACTERS].map((character) => font.glyphOf(character.codePointAt(0)!));
  const digits = CHARACTERS.indexOf('$');
  /** A slot with nothing in it. */
  const blank = CHARACTERS.indexOf(' ') * LEVELS.length;
  const count = glyphs.length * LEVELS.length;
  const glyphOf = tgpu.const(d.arrayOf(d.u32, glyphs.length), glyphs);
  const inked = tgpu.const(
    d.arrayOf(d.u32, glyphs.length),
    glyphs.map((glyph) => (font.inked(glyph) ? 1 : 0)),
  );
  const advances = tgpu.const(
    d.arrayOf(d.f32, glyphs.length),
    glyphs.map((glyph) => font.advance(glyph)),
  );
  const levels = tgpu.const(
    d.arrayOf(d.vec4f, LEVELS.length),
    LEVELS.map(([x, y, weight]) => d.vec4f(x, y, weight, 0)),
  );
  const { capHeight } = font.data;

  /** Coverage of each region by each glyph at each level. */
  const coverage = root.createMutable(d.arrayOf(Regions, count));
  const slots = root.createMutable(d.arrayOf(Slot, SLOTS));
  /** The candidate each slot shows, plus 1. */
  const shown = root.createMutable(d.arrayOf(d.u32, SLOTS));
  /** Coverage of the whole slot by each glyph at each level. */
  const covers = root.createMutable(d.arrayOf(d.f32, count));
  const marks: Marks = root.createBuffer(d.arrayOf(Mark, SLOTS)).$usage('storage');
  const drawn = marks.as('mutable');

  const shapes = font.glyphs.as('readonly');
  const atlas = font.atlas.createView(d.texture2d(d.f32));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const range = font.data.atlas.distanceRange / font.data.source.emSize;

  /** Where a glyph's pen starts in its slot, so that its middle is the slot's. */
  const penOf = (which: number, em: d.v2f) => {
    'use gpu';
    return d.vec2f(PITCH, ROW) / 2 + d.vec2f(-advances.$[which] * em.x, capHeight * em.y) / 2;
  };

  const measureFont = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [16], in: { gid: d.builtin.globalInvocationId } })(
      ({ gid }) => {
        'use gpu';
        if (gid.x >= count) {
          return;
        }
        const which = std.intdiv(gid.x, LEVELS.length);
        const level = levels.$[gid.x % LEVELS.length];
        const shape = shapes.$[glyphOf.$[which]];
        const pen = penOf(which, level.xy);
        let all = d.f32(0);
        for (let region = d.u32(0); region < COUNT; region++) {
          const corner = d.vec2f(d.f32(region % REGIONS.x), d.f32(std.intdiv(region, REGIONS.x)));
          let sum = d.f32(0);
          for (let i = d.u32(0); i < FINE * FINE; i++) {
            const within = (d.vec2f(d.f32(i % FINE), d.f32(std.intdiv(i, FINE))) + 0.5) / FINE;
            const point = ((corner + within) * d.vec2f(PITCH, ROW)) / d.vec2f(REGIONS.x, REGIONS.y);
            const em = ((point - pen) / level.xy) * d.vec2f(1, -1);
            const uv = (em - shape.plane.xw) / (shape.plane.zy - shape.plane.xw);
            const texel = std.textureSampleLevel(
              atlas.$,
              smooth.$,
              std.mix(shape.uv.xy, shape.uv.zw, std.saturate(uv)),
              0,
            );
            const edge = edgeOf(texel, level.z, range);
            const inside = std.all(std.eq(uv, std.saturate(uv))) && inked.$[which] === 1;
            sum += std.select(d.f32(0), std.saturate(edge * 24 + 0.5), inside);
          }
          coverage.$[gid.x][std.intdiv(region, 4)][region % 4] = sum / (FINE * FINE);
          all += sum / (FINE * FINE * COUNT);
        }
        covers.$[gid.x] = all;
      },
    ),
  });

  const looked = bindings.share(root, [picture]);
  const measure = root.pipe(looked.inject()).createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      if (gid.x >= page.$.slots.x || gid.y >= page.$.slots.y) {
        return;
      }
      const slot = gid.y * page.$.slots.x + gid.x;
      const corner = gid.xy * d.vec2u(TEXELS.x, TEXELS.y);
      const ink = d.arrayOf(d.f32, COUNT)();
      let cover = d.vec4f();
      for (let y = d.u32(0); y < TEXELS.y; y++) {
        for (let x = d.u32(0); x < TEXELS.x; x++) {
          const texel = std.textureLoad(picture.$, corner + d.vec2u(x, y), 0);
          const region =
            std.intdiv(y * REGIONS.y, TEXELS.y) * REGIONS.x + std.intdiv(x * REGIONS.x, TEXELS.x);
          // The sheet fills in the eyes and the nose itself
          const eye = texel.w > 0.5 && texel.w < 2.5;
          const nose = texel.w > 3.5;
          ink[region] += std.select(texel.x, 0, eye || nose);
          cover += d.vec4f(
            texel.z,
            std.select(0, 1, eye),
            std.select(0, 1, texel.w > 2.5 && !nose),
            texel.y,
          );
        }
      }
      const each = COUNT / (TEXELS.x * TEXELS.y);
      for (let k = d.u32(0); k < VECTORS; k++) {
        slots.$[slot].ink[k] =
          d.vec4f(ink[k * 4], ink[k * 4 + 1], ink[k * 4 + 2], ink[k * 4 + 3]) * each;
      }
      slots.$[slot].cover = cover / (TEXELS.x * TEXELS.y);
    }),
  });

  /** Ink in a region of the page, counted across every slot. */
  const inkAt = (x: number, y: number) => {
    'use gpu';
    const all = page.$.slots * d.vec2u(REGIONS.x, REGIONS.y);
    if (x < 0 || y < 0 || x >= d.i32(all.x) || y >= d.i32(all.y)) {
      return d.f32(0);
    }
    const at = d.vec2u(d.u32(x), d.u32(y));
    const slot = std.intdiv(at.y, REGIONS.y) * page.$.slots.x + std.intdiv(at.x, REGIONS.x);
    const region = (at.y % REGIONS.y) * REGIONS.x + (at.x % REGIONS.x);
    return slots.$[slot].ink[std.intdiv(region, 4)][region % 4];
  };

  const match = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      if (gid.x >= page.$.slots.x || gid.y >= page.$.slots.y) {
        return;
      }
      const slot = gid.y * page.$.slots.x + gid.x;
      const cover = d.vec4f(slots.$[slot].cover);
      const quick = 1 - std.exp(-page.$.gap * 18);
      const sudden = 1 - std.exp(-page.$.gap * 42);
      const mark = Mark(drawn.$[slot]);
      mark.fresh *= std.exp(-page.$.gap * 11);
      if (cover.x < TAKEN) {
        mark.color.w *= std.exp(-page.$.gap * 70);
        if (mark.color.w < 0.06) {
          mark.color.w = 0;
          shown.$[slot] = 0;
        }
        drawn.$[slot] = Mark(mark);
        return;
      }

      // The ink wanted of each region, pushed away from the ink just outside the slot: an edge
      // that runs through the slot stays an edge
      const wanted = d.arrayOf(d.f32, COUNT)();
      let most = d.f32(0.001);
      let mean = d.f32(0);
      for (let region = d.u32(0); region < COUNT; region++) {
        const rx = d.i32(region % REGIONS.x);
        const ry = d.i32(std.intdiv(region, REGIONS.x));
        const x = d.i32(gid.x * REGIONS.x) + rx;
        const y = d.i32(gid.y * REGIONS.y) + ry;
        const own = inkAt(x, y);
        let outside = own;
        if (rx === 0) {
          outside = std.max(outside, inkAt(x - 1, y));
        }
        if (rx === REGIONS.x - 1) {
          outside = std.max(outside, inkAt(x + 1, y));
        }
        if (ry === 0) {
          outside = std.max(outside, inkAt(x, y - 1));
        }
        if (ry === REGIONS.y - 1) {
          outside = std.max(outside, inkAt(x, y + 1));
        }
        const pushed = std.pow(own / std.max(outside, 0.001), EDGES) * outside;
        wanted[region] = std.select(pushed, own, outside < 0.001);
        most = std.max(most, wanted[region]);
        mean += own / COUNT;
      }
      let ask = Regions();
      for (let region = d.u32(0); region < COUNT; region++) {
        const pushed = std.pow(wanted[region] / most, CONTRAST) * most;
        ask[std.intdiv(region, 4)][region % 4] = std.mix(mean, pushed, page.$.shape) * FULL;
      }

      let spread = d.f32(0);
      for (let k = d.u32(0); k < VECTORS; k++) {
        const off = ask[k] - mean * FULL;
        spread += std.dot(off, off);
      }
      const edgy = std.saturate(spread * 2.2);
      const free = std.mix(WHIM.flat, WHIM.edge, edgy);
      const sign = std.mix(SIGN.flat, SIGN.edge, edgy);

      const before = shown.$[slot];
      randf.seed2(d.vec2f(gid.xy) + 0.5);
      let best = d.u32(0);
      let least = d.f32(1e9);
      for (let which = d.u32(0); which < glyphs.length; which++) {
        const whim = randf.sample() * free + std.select(d.f32(0), sign, which >= digits);
        for (let level = d.u32(0); level < LEVELS.length; level++) {
          const candidate = which * LEVELS.length + level;
          let cost = whim;
          for (let k = d.u32(0); k < VECTORS; k++) {
            const off = ask[k] - coverage.$[candidate][k];
            cost += std.dot(off, off) * page.$.shape;
          }
          const off = mean * FULL - covers.$[candidate];
          cost += off * off * std.mix(COUNT, 2, page.$.shape);
          if (before > 0 && std.intdiv(before - 1, LEVELS.length) === which) {
            cost -= LOYAL;
          }
          if (cost < least) {
            least = cost;
            best = candidate;
          }
        }
      }

      if (most < BLANK) {
        best = blank;
      }

      const which = std.intdiv(best, LEVELS.length);
      const level = levels.$[best % LEVELS.length];
      const changed = before === 0 || std.intdiv(before - 1, LEVELS.length) !== which;
      shown.$[slot] = best + 1;
      if (before === 0) {
        mark.em = level.xy * 0.8;
        mark.weight = -0.03;
        mark.color.w = 0;
      }
      if (changed) {
        mark.fresh = 1;
      }
      mark.em += (level.xy - mark.em) * quick;
      mark.weight += (level.z - mark.weight) * quick;
      const tone = std.saturate(mean * 1.5 + 0.1);
      const ink = std.mix(std.mix(PALE, INK, tone), JAW, std.saturate(cover.z * 2.5));
      const presence = std.saturate((cover.w / std.max(cover.x, 0.01)) * 4);
      mark.color.rgb = d.vec3f(ink);
      mark.color.w += (presence - mark.color.w) * sudden;
      mark.glyph = glyphOf.$[which];
      mark.kind = std.select(d.u32(FLAT), d.u32(BODY), inked.$[which] === 1);
      if (inked.$[which] === 0) {
        mark.glyph = glyphOf.$[0];
        mark.em = d.vec2f(0.01);
      }
      mark.at = d.vec2f(LEFT, TOP) + d.vec2f(gid.xy) * d.vec2f(PITCH, ROW) + penOf(which, mark.em);
      drawn.$[slot] = Mark(mark);
    }),
  });

  return {
    /** The characters each slot shows. */
    marks,
    /** Measures the font, once. */
    measure(pass: TgpuComputePass) {
      measureFont.with(pass).dispatchWorkgroups(Math.ceil(count / 16));
    },
    /** Finds the character for each slot, in a compute pass. */
    prepare(pass: TgpuComputePass, across: number, down: number) {
      const [x, y] = [Math.ceil(across / 8), Math.ceil(down / 8)];
      looked.bind(pass);
      measure.with(pass).dispatchWorkgroups(x, y);
      match.with(pass).dispatchWorkgroups(x, y);
    },
  };
}

export type Matcher = ReturnType<typeof createMatcher>;
