// Turns pictures into characters by shape. Each cell is averaged over six staggered regions, edges
// are sharpened against the neighbouring cells, and the glyph whose ink lies most alike wins

import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { FULL, LARGE, NAMED, PART, type CardGpu, type Cards } from './cards.ts';
import { BLOCK } from './font.ts';
import { LEFT, RIGHT, SAMPLES, type Glyphs } from './glyphs.ts';

const COUNT = SAMPLES.across * SAMPLES.down;

const Look = d.struct({
  /** How hard an edge is sharpened against the brighter side, and a cell's own shape stretched. */
  edge: d.f32,
  shape: d.f32,
  /** Turns the light of a picture into ink: above 1 opens the dark parts up. */
  ink: d.f32,
  /** A new glyph must be this much nearer than the last frame's, which keeps cells from flickering. */
  hold: d.f32,
  /** How far each cell leans to letters of its own, so an even tone isn't one letter repeated. */
  spread: d.f32,
  /** 1 compares brightness alone, as if every region held the cell's average. */
  flat: d.f32,
});

/** A cell's ink by region, the share of it that is covered, and its colour. */
const Reading = d.struct({
  left: d.vec3f,
  covered: d.f32,
  right: d.vec3f,
  light: d.f32,
  color: d.vec3f,
});

export function createMatcher(root: TgpuRoot, cards: Cards, glyphs: Glyphs) {
  const { count } = cards;
  const look = root.createUniform(Look, {
    edge: 2.2,
    shape: 1.5,
    ink: 1,
    hold: 0.72,
    spread: 0.16,
    flat: 0,
  });
  const readings = root.createMutable(d.arrayOf(Reading, count));
  const cells = cards.cells.as('mutable');

  const read = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const index = gid.x;
    if (index >= count) return;
    const card = cards.all.$[cards.owner.$[index]];
    if (card.shown <= 0) return;
    const local = index - card.first;
    const cell = d.vec2u(local % card.grid.x, std.intdiv(local, card.grid.x));
    const first = (card.tile + cell) * d.vec2u(SAMPLES.across, SAMPLES.down);
    let left = d.vec3f();
    let right = d.vec3f();
    let sum = d.vec4f();
    for (let i = d.u32(0); i < COUNT; i++) {
      const texel = first + d.vec2u(i % SAMPLES.across, std.intdiv(i, SAMPLES.across));
      const sample = std.textureLoad(cards.picture.$, d.vec2i(texel), 0);
      const light = std.max(sample.x, std.max(sample.y, sample.z));
      const ink = std.saturate(std.pow(std.max(light, 1e-5), 0.62) * look.$.ink);
      left += LEFT.$[i] * ink;
      right += RIGHT.$[i] * ink;
      sum += sample;
    }
    const covered = sum.w / COUNT;
    const color = sum.xyz / std.max(sum.w, 1e-3);
    readings.$[index] = Reading({
      left,
      covered,
      right,
      light: std.max(color.x, std.max(color.y, color.z)),
      color,
    });
  });

  /** The reading of the cell `x` right and `y` below, or an empty one past the card's edge. */
  const beside = (card: CardGpu, cell: d.v2i, x: number, y: number) => {
    'use gpu';
    const at = cell + d.vec2i(x, y);
    const inside = at.x >= 0 && at.y >= 0 && at.x < d.i32(card.grid.x) && at.y < d.i32(card.grid.y);
    if (!inside) return Reading();
    return Reading(readings.$[card.first + d.u32(at.y) * card.grid.x + d.u32(at.x)]);
  };

  const match = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const index = gid.x;
    if (index >= count) return;
    const card = cards.all.$[cards.owner.$[index]];
    if (card.shown <= 0) return;
    const self = readings.$[index];
    const local = index - card.first;
    const cell = d.vec2u(local % card.grid.x, std.intdiv(local, card.grid.x));

    if (self.covered < 0.03) {
      cells.$[index] = cards.Cell();
      return;
    }

    // Each region is weighed against the brightest of the regions it touches in the cells around,
    // so the dark side of an edge empties and the glyph follows the edge's line
    const at = d.vec2i(cell);
    const west = beside(card, at, -1, 0);
    const east = beside(card, at, 1, 0);
    const north = beside(card, at, 0, -1);
    const south = beside(card, at, 0, 1);
    const aroundLeft = std.max(
      west.right,
      d.vec3f(std.max(north.left.z, north.right.z), 0, std.max(south.left.x, south.right.x)),
    );
    const aroundRight = std.max(
      east.left,
      d.vec3f(std.max(north.right.z, north.left.z), 0, std.max(south.right.x, south.left.x)),
    );
    const bestLeft = std.max(std.max(self.left, aroundLeft), d.vec3f(1e-4));
    const bestRight = std.max(std.max(self.right, aroundRight), d.vec3f(1e-4));
    let left = std.pow(self.left / bestLeft, d.vec3f(look.$.edge)) * bestLeft;
    let right = std.pow(self.right / bestRight, d.vec3f(look.$.edge)) * bestRight;
    const most = std.max(
      1e-4,
      std.max(
        std.max(left.x, std.max(left.y, left.z)),
        std.max(right.x, std.max(right.y, right.z)),
      ),
    );
    left = std.pow(left / most, d.vec3f(look.$.shape)) * most;
    right = std.pow(right / most, d.vec3f(look.$.shape)) * most;

    const evenly = d.vec3f(std.dot(self.left + self.right, d.vec3f(1 / 6)));
    left = std.mix(left, evenly, look.$.flat);
    right = std.mix(right, evenly, look.$.flat);

    // A lean of its own for each cell and glyph, still in time
    const last = cells.$[index].glyph & 0xff;
    let nearest = d.f32(1e9);
    let glyph = d.u32(0);
    let kept = d.f32(1e9);
    for (let i = d.u32(0); i < BLOCK; i++) {
      const shape = glyphs.shapes.$[i];
      const even = d.vec3f(std.dot(shape.left + shape.right, d.vec3f(1 / 6)));
      const a = std.mix(shape.left, even, look.$.flat) - left;
      const b = std.mix(shape.right, even, look.$.flat) - right;
      const own = std.fract(d.f32(i * 37 + cell.x * 11 + cell.y * 23) * 0.61803);
      const distance = std.dot(a, a) + std.dot(b, b) + own * look.$.spread * most;
      if (distance < nearest) {
        nearest = distance;
        glyph = i;
      }
      if (i === last) {
        kept = distance;
      }
    }
    if (last !== 0 && kept * look.$.hold < nearest) glyph = last;

    // The name lies along the side, wherever there is a side to lie on
    let named = d.u32(0);
    const large = card.name.y >>> 8;
    const from = cell - card.name.zw;
    const letter = std.intdiv(from.x, std.max(large, 1));
    // Cells before the name wrap round to large numbers
    if (from.y < large && letter < (card.name.y & 0xff) && self.covered > 0.5) {
      glyph = cards.names.$[card.name.x + letter];
      named = NAMED;
      if (large === 2) named |= LARGE | ((from.x % 2) << PART) | (from.y << (PART + 1));
    }

    const hue = self.color / std.max(self.light, 1e-3);
    const shine = std.saturate(std.pow(self.light, 0.45));
    const ink = std.saturate(std.pow(hue, d.vec3f(0.9)) * shine);
    cells.$[index] = cards.Cell({
      glyph: glyph | FULL | named,
      ink: std.pack4x8unorm(d.vec4f(std.sqrt(ink), std.saturate(self.covered))),
    });
  });

  const reading = root.createComputePipeline({ compute: read });
  const matching = root.createComputePipeline({ compute: match });

  return {
    look,
    record(pass: TgpuComputePass) {
      reading.with(pass).dispatchWorkgroups(Math.ceil(count / 64));
      matching.with(pass).dispatchWorkgroups(Math.ceil(count / 64));
    },
  };
}
