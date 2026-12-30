// How a key's fabric looks: a satin knit that pales as it stretches, with its digit printed on it

import { cameras, materials, passes, shading } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { Skin, type Cloth } from './cloth.ts';
import { advanceOf, slotOf, type Glyphs } from './glyphs.ts';
import { CALL, FACES, HASH, KEYS, LETTERS, STAR } from './layout.ts';
import { PAINT } from './palette.ts';
import { BALLS, NODES, SIDE, type State } from './state.ts';

/** Knit ribs across a radius of fabric. */
const RIBS = 30;
/** Heights of the printed digit and letters, and their strokes' radius, in the fabric's radii. */
const DIGIT = { height: 0.78, y: -0.17, pen: 0.1 };
const LETTER = { height: 0.165, y: 0.58, pen: 0.1 };
/** The most letters under a digit. */
const LONGEST = 4;

const Vertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  /** Where on the flat fabric this is, in radii, with z down the print. */
  disc: d.vec2f,
  stretch: d.f32,
  key: d.u32,
});

/** The slot and the middle of each printed letter, four to a key, slot -1 for none. */
const letters = LETTERS.flatMap((word) => {
  const advances = [...word].map((letter) => advanceOf(letter));
  const total = advances.reduce((sum, one) => sum + one, 0);
  let x = -total / 2;
  return Array.from({ length: LONGEST }, (_, i) => {
    const advance = advances[i];
    if (advance === undefined) return d.vec2f(-1, 0);
    x += advance;
    return d.vec2f(slotOf(word[i]!), x - advance / 2);
  });
});
const slots = FACES.map((face) => slotOf(face === '' ? '>' : face));
const paints = Array.from({ length: KEYS }, (_, key) => {
  if (key === CALL) return PAINT.call;
  return key === STAR || key === HASH ? PAINT.odd : PAINT.digit;
}).map((paint) => d.vec4f(paint, 1));

export function createFabric(
  root: TgpuRoot,
  { cloth, state, glyphs }: { cloth: Cloth; state: State; glyphs: Glyphs },
) {
  const across = SIDE - 1;
  const corners = Uint32Array.from({ length: across * across * 6 }, (_, i) => {
    const quad = Math.floor(i / 6);
    const at = Math.floor(quad / across) * SIDE + (quad % across);
    const column = quad % across;
    const row = Math.floor(quad / across);
    // Quads split along the diagonal that runs to the middle, which keeps the hem round
    const leaning = column < across / 2 === row < across / 2;
    const turn = leaning ? [0, SIDE, SIDE + 1, 0, SIDE + 1, 1] : [0, SIDE, 1, 1, SIDE, SIDE + 1];
    return at + turn[i % 6]!;
  });
  const indices = root.createBuffer(d.arrayOf(d.u32, corners.length), corners).$usage('index');
  const skin = cloth.skin.buffer.as('readonly');
  const flat = state.flat;
  const balls = state.balls.buffer.as('readonly');
  const near = state.near.buffer.as('readonly');
  const colours = tgpu.const(d.arrayOf(d.vec4f, KEYS), paints);
  const digits = tgpu.const(d.arrayOf(d.i32, KEYS), slots);
  const words = tgpu.const(d.arrayOf(d.vec2f, letters.length), letters);

  /** The share of the sky the balls over `key` hide from a point of its fabric. */
  const shaded = (key: number, position: d.v3f, normal: d.v3f) => {
    'use gpu';
    let open = d.f32(1);
    let mask = near.$[key];
    for (let guard = 0; guard < BALLS; guard++) {
      if (mask === 0) break;
      const ball = balls.$[std.firstTrailingBit(mask)];
      mask = mask & (mask - 1);
      const way = ball.position - position;
      const away = std.max(std.length(way), ball.radius);
      const facing = std.saturate(std.dot(normal, way / away) * 0.8 + 0.2);
      const share = (ball.radius * ball.size) / away;
      open *= 1 - facing * share * share * 0.8;
    }
    return std.max(open, 0.38);
  };

  /** How much ink is printed at `disc` on `key`, in x, and the distance to its edge in y. */
  const printed = (key: number, disc: d.v2f, blur: number) => {
    'use gpu';
    const spot = (disc - d.vec2f(0, DIGIT.y)) / DIGIT.height;
    let edge = (glyphs.distance(digits.$[key], spot) - DIGIT.pen) * DIGIT.height;
    if (std.abs(disc.y - LETTER.y) < LETTER.height) {
      for (let i = d.u32(0); i < LONGEST; i++) {
        const letter = words.$[key * d.u32(LONGEST) + i];
        const at = (disc - d.vec2f(letter.y * LETTER.height, LETTER.y)) / LETTER.height;
        if (letter.x >= 0 && std.abs(at.x) < 0.7) {
          const line = glyphs.distance(d.i32(letter.x), at) - LETTER.pen;
          edge = std.min(edge, line * LETTER.height);
        }
      }
    }
    return std.smoothstep(blur, -blur, edge);
  };

  return passes.drawing({
    label: 'fabric',
    Vertex,
    indices,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const node = Skin(skin.$[instanceIndex * NODES + vertexIndex]);
      return Vertex({
        position: cameras.toClip(node.position),
        world: node.position,
        normal: node.normal,
        disc: flat.$[vertexIndex].at.xy,
        stretch: node.stretch,
        key: instanceIndex,
      });
    },
    pixelOf: (vertex) => {
      'use gpu';
      const disc = vertex.disc;
      const radius = std.length(disc);
      const blur = std.max(std.length(std.fwidth(disc)) * 0.6, 1e-4);
      const eye = std.normalize(cameras.current.$.position - vertex.world);
      let normal = std.normalize(vertex.normal);
      normal = normal * std.select(d.f32(-1), d.f32(1), std.dot(normal, eye) > 0);

      // The knit: ribs of small loops, which fade out before they get finer than the pixels
      const rib = disc * RIBS;
      const fine = std.smoothstep(0.24, 0.08, blur * RIBS);
      const row = std.floor(rib.x * 2);
      const loop = d.vec2f(
        std.cos(rib.x * 4 * Math.PI),
        std.sin((rib.y * 2 + (row % 2) * 0.5) * 2 * Math.PI),
      );
      const bump = d.vec3f(std.sin(rib.x * 4 * Math.PI) * 0.35, 0, loop.y * 0.25) * fine;
      const tight = std.saturate((vertex.stretch - 0.07) * 2.4);
      normal = std.normalize(normal + bump * (1 - tight * 0.4));

      const ink = printed(vertex.key, disc, blur);
      const base = colours.$[vertex.key].xyz;
      // Stretched threads open up, and the pale core of the knit shows
      let colour = std.mix(base, base * 0.62 + d.vec3f(0.36, 0.27, 0.24), tight * 0.8);
      colour = std.mix(colour, PAINT.ink, ink);
      colour *= 1 - (1 - loop.x * loop.y) * 0.14 * fine;
      // The hem: a folded band with a line of stitches
      const hem = std.smoothstep(0.915 - blur, 0.915 + blur, radius);
      const angle = std.atan2(disc.y, disc.x);
      const dash = std.smoothstep(-0.2, 0.2, std.sin(angle * 72));
      const seam = std.smoothstep(0.012 + blur, 0.012, std.abs(radius - 0.95)) * dash;
      colour = std.mix(colour, base * 0.55, hem);
      colour = std.mix(colour, PAINT.ink, seam);

      const open = shaded(vertex.key, vertex.world, normal);
      const satin = materials.glossy(colour * 0.74, 0.62);
      satin.occlusion = open;
      satin.emission =
        base * (state.places.$[vertex.key].pulse.y * 0.75 * (1 - hem * 0.7) * (1 - ink));
      const point = shading.pointAt(vertex.world, normal);
      const lit = shading.shade(satin, point);
      // Satin: light caught along the edge of every fold
      const rim = std.pow(1 - std.saturate(std.dot(normal, eye)), 3);
      const sheen = (colour * 0.8 + 0.05) * (rim * 0.4 * open);
      return d.vec4f(lit + sheen, 1);
    },
    interpolate: { key: 'flat' },
    draw(pass) {
      pass.drawIndexed(corners.length, KEYS);
    },
  });
}
