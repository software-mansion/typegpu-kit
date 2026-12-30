// The voice bubble: paper and ink while it is flat, rock once it has risen, and the cut round it

import { cameras, passes } from '@typegpu/kit';
import { d, std, type TgpuBuffer, type IndexFlag, type TgpuRoot } from 'typegpu';
import { bubble, CELL, CELLS, CHIP, HALF, outline, PLATEAU, PLAY, uvOf } from './layout.ts';
import type { Light } from './light.ts';
import type { Relief } from './relief.ts';
import { INK, PAPER, type Rock } from './rock.ts';
import type { Water } from './water.ts';

const POINTS = 480;

export const Look = d.struct({
  time: d.f32,
  /** 1 while the message plays. */
  playing: d.f32,
  /** A press on the play button and on the chip, fading. */
  pressed: d.vec2f,
  /** Where the reply landed, and the seconds since. */
  ring: d.vec3f,
});

/** The grid's triangles, which the rock and the water share. */
export function gridIndices(root: TgpuRoot) {
  const quads = (CELLS.x - 1) * (CELLS.z - 1);
  const indices = new Uint32Array(quads * 6);
  let at = 0;
  for (let z = 0; z < CELLS.z - 1; z++) {
    for (let x = 0; x < CELLS.x - 1; x++) {
      const a = z * CELLS.x + x;
      indices[at++] = a;
      indices[at++] = a + CELLS.x;
      indices[at++] = a + 1;
      indices[at++] = a + 1;
      indices[at++] = a + CELLS.x;
      indices[at++] = a + CELLS.x + 1;
    }
  }
  const buffer = root.createBuffer(d.arrayOf(d.u32, indices.length)).$usage('index');
  buffer.write(indices.buffer);
  return { buffer, count: indices.length };
}

export type Grid = { readonly buffer: TgpuBuffer<d.WgslArray<d.U32>> & IndexFlag; count: number };

/** Where grid vertex `index` stands over the bubble. */
export const vertexAt = (index: number) => {
  'use gpu';
  const cell = d.vec2f(d.f32(index % CELLS.x), d.f32(std.intdiv(index, CELLS.x)));
  return (cell + 0.5) * CELL - HALF;
};

/** A pixel's size at `p`, in world units. */
export const pixelAt = (p: d.v3f) => {
  'use gpu';
  const eye = cameras.current.$.position;
  const lens = cameras.lensOf(cameras.current.$);
  return (2 * std.distance(eye, p)) / (lens.y * passes.viewport.$.size.y);
};

const WorldVertex = d.struct({ position: d.vec4f, world: d.vec3f });

export function createBlock(
  root: TgpuRoot,
  options: { relief: Relief; rock: Rock; light: Light; water: Water; grid: Grid },
) {
  const { relief, rock, light, water, grid } = options;
  const look = root.createUniform(Look);
  const land = water.land.createView(d.texture2d(d.f32));
  const face = water.face.createView(d.texture2d(d.f32));
  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const landAt = (p: d.v2f) => {
    'use gpu';
    return std.textureSampleLevel(land.$, linear.$, uvOf(p), 0);
  };

  /** The marks that stay on the plateau, over `color`: the play button and the chip. */
  const marked = (color: d.v3f, p: d.v2f, pixel: number) => {
    'use gpu';
    const q = p - d.vec2f(PLAY.x, PLAY.z);
    const disc = std.length(q) - PLAY.radius * (1 - look.$.pressed.x * 0.12);
    let shown = std.mix(color, INK, std.saturate(0.5 - disc / pixel));
    // A rounded triangle, or two bars while it plays
    const r = q / PLAY.radius;
    const edge = std.max(std.abs(r.y) * 0.86 + r.x * 0.5, -r.x) - 0.24;
    const bars = d.vec2f(std.abs(std.abs(r.x) - 0.2) - 0.09, std.abs(r.y) - 0.34);
    const pause = std.max(bars.x, bars.y);
    const icon = std.mix(edge, pause, look.$.playing) * PLAY.radius;
    shown = std.mix(shown, PAPER, std.saturate(0.5 - icon / pixel));
    const grown = 1 + look.$.pressed.y * 0.45;
    const c = std.abs(p - d.vec2f(CHIP.x, CHIP.z)) - CHIP.half * grown + CHIP.half.y * grown;
    const chip = std.length(std.max(c, d.vec2f())) - CHIP.half.y * grown;
    shown = std.mix(shown, INK, std.saturate(0.5 - chip / pixel));
    // A tap leaves a ring
    const start = std.abs(std.length(q) - 0.52 - (1 - look.$.pressed.x) * 0.3) - 0.04;
    shown = std.mix(
      shown,
      INK,
      std.saturate(0.5 - start / pixel) * std.saturate(look.$.pressed.x * 1.6),
    );
    const tap = look.$.pressed.y;
    const ring = std.abs(std.length(p - d.vec2f(CHIP.x, CHIP.z)) - 0.42 - (1 - tap) * 0.14) - 0.035;
    return std.mix(shown, PAPER * 1.3, std.saturate(0.5 - ring / pixel) * std.saturate(tap * 1.6));
  };

  const top = passes.drawing({
    label: 'canyon',
    indices: grid.buffer,
    draw: (pass) => pass.drawIndexed(grid.count),
    Vertex: WorldVertex,
    at: (index) => {
      'use gpu';
      const p = vertexAt(index);
      const cell = d.vec2u(index % CELLS.x, std.intdiv(index, CELLS.x));
      const world = d.vec3f(p.x, std.textureLoad(land.$, cell, 0).x, p.y);
      return WorldVertex({ position: cameras.toClip(world), world });
    },
    cutout: ({ world }) => {
      'use gpu';
      return bubble(world.xz) > 0;
    },
    pixelOf: ({ world }) => {
      'use gpu';
      const pixel = pixelAt(world);
      const found = landAt(world.xz);
      const tide = std.textureSampleLevel(face.$, linear.$, uvOf(world.xz), 0).w;
      const smooth = std.normalize(
        d.vec3f(
          found.y,
          std.sqrt(std.max(1 - found.y * found.y - found.z * found.z, 0.0001)),
          found.z,
        ),
      );
      const up = relief.risenAt(world.x);
      const rough = rock.topAt(world, smooth, found.w, tide, pixel);
      const ink = rock.inkAt(world.xz, pixel);
      const paper = std.mix(PAPER, INK, ink);
      const stone = std.smoothstep(0.06, 0.5, up);
      // The bars stay printed on the tops they raised
      const cap =
        std.smoothstep(0.8, 0.95, smooth.y) * std.smoothstep(0.02, 0.1, world.y - PLATEAU);
      const printed = std.mix(rough.color, INK * 1.15, ink * cap * 0.8);
      const color = marked(std.mix(paper, printed, stone), world.xz, pixel);
      const normal = std.normalize(std.mix(smooth, rough.normal, stone));
      const reach = light.reaching(world, smooth);
      const lit = light.falling(normal, reach);
      // Wet rock glistens
      const v = std.normalize(cameras.current.$.position - world);
      const h = std.normalize(v + light.sun.$.direction);
      const sheen = std.pow(std.saturate(std.dot(normal, h)), 60) * found.w * stone;
      const glisten = light.sun.$.color * (sheen * 0.35 * reach.x);
      return d.vec4f(color * lit + glisten, 1);
    },
  });

  const rim = root.createReadonly(d.arrayOf(d.vec2f, POINTS), outline(POINTS));
  const SideVertex = d.struct({ position: d.vec4f, world: d.vec3f, out: d.vec2f });
  const side = passes.drawing({
    label: 'cut rock',
    draw: (pass) => pass.draw(POINTS * 6),
    Vertex: SideVertex,
    at: (index) => {
      'use gpu';
      const corner = index % 6;
      const ahead = corner === 1 || corner === 3 || corner === 4;
      const high = corner === 0 || corner === 1 || corner === 3;
      const quad = std.intdiv(index, 6);
      const here = rim.$[quad];
      const next = rim.$[(quad + 1) % POINTS];
      const before = rim.$[(quad + POINTS - 1) % POINTS];
      const after = rim.$[(quad + 2) % POINTS];
      const p = std.select(here, next, ahead);
      const run = std.select(next - before, after - here, ahead);
      const inside = std.clamp(p, HALF * -1 + CELL, HALF - CELL);
      const tall = std.textureSampleLevel(land.$, linear.$, uvOf(inside), 0).x;
      const out = std.normalize(d.vec2f(run.y, -run.x));
      // The far sides stay under the edge of the top, which would show their backs as a line
      const away = std.dot(cameras.current.$.position.xz - p, out) < 0;
      const brow = tall - std.select(d.f32(0), d.f32(0.04), away);
      const world = d.vec3f(p.x, std.select(d.f32(0), brow, high), p.y);
      return SideVertex({ position: cameras.toClip(world), world, out });
    },
    pixelOf: ({ world, out }) => {
      'use gpu';
      const pixel = pixelAt(world);
      const up = relief.risenAt(world.x);
      const n = d.vec3f(out.x, 0, out.y);
      // The saw leaves the beds in low relief: soft ones weather back
      const cut = rock.noise(d.vec2f(world.x * 0.05 + 0.3, world.y * 1.3)).z;
      const pits = rock.noise(d.vec2f((world.x + world.z) * 0.9, world.y * 0.9)).y;
      const near = std.saturate(0.02 / pixel);
      const normal = std.normalize(n + d.vec3f(pits * 0.12, cut * 0.3 + pits * 0.1, 0) * near);
      const stone = std.smoothstep(0.06, 0.5, up);
      const beds = rock.bedsAt(world, pixel) * (1 + pits * 0.08);
      const color = std.mix(PAPER * 0.8, beds, stone);
      const reach = light.reaching(world, n);
      // Dark where it meets the chat
      const ground = std.mix(0.55, 1, std.smoothstep(0, 0.35, world.y));
      const lit = light.falling(normal, d.vec2f(reach.x, reach.y * std.mix(1, ground, stone)));
      return d.vec4f(color * lit, 1);
    },
  });

  return { look, top, side, landAt };
}

export type Block = ReturnType<typeof createBlock>;
