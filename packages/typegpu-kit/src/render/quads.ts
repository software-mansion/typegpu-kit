/**
 * Draws flat rectangles: sprites, pictures, panels, bars, tiles and cards. A `Quad` is a value a
 * shader makes from a position and a size, and that other functions turn, move and measure. `each`
 * draws one for each row of a table or a list, and the same functions work in a pipeline of your
 * own.
 *
 * @module
 * @binds 0 storage, 1 uniform: the camera, with `facing`, `along` or `pinned`
 * @binds 0 storage, 1 uniform: `passes.viewport`, with `pinned`, `anchored` or `fringed`
 * @records `passes.drawing({ ...each(…), pixelOf })`, added to passes, after the kernels that move
 * the rows
 */

import * as cameras from '../cameras.ts';
import * as passes from '../passes.ts';
import type { Draws, VertexDraw } from '../lists.ts';
import type { Live } from '../rows.ts';
import { d, std, type TgpuRenderCommands } from 'typegpu';

/** Draws one quad, for the `draws` of a list that `each` takes. */
export const STRIP = { vertexCount: 4 } as const satisfies VertexDraw;

/**
 * This schema describes a rectangle on a plane in clip space. Its units are those of the function
 * that made it, such as world units or points. Change a field for what no function here does:
 * negate `right` to mirror a sprite, before you move it.
 */
export const Quad = d.struct({
  /** Holds the point of the plane the quad was made at. */
  origin: d.vec4f,
  /** Holds the way one unit goes to the quad's right. */
  right: d.vec4f,
  /** Holds the way one unit goes to the quad's top. */
  up: d.vec4f,
  /** Holds the quad's middle, in units from `origin`. */
  middle: d.vec2f,
  /** Holds the width and height in units. */
  size: d.vec2f,
  /** Holds how far past its sides the quad draws, in units. */
  reach: d.vec2f,
});

/** This type describes a quad in shaders. */
export type Quad = d.InferGPU<typeof Quad>;

/** This schema describes a quad's corner, and a pixel of the quad in `pixelOf`. */
export const Corner = d.struct({
  position: d.vec4f,
  /** Holds the offset from the quad's middle in its units, with y increasing upwards. */
  local: d.vec2f,
  /** Holds the quad's width and height. */
  size: d.vec2f,
  /** Gives the row the quad is for. */
  row: d.u32,
});

/** This type describes a corner in shaders. */
export type Corner = d.InferGPU<typeof Corner>;

const wayOf = (position: d.v3f, direction: d.v3f) => {
  'use gpu';
  if (cameras.bent()) return cameras.toClip(position + direction) - cameras.toClip(position);
  return cameras.current.$.viewProjection * d.vec4f(direction, 0);
};

/**
 * Makes a quad in the world, in world units, whose sides run along two directions. A sign on the
 * ground runs along `vec3f(1, 0, 0)` and `vec3f(0, 0, -1)`.
 */
export const along = (position: d.v3f, right: d.v3f, up: d.v3f, size: d.v2f) => {
  'use gpu';
  return Quad({
    origin: cameras.toClip(position),
    right: wayOf(position, right),
    up: wayOf(position, up),
    middle: d.vec2f(),
    size,
    reach: d.vec2f(),
  });
};

/** Makes a quad in the world, in world units, that faces the camera. */
export const facing = (position: d.v3f, size: d.v2f) => {
  'use gpu';
  const view = cameras.current.$;
  return along(position, view.right, view.up, size);
};

const inPoints = (origin: d.v4f, size: d.v2f) => {
  'use gpu';
  const point = (passes.viewport.$.pixelRatio * 2 * origin.w) / passes.viewport.$.size;
  return Quad({
    origin,
    right: d.vec4f(point.x, 0, 0, 0),
    up: d.vec4f(0, point.y, 0, 0),
    middle: d.vec2f(),
    size,
    reach: d.vec2f(),
  });
};

/** Makes a quad at a point of the world that keeps its size on the screen, in points. */
export const pinned = (position: d.v3f, size: d.v2f) => {
  'use gpu';
  return inPoints(cameras.toClip(position), size);
};

/**
 * Makes a quad on the screen, in points, in front of everything. `at` goes from 0 at the top left
 * of the region the pass draws to 1 at its bottom right, and names the same point of the quad:
 * `vec2f(1, 0)` puts the quad's top right corner in the region's, at any size, and `vec2f(0.5)`
 * centres it. Give it a margin with `moved`.
 */
export const anchored = (at: d.v2f, size: d.v2f) => {
  'use gpu';
  const near = cameras.reversed.$ ? 1 : 0;
  const quad = inPoints(d.vec4f(at * d.vec2f(2, -2) + d.vec2f(-1, 1), near, 1), size);
  return moved(quad, size * (at - 0.5) * d.vec2f(-1, 1));
};

/** Returns a point of a quad's plane in clip space, `local` units from the quad's middle. */
export const toClip = (quad: Quad, local: d.v2f) => {
  'use gpu';
  const at = quad.middle + local;
  return quad.origin + quad.right * at.x + quad.up * at.y;
};

/**
 * Moves a quad within its plane, by `offset` in its units along its own sides. Tiles moved from one
 * quad by whole units, with a whole size, share their corners exactly, so no gap shows between them.
 */
export const moved = (quad: Quad, offset: d.v2f) => {
  'use gpu';
  const out = Quad(quad);
  out.middle += offset;
  return out;
};

/** Turns a quad about its middle, counter-clockwise by `angle` radians. */
export const turned = (quad: Quad, angle: number) => {
  'use gpu';
  const cos = std.cos(d.f32(angle));
  const sin = std.sin(d.f32(angle));
  const out = Quad(quad);
  out.origin = toClip(quad, d.vec2f());
  out.right = quad.right * cos + quad.up * sin;
  out.up = quad.up * cos - quad.right * sin;
  out.middle = d.vec2f();
  return out;
};

/**
 * Draws a quad a pixel past its sides, for a `pixelOf` that fades its edges by `coverage` or
 * `distance`. Give it the quad last, once turned and moved.
 */
export const fringed = (quad: Quad) => {
  'use gpu';
  // In perspective a pixel covers most of the quad at its farthest corner
  const farthest = std.sign(d.vec2f(quad.right.w, quad.up.w)) * quad.size * 0.5;
  const far = toClip(quad, farthest);
  const w = std.max(far.w, 1e-6);
  const pixels = (passes.viewport.$.size * 0.5) / w;
  const x = (quad.right.xy - far.xy * (quad.right.w / w)) * pixels;
  const y = (quad.up.xy - far.xy * (quad.up.w / w)) * pixels;

  // The pixels between two sides a unit apart are the area of a unit over the length of a side. A
  // quad seen edge on has none, so limit how far its corners shoot out
  const long = d.vec2f(std.length(x), std.length(y));
  const area = std.max(std.abs(x.x * y.y - x.y * y.x), long.x * long.y * 0.25);
  const out = Quad(quad);
  out.reach = quad.reach + long.yx / std.max(area, 1e-12);
  return out;
};

/**
 * Returns the offset from the quad's middle of a triangle strip's vertex 0 to 3: bottom left,
 * bottom right, top left, top right. `toClip` places it.
 */
export const cornerOf = (quad: Quad, vertexIndex: number) => {
  'use gpu';
  const side = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1)) * 2 - 1;
  return side * (quad.size * 0.5 + quad.reach);
};

/** Returns where `local` falls in a picture on the quad, from 0 to 1 from its top left. */
export const uvOf = (local: d.v2f, size: d.v2f) => {
  'use gpu';
  return std.saturate((local / size) * d.vec2f(1, -1) + 0.5);
};

/**
 * Returns the share of the pixel a quad covers, for smooth edges that also fade a quad smaller than
 * a pixel. Multiply a premultiplied colour by it. Call it outside branches, in a fragment shader.
 */
export const coverage = (local: d.v2f, size: d.v2f) => {
  'use gpu';
  const dx = std.dpdx(local);
  const dy = std.dpdy(local);
  const perPixel = d.vec2f(std.length(d.vec2f(dx.x, dy.x)), std.length(d.vec2f(dx.y, dy.y)));
  const at = std.abs(local) / perPixel;
  const half = (size * 0.5) / perPixel;
  const covered = std.saturate(
    std.min(at + half, d.vec2f(0.5)) - std.max(at - half, d.vec2f(-0.5)),
  );
  return covered.x * covered.y;
};

/**
 * Returns the distance to the edge of the quad with its corners rounded by `radius` units, in
 * pixels, positive inside. `std.saturate(distance + 0.5)` fills it, and half its height as the
 * `radius` rounds it whole. Call it outside branches, in a fragment shader.
 */
export const distance = (local: d.v2f, size: d.v2f, radius: number) => {
  'use gpu';
  const dx = std.dpdx(local);
  const dy = std.dpdy(local);
  const round = std.min(d.f32(radius), std.min(size.x, size.y) * 0.5);
  // From the middle of the nearest corner's circle
  const past = std.abs(local) - size * 0.5 + round;
  const beyond = std.max(past, d.vec2f());
  const units = std.length(beyond) + std.min(std.max(past.x, past.y), 0) - round;

  let out = std.select(d.vec2f(1, 0), d.vec2f(0, 1), past.y > past.x);
  if (past.x > 0 && past.y > 0) out = std.normalize(past) * std.sign(local);
  return -units / std.length(d.vec2f(std.dot(dx, out), std.dot(dy, out)));
};

/** What `passes.drawing` needs to draw quads, beside a `pixelOf`. */
export interface Strips {
  readonly Vertex: typeof Corner;
  readonly at: (vertexIndex: number, instanceIndex: number) => Corner;
  readonly interpolate: { readonly size: 'flat' };
  readonly primitive: { readonly topology: 'triangle-strip' };
  draw(pass: TgpuRenderCommands): void;
}

/**
 * Draws a quad for each live row, in the order of the rows, as in
 * `passes.drawing({ ...quads.each(cards.live(), quadOf), pixelOf })`.
 *
 * @param live the rows: a table's `live()`, a list with the draw `STRIP`, a sorted order with a
 * `slot`, or `{ capacity: 1 }` for one quad
 * @param quadOf a `'use gpu'` function that returns a row's quad
 * @returns the vertices, their placement and the draw call, to spread into `passes.drawing`
 */
export function each(live: Live | Draws<typeof STRIP>, quadOf: (row: number) => Quad): Strips {
  const { capacity, alive, slot } = live;
  // A list made without `draws` still has one, of no vertices. Its count is then read here
  const list = 'draw' in live && live.command.vertexCount > 0 ? live : undefined;
  const count = list ? undefined : live.count;
  return {
    Vertex: Corner,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      // A row that isn't drawn collapses beyond the far plane
      const out = Corner({
        position: d.vec4f(0, 0, 2, 1),
        local: d.vec2f(),
        size: d.vec2f(),
        row: d.u32(instanceIndex),
      });
      if (count !== undefined && instanceIndex >= count()) return out;
      if (slot !== undefined) out.row = d.u32(slot(instanceIndex));
      if (alive !== undefined && !alive(out.row)) return out;
      const quad = quadOf(out.row);
      out.local = cornerOf(quad, vertexIndex);
      out.position = toClip(quad, out.local);
      out.size = d.vec2f(quad.size);
      return out;
    },
    interpolate: { size: 'flat' },
    primitive: { topology: 'triangle-strip' },
    draw(pass) {
      if (list) return list.draw(pass);
      const span = live.span ? live.span() : capacity;
      if (span > 0) pass.draw(STRIP.vertexCount, span);
    },
  };
}
