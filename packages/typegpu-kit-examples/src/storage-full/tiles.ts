import {
  d,
  std,
  tgpu,
  type TgpuBuffer,
  type TgpuComputePass,
  type TgpuRoot,
  type TgpuUniform,
  type StorageFlag,
} from 'typegpu';
import { Case, GONE, HELD, Item, PACKED, sdItem, THROWN } from './files.ts';

/** The most files at once. */
export const CAPACITY = 768;
/** No file. */
export const NONE = 0xffffffff;
/** Files each tile lists, nearest first. */
const LISTED = 16;
const MAX_TILES = 7000;
const TILE = 0.05;

/** What a step reads: the case, the grids over it and what the hand and the script ask for. */
export const Step = d.struct({
  bag: Case,
  /** World rectangle of the tiles, which cover the screen. */
  tileOrigin: d.vec2f,
  tileCount: d.vec2u,
  cellOrigin: d.vec2f,
  cellCount: d.vec2u,
  hand: d.vec2f,
  tile: d.f32,
  time: d.f32,
  dt: d.f32,
  /** The smallest gap worth a file, as the radius of the circle that fits. */
  gap: d.f32,
  /** How far every file swells over its outline to close what no file fits. */
  swell: d.f32,
  growth: d.f32,
  /** Centre and radius of the one gap kept open for the last file, or a radius of 0. */
  last: d.vec3f,
  /** 1 takes the file under the hand, 2 brings a new photo, 3 lets go, 4 adds a file there, 5 brings a heart. */
  order: d.u32,
  /** 1 throws every file but the first out of the case, 2 deletes a few of the smallest. */
  sweep: d.u32,
  /** The most files one step adds. */
  births: d.u32,
});

export const Nearest = d.struct({ a: d.u32, b: d.u32, da: d.f32, db: d.f32 });

/** Lists, for each tile of the screen, the files nearest to it, and finds a point's among them. */
export function createTiles(
  root: TgpuRoot,
  step: TgpuUniform<typeof Step>,
  items: TgpuBuffer<d.WgslArray<typeof Item>> & StorageFlag,
) {
  const tiles = root.createBuffer(d.arrayOf(d.u32, MAX_TILES * LISTED)).$usage('storage');
  const still = items.as('readonly');
  const listing = tiles.as('mutable');
  const listed = tiles.as('readonly');

  /** Where the list of the tile under a point starts. */
  const listAt = (point: d.v2f) => {
    'use gpu';
    const at = std.clamp(
      d.vec2i(std.floor((point - step.$.tileOrigin) / step.$.tile)),
      d.vec2i(0),
      d.vec2i(step.$.tileCount) - 1,
    );
    return (d.u32(at.y) * step.$.tileCount.x + d.u32(at.x)) * LISTED;
  };

  /** The two packed files whose outlines are nearest to a point. */
  const nearest = (point: d.v2f) => {
    'use gpu';
    const from = listAt(point);
    const found = Nearest({ a: NONE, b: NONE, da: 9, db: 9 });
    for (let k = d.u32(0); k < LISTED; k++) {
      const index = listed.$[from + k];
      if (index === NONE) break;
      if (still.$[index].state === PACKED) {
        const distance = sdItem(still.$[index], point, step.$.time);
        if (distance < found.da) {
          found.b = found.a;
          found.db = found.da;
          found.a = index;
          found.da = distance;
        } else if (distance < found.db) {
          found.b = index;
          found.db = distance;
        }
      }
    }
    return found;
  };

  /** The topmost thrown file over a point and the distance to it, larger ones being nearer the eye. */
  const topmost = (point: d.v2f, margin: number) => {
    'use gpu';
    const from = listAt(point);
    const found = Nearest({ a: NONE, b: NONE, da: 9, db: 9 });
    let largest = d.f32(0);
    for (let k = d.u32(0); k < LISTED; k++) {
      const index = listed.$[from + k];
      if (index === NONE) break;
      if (still.$[index].state !== THROWN || still.$[index].size <= largest) continue;
      const distance = sdItem(still.$[index], point, step.$.time);
      if (distance < margin) {
        found.a = index;
        found.da = distance;
        largest = still.$[index].size;
      }
    }
    return found;
  };

  /** Distance to the nearest thrown file, for its shadow. */
  const aloft = (point: d.v2f) => {
    'use gpu';
    const from = listAt(point);
    let least = d.f32(9);
    for (let k = d.u32(0); k < LISTED; k++) {
      const index = listed.$[from + k];
      if (index === NONE) break;
      if (still.$[index].state === THROWN) {
        least = std.min(least, sdItem(still.$[index], point, step.$.time));
      }
    }
    return least;
  };

  const listKernel = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const columns = step.$.tileCount.x;
    if (gid.x >= columns * step.$.tileCount.y) return;
    const tile = d.vec2f(d.f32(gid.x % columns), d.f32(std.intdiv(gid.x, columns)));
    const centre = step.$.tileOrigin + (tile + 0.5) * step.$.tile;
    const indices = d.arrayOf(d.u32, LISTED)();
    const distances = d.arrayOf(d.f32, LISTED)();
    let count = d.u32(0);
    for (let i = d.u32(0); i < CAPACITY; i++) {
      const state = still.$[i].state;
      if (state === GONE || state === HELD) continue;
      // Skip outlines that cannot be near before measuring them
      const loose = std.distance(still.$[i].position, centre) - still.$[i].size * 1.6;
      if (count === LISTED && loose > distances[LISTED - 1]) continue;
      if (loose > 0.5) continue;
      const distance = sdItem(still.$[i], centre, step.$.time);
      if (count === LISTED && distance >= distances[LISTED - 1]) continue;
      let k = std.min(count, d.u32(LISTED - 1));
      while (k > 0) {
        if (distances[k - 1] <= distance) break;
        distances[k] = distances[k - 1];
        indices[k] = indices[k - 1];
        k -= 1;
      }
      distances[k] = distance;
      indices[k] = i;
      count = std.min(count + 1, d.u32(LISTED));
    }
    // A file farther than the nearest by the tile's diagonal is nearest nowhere in it. A little more
    // keeps the seams the shading reads, and thrown ones overlap, so all over the tile stay
    const reach = std.max(distances[0] + step.$.tile * 1.5 + 0.12, step.$.tile);
    for (let k = d.u32(0); k < LISTED; k++) {
      const kept = k < count && distances[k] < reach;
      listing.$[gid.x * LISTED + k] = std.select(d.u32(NONE), indices[k], kept);
    }
  });

  const pipeline = root.createComputePipeline({ compute: listKernel });
  let total = 1;

  return {
    nearest,
    topmost,
    aloft,

    /** Lays the tiles over the screen from `from` to `to`, in world units. */
    fit(from: d.v2f, to: d.v2f) {
      const width = to.x - from.x;
      const height = to.y - from.y;
      let tile = TILE;
      while (Math.ceil(width / tile) * Math.ceil(height / tile) > MAX_TILES) tile *= 1.1;
      const across = d.vec2u(Math.ceil(width / tile), Math.ceil(height / tile));
      total = across.x * across.y;
      step.patch({ tile, tileOrigin: from, tileCount: across });
    },

    /** Lists the files where they are now, before a step reads them and before a picture does. */
    list(pass: TgpuComputePass) {
      pass.setPipeline(pipeline);
      pass.dispatchWorkgroups(Math.ceil(total / 64));
    },
  };
}
