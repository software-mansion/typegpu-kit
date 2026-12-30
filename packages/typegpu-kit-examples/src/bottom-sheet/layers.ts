// Keeps the layers of the folded sheet apart: a spatial hash finds the points of other layers near
// each point, which then move apart

import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { createPoints, eachPoint, EMPTY, kernel, materialOf, type Points } from './grid.ts';
import { POINTS } from './layout.ts';

/** Distance two layers of the sheet keep, and the hash that finds them. */
const THICK = 0.04;
const CELL = 0.05;
const BUCKETS = 1 << 16;
/** The most neighbours a point looks at in one cell. */
const LONGEST = 24;

const cellOf = (p: d.v3f) => {
  'use gpu';
  return d.vec3i(std.floor(p / CELL));
};

const bucketOf = (cell: d.v3i) => {
  'use gpu';
  const mixed = (cell.x * 73856093) ^ (cell.y * 19349663) ^ (cell.z * 83492791);
  return d.u32(mixed) & (BUCKETS - 1);
};

/** Parts the layers of the points `at`, and slows by `speed` those that rub. */
export function createLayers(root: TgpuRoot, at: Points, speed: Points) {
  const shove = createPoints(root, 'sheet shove');
  const heads = root.createMutable(d.arrayOf(d.atomic(d.u32), BUCKETS)).$name('sheet cells');
  const following = root.createMutable(d.arrayOf(d.u32, POINTS)).$name('sheet cell links');

  const sweep = eachPoint(({ gid }) => {
    'use gpu';
    if (gid.x >= BUCKETS) return;
    std.atomicStore(heads.$[gid.x], EMPTY);
  });
  const link = eachPoint(({ gid }) => {
    'use gpu';
    if (gid.x >= POINTS) return;
    const bucket = bucketOf(cellOf(at.$[gid.x].xyz));
    following.$[gid.x] = std.atomicExchange(heads.$[bucket], gid.x);
  });

  /** Measures how far each point must move to leave the other layers of the sheet. */
  const part = eachPoint(({ gid }) => {
    'use gpu';
    if (gid.x >= POINTS) return;
    const p = at.$[gid.x].xyz;
    const m = materialOf(gid.x);
    const home = cellOf(p);
    let push = d.vec3f();
    let touching = d.f32(0);
    for (let c = 0; c < 27; c++) {
      const offset = d.vec3i(c % 3, std.intdiv(c, 3) % 3, std.intdiv(c, 9)) - 1;
      let other = std.atomicLoad(heads.$[bucketOf(home + offset)]);
      for (let k = 0; k < LONGEST; k++) {
        if (other === EMPTY) break;
        const away = p - at.$[other].xyz;
        const distance = std.length(away);
        const woven = std.distance(m, materialOf(other));
        if (distance < THICK && distance > 1e-5 && woven > THICK * 2.5) {
          push += away * ((THICK - distance) / distance);
          touching += 1;
        }
        other = following.$[other];
      }
    }
    shove.$[gid.x] = d.vec4f((push * 0.5) / std.max(touching * 0.6, 1), touching);
  });
  const parted = eachPoint(({ gid }) => {
    'use gpu';
    if (gid.x >= POINTS) return;
    const push = shove.$[gid.x];
    if (push.w === 0) return;
    at.$[gid.x] += d.vec4f(push.xyz, 0);
    // Layers that touch rub, and slow each other
    speed.$[gid.x] *= 0.985;
  });

  const stages = [
    kernel(root, sweep, BUCKETS),
    kernel(root, link),
    kernel(root, part),
    kernel(root, parted),
  ];
  return {
    record(pass: TgpuComputePass) {
      for (const stage of stages) stage(pass);
    },
  };
}
