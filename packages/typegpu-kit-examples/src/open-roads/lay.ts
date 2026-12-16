// What stands where: buildings beside roads, plants on open ground, boats on deep lakes and crops
// on fields. Each piece shrinks away when replaced and grows in with a subtle bounce

import { hexToRgb, srgbToLinear } from '@typegpu/color';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { lampOf } from './glow.ts';
import { CELLS, STEPS, type Grid } from './grid.ts';
import { WET, type Ground } from './land.ts';
import { CROPS, hex } from './palette.ts';
import { model, modelOf, NOTHING, nothing, Piece } from './piece.ts';
import type { Relief } from './relief.ts';
import { SIDES } from './rules.ts';
import { PAVED, type Display } from './shown.ts';
import { BUILDINGS } from './tiles.ts';

export const PER_CELL = 2;
export const GROWN = 1.6 + 0.7 + 0.25;

const lin = (s: string) => srgbToLinear(hexToRgb(s));
const ROOFS = tgpu.const(
  d.arrayOf(d.vec3f, 6),
  ['#db664a', '#a85447', '#6b80a1', '#d69e57', '#739175', '#b3a899'].map((c) => lin(c).mul(1.5)),
);
const LEAVES = tgpu.const(
  d.arrayOf(d.vec3f, 6),
  ['#6e993d', '#578742', '#8fa340', '#e3ab38', '#de7530', '#b84a33'].map(lin),
);
const DISTRICTS = tgpu.const(
  d.arrayOf(d.vec2u, 4),
  Object.values(BUILDINGS).map((names) => d.vec2u(modelOf(names[0]), names.length)),
);

export const isBuilding = (m: number) => {
  'use gpu';
  return m >= model('house-a') && m < model('lamp');
};

export function createLaying(
  root: TgpuRoot,
  grid: Grid,
  land: Ground,
  display: Display,
  relief: Relief,
) {
  const buffer = root
    .createBuffer(d.arrayOf(Piece, CELLS * PER_CELL))
    .$usage('storage')
    .$name('pieces');
  const cropsBuffer = root.createBuffer(d.arrayOf(d.vec3f, CELLS)).$usage('storage').$name('crops');
  const rows = buffer.as('mutable');
  const crops = cropsBuffer.as('mutable');
  const { now } = grid;
  const { shown } = display;
  const lampAt = lampOf(display);

  const plantOn = (cell: d.v2i, i: number, surface: d.v4f, steep: number, first: boolean) => {
    'use gpu';
    const warmth = land.land.$[i].warmth;
    const hot = warmth > 0.42;
    const cold = warmth < -0.34;
    const town = shown.$[i].site.town;
    const chance = randf.sample();
    const rare = randf.sample();
    const kind = randf.sample();
    const pos = d.vec3f(randf.sample() - 0.5, 0, randf.sample() - 0.5) * 0.68;
    const angle = randf.sample() * (Math.PI * 2);
    const row = nothing();
    row.forward = d.vec3f(-std.sin(angle), 0, std.cos(angle));
    row.size = std.mix(0.65, 1.1, randf.sample());
    row.tint = d.vec3f(1);
    if (first && town < 0.05 && rare < 0.008 && steep < 0.25) {
      row.model = std.select(d.u32(model('tent')), model('windmill'), surface.x > 2.2);
      row.size = 1;
      return row;
    }
    if (steep > 1.1) return nothing();
    row.position = d.vec3f(pos);
    const damp = surface.x - surface.w < 0.45;
    let wooded =
      std.saturate(land.land.$[i].woods * 0.8 + 0.12 - town * 0.9) *
      (1 - std.smoothstep(3.4, 5.2, surface.x - warmth * 2));
    if (hot) wooded = std.select(wooded * 0.18 + 0.03, 0.4, damp);
    if (chance < wooded) {
      if (hot) {
        row.model =
          std.select(d.u32(model('cactus')), model('palm'), damp) +
          std.select(d.u32(0), 1, kind > 0.5);
      } else if (cold || std.saturate(surface.x * 0.22 - 0.35 - warmth * 0.6) > kind) {
        row.model = model('tree-pine') + std.select(d.u32(0), 1, kind > 0.4);
        const frost = std.max(
          std.smoothstep(-0.3, -0.6, warmth) * 0.8,
          std.smoothstep(2.8, 4.6, surface.x) * 0.6,
        );
        row.tint = std.mix(hex('#386b4d'), hex('#dbebf5'), frost * (0.6 + rare * 0.4));
      } else {
        const autumn = perlin2d.sample(d.vec2f(cell) * 0.045 + 61.3) * 2.6 + kind * 0.5 - 0.15;
        row.model = model('tree') + std.select(d.u32(0), 1, kind > 0.55);
        row.tint = d.vec3f(
          LEAVES.$[std.max(d.u32(std.saturate(autumn) * 5.99), d.u32(kind * 2.99))],
        );
      }
    } else if (chance > 0.92 && !cold) {
      const rocky = hot || kind > 0.88 || steep > 0.6;
      row.model = std.select(d.u32(model('grass')), model('rocks'), rocky);
      const rock = std.mix(hex('#999691'), hex('#bf855c'), std.smoothstep(0, 0.5, warmth));
      row.tint = std.select(hex('#80a84d'), rock, rocky);
      if (rocky) row.size *= 0.35 + rare * 0.55;
    }
    return row;
  };

  const lay = grid.kernel('lay pieces', (i) => {
    'use gpu';
    const cell = grid.cellAt(i);
    const at = grid.worldAt(d.vec2f(cell) + 0.5);
    const here = shown.$[i];
    const paved = (here.look & PAVED) !== 0;
    const surface = relief.surfaceIn(cell, d.vec2f(0.5));
    const steep = relief.steepIn(cell);
    const open = here.look === here.next && here.at >= 0 && (here.look & 255) === 0;
    const wet = (here.site.kind & WET) !== 0 || surface.w > surface.x + 0.02;

    const strip = std.floor(d.f32(cell.y) / 3);
    randf.seed2(d.vec2f(strip, 7.7));
    randf.seed2(d.vec2f(std.floor(d.f32(cell.x) / 5 + randf.sample()), strip) + 0.37);
    const crop = d.u32(randf.sample() * (CROPS + 0.99));
    const runs = std.select(d.f32(0), 1, randf.sample() > 0.5);
    const sown = open && !paved && !wet && crop > 0 && here.site.farm > 0.5 && steep < 0.45;
    let sowing = d.vec3f(crops.$[i]);
    const grows = now.$.dt / 0.8;
    const matches = sown && sowing.x === d.f32(crop) && sowing.y === runs;
    sowing.z = std.saturate(sowing.z + std.select(-grows * 2, grows, matches));
    if (sowing.z <= 0) sowing = d.vec3f(d.f32(crop), runs, 0);
    crops.$[i] = d.vec3f(sowing);

    randf.seed2(d.vec2f(cell) + 0.71);
    const first = d.u32(randf.sample() * 4);
    let side = d.u32(SIDES);
    for (let k = d.u32(0); k < SIDES; k++) {
      const turned = (first + k) & 3;
      const p = cell + STEPS.$[turned];
      if (
        open &&
        !wet &&
        steep < 0.5 &&
        side === SIDES &&
        grid.inside(p) &&
        display.openAt(grid.indexOf(p)) !== 0
      ) {
        side = turned;
      }
    }
    const lot =
      side < SIDES && randf.sample() < std.mix(d.f32(0.07), 0.94, std.sqrt(here.site.town));
    const since = now.$.time - here.at;
    const lamp = lampAt(i, cell);

    for (let k = d.u32(0); k < PER_CELL; k++) {
      let row = nothing();
      let takes = d.f32(0.5);
      randf.seed3(d.vec3f(d.vec2f(cell), d.f32(k) + 1));
      const low = surface.x - steep * 0.42;
      if (lot) {
        takes = 0.7;
        let district = std.select(d.u32(0), 3, perlin2d.sample(d.vec2f(cell) * 0.11 + 11.7) > 0.16);
        if (paved)
          district = std.select(d.u32(1), 2, here.site.centre > 0.62 && randf.sample() < 0.45);
        const kinds = DISTRICTS.$[district];
        if (k === 0 && since > randf.sample() * 1.6 && low > surface.w) {
          const step = STEPS.$[side];
          row.model = kinds.x + (d.u32(randf.sample() * d.f32(kinds.y)) % kinds.y);
          row.position = d.vec3f(at.x, low + std.select(d.f32(0), 0.027, paved), at.y);
          row.forward = d.vec3f(-d.f32(step.x), 0, -d.f32(step.y));
          row.tint = d.vec3f(ROOFS.$[d.u32(randf.sample() * 6) % 6]);
          row.size = 1;
        }
      } else if (open && wet) {
        const deep = surface.w - surface.x > 0.5 && land.land.$[i].warmth > -0.4;
        if (k === 0 && deep && randf.sample() < 0.008 && here.site.kind !== 0) {
          const a = randf.sample() * (Math.PI * 2);
          row.model = model('sloop') + std.select(d.u32(0), 1, randf.sample() > 0.5);
          row.position = d.vec3f(at.x, surface.w, at.y);
          row.forward = d.vec3f(-std.sin(a), 0, std.cos(a));
          row.tint = d.vec3f(1);
          row.size = 1;
        }
      } else if (open && !paved && !sown && since > randf.sample() * 0.5) {
        row = plantOn(cell, i, surface, steep, k === 0);
        const foot = relief.surfaceIn(cell, row.position.xz + 0.5).x;
        row.position = d.vec3f(at.x + row.position.x, foot, at.y + row.position.z);
      } else if (k === 0 && lamp.z > 0) {
        row.model = model('lamp');
        const foot = relief.surfaceIn(cell, lamp.xy + 0.5).x;
        row.position = d.vec3f(at.x + lamp.x, foot, at.y + lamp.y);
        row.forward = std.select(d.vec3f(0, 0, -1), d.vec3f(1, 0, 0), lamp.x !== 0);
        row.tint = d.vec3f(1);
        row.size = 1;
      }

      const slot = i * PER_CELL + k;
      const was = Piece(rows.$[slot]);
      let next = Piece(row);
      next.grown = std.min(was.grown + now.$.dt / takes, 1);
      const dp = was.position.xz - row.position.xz;
      const same = std.dot(dp, dp) <= 1e-4 && std.dot(was.forward, row.forward) > 0.999;
      if (was.model !== row.model || !same) {
        next = Piece(was);
        next.grown = was.grown - now.$.dt / 0.25;
        if (was.model >= NOTHING || next.grown <= 0) {
          next = Piece(row);
          next.grown = 0;
        }
      }
      next.moved = d.vec3f(0, surface.x - surface.y + here.height - here.was, 0);
      if (next.model < NOTHING && next.model !== row.model) next.position.y += next.moved.y;
      const u = std.max(next.grown, 0) - 1;
      const tall = 1 + u * u * (2.6 * u + 1.6);
      next.up = next.size * tall;
      next.across =
        next.size * std.select(tall, std.min(next.grown, 1) * 0.3 + 0.7, isBuilding(next.model));
      rows.$[slot] = Piece(next);
    }
  });

  return {
    buffer,
    crops: cropsBuffer,
    initAsync: lay.initAsync,
    step: lay.run,
    reset() {
      for (const made of [buffer, cropsBuffer]) made.clear();
    },
    destroy() {
      for (const made of [buffer, cropsBuffer]) made.destroy();
    },
  };
}
