// The cloth as it looks: satin with a sheen along its threads, light through its thin folds, a
// stitched hem, and the handle sewn into the front of it

import { cameras, materials, passes, shading } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Cloth } from './cloth.ts';
import { CLOTH, CLOTH_SIZE } from './stage.ts';
import type { Studio } from './studio.ts';
import { HANDLE_ROW } from './weave.ts';
import { dyeAt, type Print } from './wallpapers.ts';

const { columns: COLUMNS, rows: ROWS, spacing: SPACING } = CLOTH;

const Weft = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  hollow: d.f32,
  normal: d.vec3f,
  /** Metres right of the cloth's middle and towards the viewer from it. */
  at: d.vec2f,
});

/** The handle: columns it spans to each side of the middle, its row, radius and sides. */
const ROD = { reach: 17, row: HANDLE_ROW, radius: 0.013, sides: 12 } as const;
const ROD_RINGS = ROD.reach * 2 + 1;
const ROD_FIRST = COLUMNS / 2 - ROD.reach;
/** Rings that round off each end. */
const CAP = 4;
const RINGS = ROD_RINGS + CAP * 2;

/** Where it was ironed flat in its drawer: metres between its folds, and how far one softens. */
const PRESSED = { every: d.vec2f(0.7, 0.8), soft: 0.024 };

/** How far the folds it was kept in tilt the cloth at a point of it. */
const pressedAt = (at: d.v2f) => {
  'use gpu';
  const off = (std.fract(at / PRESSED.every) - 0.5) * PRESSED.every;
  return std.sign(off) * std.exp(std.abs(off) * (-1 / PRESSED.soft));
};

/** Satin's gloss, stretched across its threads, which run along `thread`. */
const gloss = (thread: d.v3f, half: d.v3f, tight: number) => {
  'use gpu';
  const along = std.dot(thread, half);
  return std.pow(std.max(1 - along * along, 0), tight);
};

export function createVeil(root: TgpuRoot, cloth: Cloth, studio: Studio, print: Print) {
  const placed = cloth.points.buffer.as('readonly');
  const normals = cloth.normals.buffer.as('readonly');
  const { set } = studio;

  const indices = new Uint32Array((COLUMNS - 1) * (ROWS - 1) * 6);
  let filled = 0;
  for (let y = 0; y + 1 < ROWS; y++) {
    for (let x = 0; x + 1 < COLUMNS; x++) {
      const a = y * COLUMNS + x;
      // Alternate the diagonal, so folds look alike both ways
      const quad =
        (x + y) % 2 === 0
          ? [0, 1, COLUMNS, 1, COLUMNS + 1, COLUMNS]
          : [0, 1, COLUMNS + 1, 0, COLUMNS + 1, COLUMNS];
      for (const step of quad) indices[filled++] = a + step;
    }
  }
  const mesh = root
    .createBuffer(d.arrayOf(d.u32, indices.length), (buffer) => buffer.write(indices))
    .$usage('index');

  const drawing = passes.drawing({
    label: 'cloth',
    Vertex: Weft,
    indices: mesh,
    at: (vertexIndex) => {
      'use gpu';
      const world = placed.$[vertexIndex].xyz;
      const normal = normals.$[vertexIndex];
      const flat = d.vec2f(
        d.f32(vertexIndex % COLUMNS) * SPACING - CLOTH_SIZE[0] * 0.5,
        CLOTH_SIZE[1] * 0.5 + CLOTH.ahead - d.f32(std.intdiv(vertexIndex, COLUMNS)) * SPACING,
      );
      return Weft({
        position: cameras.toClip(world),
        world,
        hollow: normal.w,
        normal: normal.xyz,
        at: flat,
      });
    },
    pixelOf: (weft) => {
      'use gpu';
      const edge = std.max(std.length(std.fwidth(weft.at)) * 0.6, 0.0004);
      const right = std.dpdx(weft.world);
      const down = std.dpdy(weft.world);
      const across = std.dpdx(weft.at);
      const along = std.dpdy(weft.at);
      const ink = print.inkAt(weft.at);
      const look = set.$;

      const toEye = cameras.towards(cameras.current.$, weft.world);
      const smooth = std.normalize(weft.normal);
      const facing = std.dot(smooth, toEye) >= 0;
      const side = std.select(d.f32(-1), 1, facing);
      // Which way the cloth's own axis runs in the world, for its threads
      const turn = across.x * along.y - across.y * along.x;
      const axis = (right * along.y - down * across.y) * std.sign(turn);
      const thread = std.normalize(axis - smooth * std.dot(axis, smooth) + d.vec3f(1e-6, 0, 0));
      const cross = std.cross(smooth, thread);

      // Threads, seen until they are finer than two pixels
      const fine = 1100 / look.weave;
      const near = std.saturate(1.5 - edge * fine * 1.6);
      const ply = weft.at * fine;
      const twill = std.sin(ply.x + ply.y * 0.5) * near;
      const nap = std.sin(ply.y * 1.7 - ply.x * 0.3) * near;
      const crease = pressedAt(weft.at) * 0.09;
      const normal = std.normalize(
        smooth * side + thread * (twill * 0.07 + crease.x) + cross * (nap * 0.05 + crease.y),
      );

      const inset = std.min(
        CLOTH_SIZE[0] * 0.5 - std.abs(weft.at.x),
        CLOTH_SIZE[1] * 0.5 - std.abs(weft.at.y - CLOTH.ahead),
      );
      const seam = std.exp(-std.pow((inset - 0.022) / 0.0022, 2));
      const hem = std.smoothstep(0.0225, 0.0215, inset);

      let dye = dyeAt(look.wallpaper, weft.at, edge);
      // A soft shade round the print sets it off from a light dye
      dye *= 1 - ink.y * 0.78;
      dye = std.mix(dye, look.print, ink.x * 0.96);
      dye = std.mix(std.mix(dye, look.reverse, 0.5), dye, std.select(d.f32(0), 1, facing));
      dye *= 1 - seam * 0.45 - hem * 0.08;
      dye *= 1 + twill * 0.05;

      const point = shading.pointAt(weft.world, normal);
      const satin = materials.glossy(dye, look.rough);
      // Hollows keep less of the room's light than ridges
      satin.occlusion = std.saturate(1 - weft.hollow * side * 1.6);
      if (shading.occlusion.$ !== null) {
        satin.occlusion *= shading.occlusion.$(weft.world);
      }
      let light = shading.ambient.$(satin, point);

      const env = shading.settings();
      const toSun = shading.towardsSun();
      const share = shading.sunShare(point);
      const sun = env.sunColor * env.sunIntensity;
      light += shading.pbr(satin, point, toSun, sun * share);

      const half = std.normalize(toSun + toEye);
      const lit = std.saturate(std.dot(normal, toSun) * 1.5 + 0.1);
      const shine = gloss(thread, half, d.f32(60)) * 0.12 + gloss(cross, half, d.f32(20)) * 0.05;
      const graze = std.pow(1 - std.saturate(std.dot(normal, toEye)), 3.5);
      const silk = std.mix(dye, d.vec3f(1), 0.35);
      light += silk * sun * (shine * lit * share * look.sheen);
      light += silk * (graze * 0.1 * look.sheen * satin.occlusion * (0.35 + 0.65 * share));
      // Light that comes through from behind
      const through = std.saturate(-std.dot(normal, toSun));
      light += dye * dye * sun * (through * 0.5);
      return d.vec4f(light, 1);
    },
    draw: (pass) => pass.drawIndexed(indices.length),
  });

  const Rung = d.struct({ position: d.vec4f, world: d.vec3f, normal: d.vec3f });
  const spineAt = (ring: number) => {
    'use gpu';
    const column = std.clamp(ring, 0, ROD_RINGS - 1) + ROD_FIRST;
    return placed.$[d.u32(ROD.row * COLUMNS + column)].xyz;
  };
  const rodIndices: number[] = [];
  for (let ring = 0; ring + 1 < RINGS; ring++) {
    for (let k = 0; k < ROD.sides; k++) {
      const a = ring * ROD.sides + k;
      const b = ring * ROD.sides + ((k + 1) % ROD.sides);
      rodIndices.push(a, b, a + ROD.sides, b, b + ROD.sides, a + ROD.sides);
    }
  }
  /** The home bar, a rod in a sleeve along the front hem. */
  const handle = passes.drawing({
    label: 'handle',
    Vertex: Rung,
    indices: root.createBuffer(d.arrayOf(d.u32, rodIndices.length), rodIndices).$usage('index'),
    at: (vertexIndex) => {
      'use gpu';
      const ring = d.i32(std.intdiv(vertexIndex, ROD.sides)) - CAP;
      const middle = spineAt(ring);
      const axis = std.normalize(
        spineAt(std.min(ring, ROD_RINGS - 3) + 2) - spineAt(std.max(ring, 2) - 2),
      );
      const past = std.max(d.f32(-ring), d.f32(ring - ROD_RINGS + 1));
      const angle = (std.max(past, 0) / CAP) * (Math.PI / 2);
      const end = std.select(d.f32(1), -1, ring < 0);
      const above = std.normalize(std.cross(axis, d.vec3f(0.02, 0.1, 1)));
      const beside = std.cross(axis, above);
      const round = (d.f32(vertexIndex % ROD.sides) / ROD.sides) * Math.PI * 2;
      const spoke = above * std.cos(round) + beside * std.sin(round);
      const normal = spoke * std.cos(angle) + axis * (std.sin(angle) * end);
      const world = middle + normal * ROD.radius;
      return Rung({ position: cameras.toClip(world), world, normal });
    },
    pixelOf: (rung) => {
      'use gpu';
      const point = shading.pointAt(rung.world, rung.normal);
      const lacquer = materials.glossy(d.vec3f(0.9, 0.87, 0.82), 0.16);
      return d.vec4f(shading.shade(lacquer, point), 1);
    },
    draw: (pass) => pass.drawIndexed(rodIndices.length),
  });

  return { drawing, handle };
}
