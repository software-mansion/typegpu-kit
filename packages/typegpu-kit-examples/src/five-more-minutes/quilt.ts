import { passes, shading } from '@typegpu/kit';
import * as cameras from '@typegpu/kit/cameras';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Duvet } from './duvet.ts';
import type { Page } from './page.ts';
import { createSewing, Fabric, GINGHAM, puckers } from './sewing.ts';
import { ACROSS, ALONG, LAYER, LENGTH, SPACING, WIDTH } from './layout.ts';

/** Drawn vertices per particle along each side of the duvet. */
const FINER = 2;
const COLS = (ACROSS - 1) * FINER + 1;
const ROWS = (ALONG - 1) * FINER + 1;
const SHEET = COLS * ROWS;
const FINE = SPACING / FINER;
const GROUP = 64;
const GROUPS = Math.ceil((SHEET * 2) / GROUP);
const INDICES = (COLS - 1) * (ROWS - 1) * 6;
/** Radius of the piping round the hem, and points round it. */
const PIPING = 0.0125;
const ROUND = 8;
const HEMS = 2 * (COLS - 1) + 2 * (ROWS - 1);
const PIPING_INDICES = HEMS * ROUND * 6;

/** A point on the duvet with the directions a hand on it takes. */
const Spot = d.struct({ at: d.vec3f, along: d.vec3f, back: d.vec3f });

export type Quilt = ReturnType<typeof createQuilt>;

/** Cubic B-spline weights at `t` past the second of four points. */
const weights = (t: number) => {
  'use gpu';
  const s = 1 - t;
  return (
    d.vec4f(s * s * s, 3 * t * t * t - 6 * t * t + 4, 3 * s * s * s - 6 * s * s + 4, t * t * t) / 6
  );
};

/** The vertex of the hem `k` steps round it from the corner at the pillow, on the left. */
const hemAt = (k: number) => {
  'use gpu';
  const at = k % HEMS;
  if (at < COLS - 1) return d.vec2i(d.i32(at), 0);
  if (at < COLS + ROWS - 2) return d.vec2i(COLS - 1, d.i32(at - (COLS - 1)));
  if (at < 2 * COLS + ROWS - 3) {
    return d.vec2i(d.i32(2 * COLS + ROWS - 3 - at), ROWS - 1);
  }
  return d.vec2i(0, d.i32(HEMS - at));
};

/** Draws the duvet's two layers and its piping, smoothed from the simulated particles. */
export function createQuilt(root: TgpuRoot, duvet: Duvet, page: Page['ink']) {
  const spots = root.createBuffer(d.arrayOf(d.vec4f, SHEET * 2)).$usage('storage');
  const turns = root.createBuffer(d.arrayOf(d.vec4f, SHEET * 2)).$usage('storage');
  const spotsRW = spots.as('mutable');
  const spotsIn = spots.as('readonly');
  const turnsRW = turns.as('mutable');
  const turnsIn = turns.as('readonly');
  const { pressed, pixelOf } = createSewing(root, page);

  const particle = (i: number, j: number, layer: number) => {
    'use gpu';
    const x = d.u32(std.clamp(i, 0, ACROSS - 1));
    const y = d.u32(std.clamp(j, 0, ALONG - 1));
    return duvet.points.$[d.u32(layer) * LAYER + y * ACROSS + x].xyz;
  };

  const place = tgpu.computeFn({
    workgroupSize: [GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= SHEET * 2) return;
    const layer = d.u32(gid.x >= SHEET);
    const flat = gid.x % SHEET;
    const at = d.vec2u(flat % COLS, std.intdiv(flat, COLS));
    const base = d.vec2i(at / FINER);
    const part = d.vec2f(at % FINER) / FINER;
    const wx = weights(part.x);
    const wy = weights(part.y);
    let p = d.vec3f();
    for (const y of tgpu.unroll(std.range(4))) {
      let line = d.vec3f();
      for (const x of tgpu.unroll(std.range(4))) {
        line += particle(base.x + x - 1, base.y + y - 1, layer) * wx[x];
      }
      p += line * wy[y];
    }
    const across = particle(base.x + 1, base.y, layer) - particle(base.x - 1, base.y, layer);
    const down = particle(base.x, base.y + 1, layer) - particle(base.x, base.y - 1, layer);
    const normal = std.cross(down, across);
    const side = std.select(d.f32(-1), d.f32(1), layer === 0);
    const lift = puckers(d.vec2f(at) * FINE) * side;
    spotsRW.$[gid.x] = d.vec4f(
      p + normal * (lift / std.max(std.length(normal), 1e-9)),
      d.f32(layer),
    );
  });

  const spot = (x: number, y: number, layer: number) => {
    'use gpu';
    return spotsIn.$[
      d.u32(layer) * SHEET +
        d.u32(std.clamp(y, 0, ROWS - 1)) * COLS +
        d.u32(std.clamp(x, 0, COLS - 1))
    ].xyz;
  };

  const turn = tgpu.computeFn({
    workgroupSize: [GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= SHEET * 2) return;
    const layer = d.u32(gid.x >= SHEET);
    const flat = gid.x % SHEET;
    const x = d.i32(flat % COLS);
    const y = d.i32(std.intdiv(flat, COLS));
    const across = spot(x + 1, y, layer) - spot(x - 1, y, layer);
    const down = spot(x, y + 1, layer) - spot(x, y - 1, layer);
    const side = std.select(d.f32(-1), d.f32(1), layer === 0);
    const raw = std.cross(down, across) * side;
    const normal = raw / std.max(std.length(raw), 1e-9);
    // How far the neighbours a few steps out rise over the tangent plane
    const here = spot(x, y, layer);
    const round =
      spot(x + 4, y, layer) + spot(x - 4, y, layer) + spot(x, y + 4, layer) + spot(x, y - 4, layer);
    const crease = std.dot(round * 0.25 - here, normal) / (FINE * 4);
    turnsRW.$[gid.x] = d.vec4f(normal, crease);
  });

  const placing = root.createComputePipeline({ compute: place });
  const turning = root.createComputePipeline({ compute: turn });

  const indices = root.createBuffer(d.arrayOf(d.u32, INDICES), (buffer) => {
    const list = new Uint32Array(INDICES);
    let k = 0;
    for (let y = 0; y < ROWS - 1; y++) {
      for (let x = 0; x < COLS - 1; x++) {
        const a = y * COLS + x;
        const b = a + COLS;
        list.set([a, b, a + 1, a + 1, b, b + 1], k);
        k += 6;
      }
    }
    buffer.write(list.buffer);
  });
  const sheetIndices = indices.$usage('index');

  const sheet = passes.drawing({
    label: 'duvet',
    Vertex: Fabric,
    indices: sheetIndices,
    draw: (pass) => pass.drawIndexed(INDICES, 2),
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const k = instanceIndex * SHEET + vertexIndex;
      const world = spotsIn.$[k];
      const turned = turnsIn.$[k];
      return Fabric({
        position: cameras.toClip(world.xyz),
        world: world.xyz,
        normal: turned.xyz,
        cloth: d.vec2f(d.f32(vertexIndex % COLS), d.f32(std.intdiv(vertexIndex, COLS))) * FINE,
        lining: d.f32(instanceIndex),
        crease: turned.w,
      });
    },
    pixelOf,
  });

  const hemSpot = (k: number) => {
    'use gpu';
    const at = hemAt(k);
    return (spot(at.x, at.y, 0) + spot(at.x, at.y, 1)) * 0.5;
  };

  const Cord = d.struct({ position: d.vec4f, world: d.vec3f, normal: d.vec3f });
  const CORNERS = tgpu.const(d.arrayOf(d.vec2u, 6), [
    d.vec2u(0, 0),
    d.vec2u(1, 0),
    d.vec2u(0, 1),
    d.vec2u(0, 1),
    d.vec2u(1, 0),
    d.vec2u(1, 1),
  ]);
  const piping = passes.drawing({
    label: 'piping',
    Vertex: Cord,
    draw: (pass) => pass.draw(PIPING_INDICES),
    at: (vertexIndex) => {
      'use gpu';
      const quad = std.intdiv(vertexIndex, 6);
      const corner = CORNERS.$[vertexIndex % 6];
      const k = std.intdiv(quad, ROUND) + corner.x;
      const angle = (d.f32((quad % ROUND) + corner.y) / ROUND) * Math.PI * 2;
      const middle = hemSpot(k + HEMS);
      const along = std.normalize(hemSpot(k + HEMS + 1) - hemSpot(k + HEMS - 1) + 1e-6);
      const at = hemAt(k);
      const up = turnsIn.$[d.u32(at.y) * COLS + d.u32(at.x)].xyz;
      const side = std.normalize(std.cross(along, up) + 1e-6);
      const over = std.cross(side, along);
      const normal = side * std.cos(angle) + over * std.sin(angle);
      const world = middle + normal * PIPING;
      return Cord({ position: cameras.toClip(world), world, normal });
    },
    pixelOf: (vertex) => {
      'use gpu';
      const point = shading.pointAt(vertex.world, vertex.normal);
      const material = shading.Material();
      material.color = d.vec3f(GINGHAM);
      material.roughness = 0.7;
      material.occlusion = 0.9;
      return d.vec4f(shading.shade(material, point), 1);
    },
  });

  /** The fabric's frame at a drawn vertex of the top layer: along it towards the feet, and out. */
  const frameAt = (vertex: number) => {
    'use gpu';
    const x = d.i32(vertex % COLS);
    const y = d.i32(std.intdiv(vertex, COLS));
    const down = spot(x, y + 3, 0) - spot(x, y - 3, 0);
    return Spot({
      at: spot(x, y, 0),
      along: std.normalize(down + d.vec3f(0, 0, 1e-6)),
      back: turnsIn.$[vertex].xyz,
    });
  };

  return {
    drawings: [sheet, piping],
    pressed,
    frameAt,

    /** Smooths the particles into the drawn surface, after the simulation's last step. */
    prepare(pass: TgpuComputePass) {
      placing.with(pass).dispatchWorkgroups(GROUPS);
      turning.with(pass).dispatchWorkgroups(GROUPS);
    },
  };
}

/** The particle, and the drawn vertex, nearest a point on the fabric, in metres. */
export const particleAt = (x: number, y: number) =>
  Math.round((std.clamp(y, 0, LENGTH) / LENGTH) * (ALONG - 1)) * ACROSS +
  Math.round((std.clamp(x, 0, WIDTH) / WIDTH) * (ACROSS - 1));
export const vertexAt = (x: number, y: number) =>
  Math.round((std.clamp(y, 0, LENGTH) / LENGTH) * (ROWS - 1)) * COLS +
  Math.round((std.clamp(x, 0, WIDTH) / WIDTH) * (COLS - 1));
