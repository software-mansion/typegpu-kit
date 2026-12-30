// The caps: a dished, tapered cap near the eye and a plainer one far away, on a stem that shows when
// a key stands high. One drawing for each, over the keys that `keys.ts` lists

import { cameras, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { CAP, middleOf } from './board.ts';
import type { Cells } from './cells.ts';
import type { Keys } from './keys.ts';
import { BOLD, type Legends } from './legends.ts';
import type { Studio } from './studio.ts';

/** A cap's cross-sections from the foot of its stem to the middle of its dish. */
interface Ring {
  readonly y: number;
  /** Half its width, and the radius of its corners. */
  readonly half: number;
  readonly corner: number;
  /** The normal, away from the middle and up. */
  readonly out: number;
  readonly up: number;
  /** 1 on the top, where the legend is. */
  readonly top: number;
}
const FINE: readonly Ring[] = [
  { y: -4, half: 0.33, corner: 0.04, out: 1, up: 0, top: 0 },
  { y: -0.02, half: 0.33, corner: 0.04, out: 1, up: 0, top: 0 },
  { y: 0, half: 0.475, corner: 0.055, out: 1, up: 0.12, top: 0 },
  { y: 0.3, half: 0.448, corner: 0.08, out: 1, up: 0.14, top: 0 },
  { y: 0.6, half: 0.397, corner: 0.105, out: 1, up: 0.24, top: 0 },
  { y: 0.7, half: 0.372, corner: 0.11, out: 0.85, up: 0.55, top: 0 },
  { y: 0.748, half: 0.345, corner: 0.11, out: 0.4, up: 0.92, top: 0.6 },
  { y: 0.757, half: 0.318, corner: 0.105, out: -0.06, up: 1, top: 1 },
  { y: 0.727, half: 0.2, corner: 0.09, out: -0.24, up: 1, top: 1 },
  { y: 0.706, half: 0.085, corner: 0.05, out: -0.11, up: 1, top: 1 },
];
const PLAIN: readonly Ring[] = [
  { y: -4, half: 0.33, corner: 0.04, out: 1, up: 0, top: 0 },
  { y: 0, half: 0.33, corner: 0.04, out: 1, up: 0, top: 0 },
  { y: 0, half: 0.475, corner: 0.07, out: 1, up: 0.14, top: 0 },
  { y: 0.68, half: 0.378, corner: 0.12, out: 0.95, up: 0.35, top: 0 },
  { y: 0.752, half: 0.325, corner: 0.11, out: 0.05, up: 1, top: 1 },
];
/** Edges around each corner. */
const ROUND = { fine: 5, plain: 2 };
/** The middle of the dish. */
const DISH = 0.7;

const Corner = d.struct({ position: d.vec3f, top: d.f32, normal: d.vec3f });

function capOf(rings: readonly Ring[], round: number) {
  const corners: d.InferInput<typeof Corner>[] = [];
  const indices: number[] = [];
  const around = 4 * (round + 1);
  rings.forEach((ring, r) => {
    for (let i = 0; i < around; i++) {
      const quarter = Math.floor(i / (round + 1));
      const angle = ((quarter + (i % (round + 1)) / round) * Math.PI) / 2;
      const [x, z] = [Math.cos(angle), Math.sin(angle)];
      const [sx, sz] = [quarter === 0 || quarter === 3 ? 1 : -1, quarter < 2 ? 1 : -1];
      const straight = ring.half - ring.corner;
      const length = Math.hypot(ring.out, ring.up);
      corners.push({
        position: d.vec3f(sx * straight + x * ring.corner, ring.y, sz * straight + z * ring.corner),
        top: ring.top,
        normal: d.vec3f((x * ring.out) / length, ring.up / length, (z * ring.out) / length),
      });
      const [a, b] = [r * around + i, r * around + ((i + 1) % around)];
      if (r > 0) indices.push(a - around, a, b, a - around, b, b - around);
    }
  });
  const middle = corners.length;
  corners.push({ position: d.vec3f(0, DISH, 0), top: 1, normal: d.vec3f(0, 1, 0) });
  const last = middle - around;
  for (let i = 0; i < around; i++) indices.push(last + i, middle, last + ((i + 1) % around));
  return { corners, indices };
}

/** The caps' meshes in one pair of buffers, with the draw of each. */
export function createCapMeshes(root: TgpuRoot) {
  const fine = capOf(FINE, ROUND.fine);
  const plain = capOf(PLAIN, ROUND.plain);
  const corners = [...fine.corners, ...plain.corners];
  const all = [...fine.indices, ...plain.indices];
  return {
    corners: root.createReadonly(d.arrayOf(Corner, corners.length), corners),
    indices: root.createBuffer(d.arrayOf(d.u16, all.length), all).$usage('index'),
    draws: [
      { indexCount: fine.indices.length, firstIndex: 0, baseVertex: 0 },
      {
        indexCount: plain.indices.length,
        firstIndex: fine.indices.length,
        baseVertex: fine.corners.length,
      },
    ] as const,
  };
}

const CapVertex = d.struct({
  position: d.vec4f,
  at: d.vec3f,
  normal: d.vec3f,
  /** From the middle of the cap's top, in keys. */
  local: d.vec2f,
  /** The height over the cap's skirt, below 0 on its stem. */
  rise: d.f32,
  top: d.f32,
  cap: d.vec3f,
  ink: d.vec3f,
  shown: d.f32,
  bold: d.f32,
  change: d.f32,
  legend: d.u32,
  before: d.u32,
});

/** Half a legend's size and the width of its strokes, on the ordinary keyboard and in the picture. */
const LEGEND = { small: 0.225, large: 0.292, thin: 0.115 };

export function createCaps(options: {
  readonly meshes: ReturnType<typeof createCapMeshes>;
  readonly keys: Keys;
  readonly cells: Cells;
  readonly legends: Legends;
  readonly studio: Studio;
}) {
  const { meshes, keys, cells, legends, studio } = options;
  const states = cells.keys.buffer.as('readonly');

  const drawingOf = (group: 0 | 1) => {
    const listed = keys.seen.groups[group]!;
    return passes.drawing({
      label: group ? 'far caps' : 'caps',
      indices: meshes.indices,
      draw: listed.draw,
      Vertex: CapVertex,
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      interpolate: {
        cap: 'flat',
        ink: 'flat',
        shown: 'flat',
        bold: 'flat',
        change: 'flat',
      },
      at: (vertexIndex, instanceIndex) => {
        'use gpu';
        const slot = listed.slot(instanceIndex);
        const key = states.$[slot];
        const corner = meshes.corners.$[vertexIndex];
        const middle = middleOf(cells.cellOf(slot));
        const centre = (key.left + key.right) * 0.5;
        // The halves of a wide cap move apart, and its middle stretches
        let x = corner.position.x + centre;
        if (corner.position.x > 0) x = corner.position.x + key.right - 0.5;
        if (corner.position.x < 0) x = corner.position.x + key.left + 0.5;
        let z = d.f32(corner.position.z);
        if (z > 0) z += key.deeper;
        const lean = (x - centre) * key.tilt.x + corner.position.z * key.tilt.y;
        const at = d.vec3f(middle.x + x, key.height + corner.position.y + lean, middle.y + z);
        const normal = d.vec3f(
          corner.normal.x - key.tilt.x * corner.normal.y,
          corner.normal.y,
          corner.normal.z - key.tilt.y * corner.normal.y,
        );
        return CapVertex({
          position: cameras.toClip(at),
          at,
          normal,
          local: d.vec2f(x - centre, z - key.deeper * 0.5) / (1 + key.deeper),
          rise: corner.position.y,
          top: corner.top,
          cap: key.cap,
          ink: key.ink,
          shown: key.shown,
          bold: key.bold,
          change: key.change,
          legend: key.legend,
          before: key.before,
        });
      },
      pixelOf: (v) => {
        'use gpu';
        const p = (v.local * d.vec2f(1, -1)) / std.mix(d.f32(LEGEND.small), LEGEND.large, v.bold);
        const change = v.change * v.change * (3 - 2 * v.change);
        const stroke = std.mix(
          legends.distanceTo(v.before, p),
          legends.distanceTo(v.legend, p),
          change,
        );
        const soft = std.max(std.fwidth(p.y) * 0.75, 0.006);
        const wide = std.mix(d.f32(LEGEND.thin), BOLD, v.bold);
        const printed = std.smoothstep(soft, -soft, stroke - wide) * std.step(0.5, v.top);

        const normal = std.normalize(v.normal);
        const way = std.normalize(v.at - cameras.current.$.position);
        let albedo = std.mix(v.cap, v.ink, printed * v.shown);
        if (v.rise < -0.01) albedo = v.cap * 0.4;
        const buried = std.exp(std.min(v.rise - CAP, 0) * 0.75);
        return d.vec4f(studio.light(albedo, v.at, normal, way, buried, 1 - printed * 0.4), 1);
      },
    });
  };

  return [drawingOf(0), drawingOf(1)] as const;
}
