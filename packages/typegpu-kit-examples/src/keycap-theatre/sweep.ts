// What stands around the keys: the seamless floor of the studio, which is the plate of the endless
// board once it has opened, and the case of the ordinary keyboard

import { cameras, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { Board } from './board.ts';
import { COLUMNS, ROWS } from './layout.ts';
import { Palette } from './palette.ts';
import { CASE, type Studio } from './studio.ts';

const SIZE = 1200;
/** How much of the sweep's colour the plate under the open board has. */
const PLATE = 0.42;
const FloorVertex = d.struct({ position: d.vec4f, at: d.vec3f });

/** The case's cross-section: how far out of the keys, how high, and its normal out and up. */
const PROFILE = [
  [CASE.reach - 0.07, -0.6, 1, 0],
  [CASE.reach, 0.1, 1, 0.05],
  [CASE.reach - 0.01, CASE.height - 0.16, 1, 0.12],
  [CASE.reach - 0.06, CASE.height - 0.04, 0.7, 0.7],
  [CASE.reach - 0.17, CASE.height, 0.08, 1],
  [CASE.gap + 0.1, CASE.height, -0.05, 1],
  [CASE.gap + 0.02, CASE.height - 0.05, -0.8, 0.6],
  [CASE.gap, CASE.height - 0.14, -1, 0],
  [CASE.gap, -0.6, -1, 0],
] as const;
const ROUND = 12;
/** The radius of the corner that the keys sit in. */
const INNER = 0.12;

const Edge = d.struct({ position: d.vec3f, normal: d.vec3f });
const CaseVertex = d.struct({ position: d.vec4f, at: d.vec3f, normal: d.vec3f });

function caseOf() {
  const edges: d.InferInput<typeof Edge>[] = [];
  const indices: number[] = [];
  const around = 4 * (ROUND + 1);
  PROFILE.forEach(([out, y, side, up], r) => {
    for (let i = 0; i < around; i++) {
      const quarter = Math.floor(i / (ROUND + 1));
      const angle = ((quarter + (i % (ROUND + 1)) / ROUND) * Math.PI) / 2;
      const [x, z] = [Math.cos(angle), Math.sin(angle)];
      const [sx, sz] = [quarter === 0 || quarter === 3 ? 1 : -1, quarter < 2 ? 1 : -1];
      const length = Math.hypot(side, up);
      edges.push({
        position: d.vec3f(
          sx * (COLUMNS / 2 - INNER) + x * (INNER + out),
          y,
          sz * (ROWS / 2 - INNER) + z * (INNER + out),
        ),
        normal: d.vec3f((x * side) / length, up / length, (z * side) / length),
      });
      const [a, b] = [r * around + i, r * around + ((i + 1) % around)];
      if (r > 0) indices.push(a - around, a, b, a - around, b, b - around);
    }
  });
  return { edges, indices };
}

export function createSweep(
  root: TgpuRoot,
  options: {
    readonly board: TgpuUniform<typeof Board>;
    readonly palette: TgpuUniform<typeof Palette>;
    readonly studio: Studio;
  },
) {
  const { board, palette, studio } = options;

  const floor = passes.drawing({
    label: 'floor',
    draw: (pass) => pass.draw(6),
    Vertex: FloorVertex,
    at: (vertexIndex, _instance) => {
      'use gpu';
      const corner = d.vec2f(
        d.f32(vertexIndex === 1 || vertexIndex === 2 || vertexIndex === 4),
        d.f32(vertexIndex === 2 || vertexIndex === 4 || vertexIndex === 5),
      );
      const flat = (corner - 0.5) * SIZE + cameras.current.$.position.xz;
      const at = d.vec3f(flat.x, 0, flat.y);
      return FloorVertex({ position: cameras.toClip(at), at });
    },
    pixelOf: ({ at }) => {
      'use gpu';
      // The plate shows between the keys, under the ordinary ones and wherever the board is open
      const open = std.smoothstep(0, 3, board.$.reach - std.distance(at.xz, board.$.source));
      const plate = std.max(
        open,
        std.step(studio.pastKeys(at.xz), CASE.gap) * std.smoothstep(0.3, 0.8, board.$.casing),
      );
      const albedo = std.mix(palette.$.floor, palette.$.floor * PLATE, plate);
      const way = std.normalize(at - cameras.current.$.position);
      const lit = studio.light(albedo, at, d.vec3f(0, 1, 0), way, 1 - plate * 0.5, 0.25);
      // A pool of light around the product
      const middle = board.$.home + d.vec2f(7.5, 2);
      const eye = std.distance(cameras.current.$.position.xz, middle);
      const far = (std.length((at.xz - middle) * d.vec2f(1, 1.25)) * 20) / std.max(eye, 20);
      return d.vec4f(lit * std.mix(std.mix(1.12, 0.6, std.smoothstep(4, 34, far)), 1, plate), 1);
    },
  });

  const { edges, indices } = caseOf();
  const shape = root.createReadonly(d.arrayOf(Edge, edges.length), edges);
  const order = root.createBuffer(d.arrayOf(d.u16, indices.length), indices).$usage('index');
  const casing = passes.drawing({
    label: 'case',
    indices: order,
    draw: (pass) => pass.drawIndexed(indices.length),
    Vertex: CaseVertex,
    at: (vertexIndex, _instance) => {
      'use gpu';
      const edge = shape.$[vertexIndex];
      const middle = board.$.home + d.vec2f(COLUMNS, ROWS) / 2;
      const at = edge.position + d.vec3f(middle.x, (board.$.casing - 1) * 1.4, middle.y);
      return CaseVertex({ position: cameras.toClip(at), at, normal: edge.normal });
    },
    pixelOf: (v) => {
      'use gpu';
      const way = std.normalize(v.at - cameras.current.$.position);
      const deep = std.max(CASE.height - v.at.y, 0);
      // The wall around the keys is in their shade
      const inner = std.smoothstep(CASE.gap + 0.1, CASE.gap, studio.pastKeys(v.at.xz));
      const buried = std.exp(-deep * 0.5) * (1 - inner * std.smoothstep(0, 0.2, deep) * 0.8);
      const lit = studio.light(palette.$.casing, v.at, std.normalize(v.normal), way, buried, 0.8);
      return d.vec4f(lit, 1);
    },
  });

  return { floor, casing };
}
