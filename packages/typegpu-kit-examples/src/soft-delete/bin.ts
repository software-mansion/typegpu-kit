import { srgbToLinear } from '@typegpu/color';
import { cameras, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { BIN } from './ground.ts';
import { FILTER } from './shade.ts';
import { BOUNCE, hazed, SKYLIGHT, SUN, SUNLIGHT } from './light.ts';

const TURNS = 72;
const STEEL = srgbToLinear(d.vec3f(0.66, 0.72, 0.76));
const PAINT = srgbToLinear(d.vec3f(0.95, 0.27, 0.14));

/** The bin's outline from its middle up the outside, over the rim and down the inside. */
const OUTLINE = [
  [0, 0.05],
  [BIN.foot, 0.05],
  [BIN.foot + 0.18, 0.05],
  [BIN.foot + 0.18, 0.5],
  [BIN.foot, 0.54],
  [BIN.rim - 0.06, BIN.height - 0.75],
  [BIN.rim + 0.25, BIN.height - 0.7],
  [BIN.rim + 0.36, BIN.height - 0.35],
  [BIN.rim + 0.25, BIN.height],
  [BIN.rim - 0.2, BIN.height],
  [BIN.rim - 0.3, BIN.height - 0.5],
  [BIN.foot - 0.1, 0.9],
  [0, 0.9],
] as const;

const Steel = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  /** Round the bin in turns, and up it. */
  at: d.vec2f,
  inside: d.f32,
});

/** A ribbed steel bin, large enough to land in. */
export function createBin(root: TgpuRoot) {
  const corners: { at: d.v3f; normal: d.v3f }[] = [];
  const spun = (k: number, turn: number) => {
    const [radius, y] = OUTLINE[k]!;
    const angle = (turn / TURNS) * Math.PI * 2;
    return d.vec3f(BIN.x + Math.cos(angle) * radius, y, BIN.z + Math.sin(angle) * radius);
  };
  for (let k = 0; k + 1 < OUTLINE.length; k++) {
    const [r0, y0] = OUTLINE[k]!;
    const [r1, y1] = OUTLINE[k + 1]!;
    const length = Math.hypot(r1 - r0, y1 - y0);
    for (let turn = 0; turn < TURNS; turn++) {
      for (const [dk, dt] of [
        [0, 0],
        [1, 0],
        [0, 1],
        [0, 1],
        [1, 0],
        [1, 1],
      ] as const) {
        const angle = ((turn + dt) / TURNS) * Math.PI * 2;
        const out = (y1 - y0) / length;
        corners.push({
          at: spun(k + dk, turn + dt),
          normal: d.vec3f(Math.cos(angle) * out, -(r1 - r0) / length, Math.sin(angle) * out),
        });
      }
    }
  }
  const Vertex = d.struct({ at: d.vec3f, normal: d.vec3f });
  const mesh = root.createReadonly(d.arrayOf(Vertex, corners.length), corners);
  const inner = TURNS * 6 * 9;

  const parts = {
    Vertex: Steel,
    draw: (pass: { draw(vertices: number): void }) => pass.draw(corners.length),
    at: (vertexIndex: number) => {
      'use gpu';
      const corner = Vertex(mesh.$[vertexIndex]);
      const off = corner.at.xz - d.vec2f(BIN.x, BIN.z);
      return Steel({
        position: cameras.toClip(corner.at),
        world: corner.at,
        normal: corner.normal,
        at: d.vec2f(std.atan2(off.y, off.x), corner.at.y),
        inside: std.select(d.f32(0), 1, vertexIndex >= inner),
      });
    },
  };
  const shadow = passes.drawing({
    ...parts,
    label: 'shadow of the bin',
    blend: FILTER,
    pixelOf: () => {
      'use gpu';
      return d.vec4f(0.4, 0.4, 0.42, 1);
    },
  });
  const drawing = passes.drawing({
    ...parts,
    label: 'bin',
    pixelOf: ({ world, normal, at, inside }) => {
      'use gpu';
      const eye = cameras.current.$.position;
      const view = std.normalize(eye - world);
      const angle = std.atan2(world.z - BIN.z, world.x - BIN.x);
      const wall =
        std.smoothstep(0.55, 0.9, at.y) *
        (1 - std.smoothstep(BIN.height - 1.1, BIN.height - 0.8, at.y));
      // Ribs pressed into the wall
      const rib = std.cos(angle * 22);
      const around = d.vec3f(-std.sin(angle), 0, std.cos(angle));
      const n = std.normalize(std.normalize(normal) + around * (std.sin(angle * 22) * 0.55 * wall));
      const band =
        std.smoothstep(2.75, 2.8, at.y) * (1 - std.smoothstep(5.05, 5.1, at.y)) * (1 - inside);
      const albedo = std.mix(STEEL * (0.82 + 0.18 * rib * wall), PAINT, band);
      const lit = std.saturate(std.dot(n, SUN));
      const gleam = std.pow(std.saturate(std.dot(n, std.normalize(view + SUN))), 40) * 1.6;
      const depth = std.mix(1, 0.25 + 0.75 * std.smoothstep(0.9, BIN.height, at.y), inside);
      const sky = std.mix(BOUNCE, SKYLIGHT * 1.35, n.y * 0.5 + 0.5);
      const edge = std.pow(1 - std.saturate(std.dot(n, view)), 3);
      const color =
        albedo * (SUNLIGHT * lit * 0.9 + sky * 1.1) +
        SUNLIGHT * gleam * 0.5 +
        SKYLIGHT * edge * 0.6;
      return d.vec4f(hazed(color * depth, world, eye), 1);
    },
  });
  return { drawing, shadow };
}
