// The page the tiles lie on, which leans back in perspective, and points on it on the screen

import { d, std, type TgpuUniform } from 'typegpu';

export const Page = d.struct({
  /** The page's axes in the world, with x right, y down and z toward the viewer. */
  right: d.vec4f,
  down: d.vec4f,
  out: d.vec4f,
  /** The point it turns about on the page, and where that lands on the screen, in pixels. */
  pivot: d.vec2f,
  shift: d.vec2f,
  size: d.vec2f,
  /** From the eye to the screen in pixels, and pixels per point. */
  eye: d.f32,
  scale: d.f32,
  time: d.f32,
  /** How far letters stand out of their tiles, against the figures' own depth. */
  relief: d.f32,
});

/** Clip space for a point of the page: pixels from its top left, and pixels out of it. */
export const onPage = (page: TgpuUniform<typeof Page>) => (at: d.v3f) => {
  'use gpu';
  const flat = at.xy - page.$.pivot;
  const p = page.$.right.xyz * flat.x + page.$.down.xyz * flat.y + page.$.out.xyz * at.z;
  const w = std.max(1 - p.z / page.$.eye, 0.05);
  const middle = (page.$.shift / page.$.size) * 2 - 1;
  const clip = (p.xy / page.$.size) * 2 + middle * w;
  return d.vec4f(clip.x, -clip.y, 0, w);
};

/** The point of the page that a point `at` above it hides, where the page is `height` out. */
export const onTile = (page: TgpuUniform<typeof Page>) => (at: d.v3f, height: number) => {
  'use gpu';
  const zoom = std.dot(page.$.right.xyz, page.$.right.xyz);
  const eye = (d.vec3f(page.$.right.z, page.$.down.z, page.$.out.z) * page.$.eye) / zoom;
  const from = at.xy - page.$.pivot - eye.xy;
  return at.xy + from * ((at.z - height) / std.max(eye.z - at.z, 1));
};

/** The page as the CPU places it. */
export interface Placing {
  readonly yaw: number;
  readonly pitch: number;
  /** Pixels per pixel of the page. */
  readonly zoom: number;
  readonly pivot: readonly [number, number];
  readonly shift: readonly [number, number];
  readonly eye: number;
}

const axes = ({ yaw, pitch, zoom }: Placing) => {
  const [cy, sy, cp, sp] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)];
  return {
    right: [cy * zoom, sp * sy * zoom, -cp * sy * zoom],
    down: [0, cp * zoom, sp * zoom],
    out: [sy * zoom, -sp * cy * zoom, cp * cy * zoom],
  } as const;
};

/** The page's axes and place as its uniform takes them. */
export const placed = (placing: Placing) => {
  const { right, down, out } = axes(placing);
  return {
    right: d.vec4f(...right, 0),
    down: d.vec4f(...down, 0),
    out: d.vec4f(...out, 0),
    pivot: d.vec2f(...placing.pivot),
    shift: d.vec2f(...placing.shift),
    eye: placing.eye,
  };
};

/** The point of the page under pixel `x`, `y` of the screen. */
export function underPointer(placing: Placing, x: number, y: number): [number, number] {
  const { right, down } = axes(placing);
  const { eye, pivot, shift } = placing;
  const [u, v] = [(x - shift[0]) / eye, (y - shift[1]) / eye];
  // p.x = u * (eye - p.z) and p.y = v * (eye - p.z), for p on the page's plane
  const a = right[0] + u * right[2];
  const b = down[0] + u * down[2];
  const c = right[1] + v * right[2];
  const e = down[1] + v * down[2];
  const det = a * e - b * c || 1;
  const [m, n] = [u * eye, v * eye];
  return [pivot[0] + (m * e - b * n) / det, pivot[1] + (a * n - m * c) / det];
}
