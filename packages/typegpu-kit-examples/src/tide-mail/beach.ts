// The beach's shape, the camera that looks down on it, and the grid laid over it, in metres:
// x runs along the shore, y up the beach from the sea, z up

import type { SizeSource } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';

/** Sand cells along each side of a water cell. */
export const FINER = 2;
/** Height gained per metre up the beach, and per metre under the sea. */
export const SLOPE = 0.046;
const SEA_SLOPE = 0.2;
/** Metres over which the beach steepens into the sea. */
const STEEPENS = 0.1;
/** Metres over which the ground that water levels count from bends at the shore. */
const BEND = 0.03;

/** Radians between straight down and where the camera looks, up the beach. */
const TILT = 0.47;
const SIN = Math.sin(TILT);
const COS = Math.cos(TILT);
/** Half the vertical field of view, as a tangent. */
const HALF = Math.tan(0.23);
/** Metres of beach the picture's middle shows from top to bottom, on a 16:10 picture. */
const TALL = 1.55;
const WIDE = 1.6;
/** How much of a narrower picture's lost width goes into height instead. */
const TALLER = 0.42;
/** Metres of sea below the picture, where waves are made, and of sand past its other edges. */
const OFFSHORE = 0.3;
const EDGE = 0.05;
/** Where the still sea ends, as a share of the way up the picture, and up one taller than wide. */
const SHORE = { wide: 0.13, tall: 0.17 };

export const Beach = d.struct({
  /** Water cells in use across and up. */
  cells: d.vec2u,
  /** The grid's lower left corner. */
  origin: d.vec2f,
  /** Metres across a water cell. */
  cell: d.f32,
  /** Water cells along each side of the textures. */
  size: d.f32,
  /** Where the still sea meets the sand. */
  shore: d.f32,
  /** The eye's y and z. */
  eye: d.vec2f,
  /** Half the picture at one metre from the eye. */
  half: d.vec2f,
  /** Metres one pixel covers at the picture's middle. */
  pixel: d.f32,
});

/** What a camera at `eye`, by y and z, with half its picture `half`, sees of the ground. */
const lens = (eye: readonly [number, number], half: readonly [number, number]) => {
  const depthAt = (y: number) => (y - eye[0]) * SIN + eye[1] * COS;
  return {
    eye,
    half,
    /** The ground under a point of the picture, from 0 to 1 with y down. */
    groundAt: (x: number, y: number) => {
      const across = (x * 2 - 1) * half[0];
      const up = (1 - y * 2) * half[1];
      const reach = eye[1] / (COS - SIN * up);
      return [across * reach, eye[0] + (SIN + COS * up) * reach] as const;
    },
    /** Half the width of ground the picture shows at `y`. */
    halfWidthAt: (y: number) => depthAt(y) * half[0],
    /** Where a point of the ground lies in the picture, from 0 to 1 with y down. */
    pictureAt: (x: number, y: number) => {
      const up = ((y - eye[0]) * COS - eye[1] * SIN) / depthAt(y);
      return [0.5 + x / depthAt(y) / half[0] / 2, 0.5 - up / half[1] / 2] as const;
    },
  };
};

/** Lays the beach out for a picture's size, on a grid of `size` cells along the longer side. */
export function layOut(picture: SizeSource, size: number) {
  const aspect = picture.width / picture.height;
  const tall = TALL * Math.max(1, WIDE / aspect) ** TALLER;
  const distance = tall / (2 * HALF);
  const view = lens([-distance * SIN, distance * COS], [HALF * aspect, HALF]);

  const [, bottom] = view.groundAt(0.5, 1);
  const [right, top] = view.groundAt(1, 0);
  const width = 2 * (right + EDGE);
  const height = top - bottom + OFFSHORE + EDGE;
  const cell = Math.max(width, height) / size;
  const shore = bottom + (top - bottom) * (aspect < 1 ? SHORE.tall : SHORE.wide);
  const cells = [Math.ceil(width / cell), Math.ceil(height / cell)] as const;

  return {
    ...view,
    aspect,
    cells,
    shore,
    uniform: {
      cells: d.vec2u(...cells),
      origin: d.vec2f((-cells[0] * cell) / 2, bottom - OFFSHORE),
      cell,
      size,
      shore,
      eye: d.vec2f(...view.eye),
      half: d.vec2f(...view.half),
      pixel: tall / picture.height,
    },
  };
}

/** The same beach in a picture of another shape, cropped so that it shows nothing past the grid. */
export function reframe(plan: Plan, picture: SizeSource): Plan {
  const aspect = picture.width / picture.height;
  const across = Math.min(HALF * plan.aspect, HALF * aspect);
  const view = lens(plan.eye, [across, across / aspect]);
  const pixel = (2 * view.half[1] * Math.hypot(...plan.eye)) / picture.height;
  return { ...plan, ...view, uniform: { ...plan.uniform, half: d.vec2f(...view.half), pixel } };
}

export type Plan = ReturnType<typeof layOut>;

/** The beach's uniform and the functions of position that every shader shares. */
export function createBeach(root: TgpuRoot) {
  const beach = root.createUniform(Beach);

  /** Height of the untouched beach above the still sea. */
  const bed = (p: d.v2f) => {
    'use gpu';
    const up = p.y - beach.$.shore;
    // It steepens gently past the shore
    const under = 0.5 * (std.sqrt(up * up + STEEPENS * STEEPENS) - up - STEEPENS);
    const cusps =
      0.0036 * std.sin(p.x * 2.6 + 0.9 + p.y * 0.8) +
      0.002 * std.sin(p.x * 6.1 - p.y * 2.1 + 2.2) +
      0.001 * std.sin(p.x * 3.7 + p.y * 8.3);
    return up * SLOPE - under * (SEA_SLOPE - SLOPE) + cusps;
  };

  /** How far the ground that `sunk` counts from has turned from the sea's level into the beach's. */
  const landed = (p: d.v2f) => {
    'use gpu';
    const up = p.y - beach.$.shore;
    return 0.5 + (0.5 * up) / std.sqrt(up * up + BEND * BEND);
  };

  /**
   * How far a point of the bed lies under the smooth ground that the water's level counts from:
   * the still sea, bending into the even beach. Its slope is `SLOPE * landed(p)`.
   */
  const sunk = (p: d.v2f) => {
    'use gpu';
    const up = p.y - beach.$.shore;
    return SLOPE * 0.5 * (up + std.sqrt(up * up + BEND * BEND)) - bed(p);
  };

  /** Texture coordinates of a point, for the water's textures and the sand's alike. */
  const uvAt = (p: d.v2f) => {
    'use gpu';
    return (p - beach.$.origin) / (beach.$.cell * beach.$.size);
  };

  /** The direction from the eye through a point of the picture, from 0 to 1 with y down. */
  const rayAt = (uv: d.v2f) => {
    'use gpu';
    const across = (uv.x * 2 - 1) * beach.$.half.x;
    const up = (1 - uv.y * 2) * beach.$.half.y;
    return d.vec3f(across, SIN + COS * up, SIN * up - COS);
  };

  /** Where a ray from the eye meets the level ground. */
  const hit = (ray: d.v3f) => {
    'use gpu';
    return d.vec2f(0, beach.$.eye.x) + (ray.xy * beach.$.eye.y) / -ray.z;
  };

  /** Clip position of a point `p` at height `z`. */
  const project = (p: d.v3f) => {
    'use gpu';
    const from = p - d.vec3f(0, beach.$.eye);
    const depth = from.y * SIN - from.z * COS;
    const up = from.y * COS + from.z * SIN;
    return d.vec4f(from.x / beach.$.half.x, up / beach.$.half.y, depth * 0.5, depth);
  };

  return { uniform: beach, bed, sunk, landed, uvAt, rayAt, hit, project };
}

export type BeachParts = ReturnType<typeof createBeach>;
