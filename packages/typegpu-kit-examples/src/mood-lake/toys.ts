import { cameras, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { painted } from './light.ts';
import { Paint, type Corners } from './shapes.ts';

/** Where a toy stands, how large it is, and which way it faces and leans. */
export const Stand = d.struct({
  position: d.vec3f,
  size: d.vec3f,
  forward: d.vec3f,
  up: d.vec3f,
  /** Multiplies its paint. */
  tint: d.vec3f,
});

const Corner = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  color: d.vec3f,
  local: d.vec3f,
});

interface ToyOptions {
  readonly label: string;
  readonly shape: Corners;
  /** How many to draw, or a function that says so each frame. */
  readonly count: number | (() => number);
  /** 'use gpu'. Places copy `i`. A size of 0 hides it. */
  readonly stand: (i: number) => d.Infer<typeof Stand>;
  /** Default 0.8. */
  readonly gloss?: number;
}

/** Draws `count` copies of a painted shape, each where a shader function stands it. */
export function createToy(root: TgpuRoot, options: ToyOptions) {
  const { label, shape, count, stand, gloss = 0.8 } = options;
  const corners = root.createReadonly(d.arrayOf(Paint, shape.length), shape);
  return passes.drawing({
    label,
    Vertex: Corner,
    at: (vertexIndex: number, instanceIndex: number) => {
      'use gpu';
      const corner = corners.$[vertexIndex]!;
      const place = Stand(stand(instanceIndex));
      const up = std.normalize(place.up);
      const right = std.normalize(std.cross(up, place.forward));
      const ahead = std.cross(right, up);
      const local = corner.position * place.size;
      const world = place.position + right * local.x + up * local.y + ahead * local.z;
      const bent = corner.normal / std.max(place.size, d.vec3f(1e-5));
      const normal = std.normalize(right * bent.x + up * bent.y + ahead * bent.z);
      const hidden = place.size.y <= 0;
      return Corner({
        position: std.select(cameras.toClip(world), d.vec4f(0, 0, -1, 1), hidden),
        world,
        normal,
        color: corner.color * place.tint,
        local: corner.position,
      });
    },
    pixelOf: (corner) => {
      'use gpu';
      const view = std.normalize(cameras.current.$.position - corner.world);
      const normal = std.normalize(corner.normal);
      const open = 0.7 + 0.3 * std.saturate(corner.local.y * 2);
      return d.vec4f(painted(corner.color, corner.world, normal, view, open, gloss), 1);
    },
    draw(pass) {
      const copies = typeof count === 'number' ? count : count();
      if (copies > 0) pass.draw(shape.length, copies);
    },
  });
}
