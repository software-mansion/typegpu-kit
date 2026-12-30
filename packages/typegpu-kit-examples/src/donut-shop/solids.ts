// Everything on the counter that is not donut: boxes and balls, placed on the CPU each frame and
// drawn into the same samples the characters are fitted to

import { cameras, passes } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, type TgpuRoot } from 'typegpu';
import { vec3n } from 'wgpu-matrix';
import { painted } from './stage.ts';
import type { Turn } from './torus.ts';

type Triple = readonly [number, number, number];

/** A box's or ball's middle, its half extents along its own axes, colour and pattern. */
const Solid = d.struct({
  middle: d.vec4f,
  x: d.vec4f,
  y: d.vec4f,
  z: d.vec4f,
  /** Colour, and how much it shines. */
  color: d.vec4f,
});
const FLOATS = d.sizeOf(Solid) / 4;

const Vertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  color: d.vec4f,
});

export function createSolids(root: TgpuRoot, options: { boxes: number; balls: number }) {
  /** One shape's instances. */
  const kind = (label: string, capacity: number, shape: ReturnType<typeof meshes.box>) => {
    const geometry = meshes.unindexed(shape);
    const solids = root.createReadonly(d.arrayOf(Solid, capacity));
    const data = new Float32Array(capacity * FLOATS);
    let count = 0;

    const drawing = passes.drawing({
      label,
      Vertex,
      at: (vertexIndex, instanceIndex) => {
        'use gpu';
        const solid = solids.$[instanceIndex];
        const vertex = geometry.vertexAt(vertexIndex);
        const p = vertex.position * 2;
        const n = vertex.normal;
        const world = solid.middle.xyz + solid.x.xyz * p.x + solid.y.xyz * p.y + solid.z.xyz * p.z;
        const normal =
          (solid.x.xyz * n.x) / std.dot(solid.x.xyz, solid.x.xyz) +
          (solid.y.xyz * n.y) / std.dot(solid.y.xyz, solid.y.xyz) +
          (solid.z.xyz * n.z) / std.dot(solid.z.xyz, solid.z.xyz);
        return Vertex({
          position: cameras.toClip(world),
          world,
          normal: std.normalize(normal),
          color: solid.color,
        });
      },
      pixelOf: ({ world, normal, color }) => {
        'use gpu';
        const eye = cameras.towards(cameras.current.$, world);
        return painted(color.xyz, std.normalize(normal), eye, color.w, d.f32(1));
      },
      draw(pass) {
        if (count > 0) pass.draw(geometry.vertexCount, count);
      },
    });

    const axis = vec3n.create();
    return {
      drawing,
      clear() {
        count = 0;
      },
      /** Adds one for this frame; anything past the capacity is left out. */
      put(middle: ArrayLike<number>, turn: Turn, half: Triple, color: Triple, gloss = 0) {
        if (count === capacity) return;
        const at = count++ * FLOATS;
        for (let k = 0; k < 3; k++) {
          data[at + k] = middle[k]!;
          data[at + 16 + k] = color[k]!;
          vec3n.set(k === 0 ? half[0] : 0, k === 1 ? half[1] : 0, k === 2 ? half[2] : 0, axis);
          vec3n.transformQuat(axis, turn, axis);
          data.set(axis, at + 4 + k * 4);
        }
        data[at + 19] = gloss;
      },
      flush() {
        if (count > 0) solids.buffer.write(data.buffer, { endOffset: count * FLOATS * 4 });
      },
    };
  };

  const boxes = kind('boxes', options.boxes, meshes.box());
  const balls = kind(
    'balls',
    options.balls,
    meshes.sphere({ radius: 0.5, segments: 12, rings: 8 }),
  );
  return {
    boxes,
    balls,
    drawings: [boxes.drawing, balls.drawing],
    clear() {
      boxes.clear();
      balls.clear();
    },
    flush() {
      boxes.flush();
      balls.flush();
    },
  };
}

export type Solids = ReturnType<typeof createSolids>;
