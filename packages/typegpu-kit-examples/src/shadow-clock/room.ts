// The plaster wall and the floor the shadows fall on

import { cameras, passes } from '@typegpu/kit';
import { d, std } from 'typegpu';

/** Half the room's width, its height and its depth from the wall, in world units. */
const ROOM = { half: 60, high: 60, deep: 40 };
/** Angle the dots' rows lean on the wall, so they never line up with the digits' edges. */
const LEAN = d.vec2f(Math.cos(0.42), Math.sin(0.42));
/** How far from the corner the wall and floor darken each other, in world units. */
const CREASE = 1.1;

type Print = (world: d.v3f, normal: d.v3f, uv: d.v2f, tone: number, inHand: number) => d.v4f;

const Vertex = d.struct({ position: d.vec4f, world: d.vec3f, floor: d.f32 });

/** A drawing of the wall z = 0 and the floor y = 0. */
export const createRoom = (print: Print) =>
  passes.drawing({
    label: 'room',
    Vertex,
    at: (vertexIndex) => {
      'use gpu';
      const corner = vertexIndex % 6;
      const x = std.select(-ROOM.half, ROOM.half, corner === 1 || corner === 2 || corner === 4);
      const far = std.select(d.f32(0), 1, corner === 2 || corner === 4 || corner === 5);
      const onFloor = vertexIndex >= 6;
      const world = std.select(
        d.vec3f(x, far * ROOM.high, 0),
        d.vec3f(x, 0, (1 - far) * ROOM.deep),
        onFloor,
      );
      return Vertex({
        position: cameras.toClip(world),
        world,
        floor: std.select(d.f32(0), 1, onFloor),
      });
    },
    pixelOf: ({ world, floor }) => {
      'use gpu';
      const normal = std.select(d.vec3f(0, 0, 1), d.vec3f(0, 1, 0), floor > 0.5);
      const flat = std.select(world.xy, world.xz, floor > 0.5);
      const uv = d.vec2f(flat.x * LEAN.x - flat.y * LEAN.y, flat.x * LEAN.y + flat.y * LEAN.x);
      const near = std.select(world.y, world.z, floor > 0.5);
      const crease = 1 - 0.35 * std.exp(-near / CREASE);
      return print(world, normal, uv, crease * std.select(d.f32(1), 0.9, floor > 0.5), 0);
    },
    draw: (pass) => pass.draw(12),
  });
