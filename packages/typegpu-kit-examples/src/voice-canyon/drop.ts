// The reply: one drop, which is the bubble of the shortest answer there is

import { cameras, passes } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import { ANSWER, riverAt } from './layout.ts';
import { MINE } from './thread.ts';

const HALF = d.vec2f(0.36, 0.29);
/** Where it lets go, and how far under the water it goes. */
const HIGH = 4.6;

export function createDrop(root: TgpuRoot) {
  const at = root.createUniform(d.vec4f);
  const Vertex = d.struct({ position: d.vec4f, local: d.vec2f });
  const body = passes.drawing({
    label: 'reply',
    draw: (pass) => pass.draw(6),
    Vertex,
    at: (index) => {
      'use gpu';
      const corner = d.vec2f(d.f32(index % 2), d.f32(std.intdiv(index + 1, 3) % 2)) * 2 - 1;
      const local = corner * d.vec2f(0.5, 0.62);
      const eye = cameras.current.$;
      const world = at.$.xyz + (eye.right * local.x + eye.up * local.y) * at.$.w;
      return Vertex({ position: cameras.toClip(world), local });
    },
    pixelOf: ({ local }) => {
      'use gpu';
      const bubble = distance(local);
      const pixel = std.fwidth(bubble);
      // A glossy bead: bright where it turns to the sun, light through its foot
      const round = std.saturate(-bubble / 0.12);
      const lamp = std.smoothstep(
        0.1,
        0.02,
        std.length((local - d.vec2f(0.17, 0.16)) * d.vec2f(0.7, 1.4)),
      );
      const rim = (1 - round) * std.smoothstep(0.1, -0.35, local.y);
      const color = MINE * (1.15 + rim * 2.2) + d.vec3f(1, 0.93, 0.8) * lamp * 0.75;
      return d.vec4f(color, std.saturate(0.5 - bubble / pixel));
    },
    cutout: ({ local }) => {
      'use gpu';
      return distance(local) > 0.01;
    },
    alphaToCoverage: true,
  });

  return {
    body,
    /** Lets it fall: `t` from 0 to 1, or less than 0 for no drop. Returns where it is. */
    fall(t: number): readonly [number, number, number] | undefined {
      const seen = t >= 0 && t < 1;
      const low = riverAt(ANSWER.x).bed;
      const y = HIGH + (low - HIGH) * t * t;
      at.write(d.vec4f(ANSWER.x, y, ANSWER.z, seen ? 1 : 0));
      return seen ? [ANSWER.x, y, ANSWER.z + 0.05] : undefined;
    },
  };
}

/** A round bubble drawn out to a point above, as a drop leaves its cloud. */
const distance = (p: d.v2f) => {
  'use gpu';
  const box = sdRoundedBox2d(p, HALF, 0.27);
  const up = std.saturate((p.y - 0.1) / 0.5);
  const point = std.abs(p.x) - 0.2 * (1 - up) * (1 - up);
  const tip = std.max(point, std.max(0.1 - p.y, p.y - 0.56));
  return std.min(box, tip);
};
