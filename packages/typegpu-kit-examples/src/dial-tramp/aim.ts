// The dots a pulled ball would fly along, from the key it is held in to the key it is aimed at

import { cameras, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Point } from './flock.ts';
import { PAINT } from './palette.ts';

const DOTS = 10;
/** The dots' largest radius, and the share of the way between two that they fill. */
const RADIUS = 0.24;
const FILLS = 0.36;
/** Seconds of a flight that go by before the ball leaves the fabric. */
const THROW = 0.1;

const Arc = d.struct({
  start: d.vec3f,
  /** How high the flight rises over its ends. */
  rise: d.f32,
  end: d.vec3f,
  /** The dots' radius, 0 to hide them. */
  size: d.f32,
  /** How far the dots have crept along, in dots. */
  crept: d.f32,
});

const Vertex = d.struct({ position: d.vec4f, corner: d.vec2f });

export interface Flight {
  readonly from: Point;
  readonly to: Point;
  readonly seconds: number;
}

export function createAim(root: TgpuRoot) {
  const arc = root.createUniform(Arc);
  let size = 0;
  let last: Flight | undefined;

  const drawing = passes.drawing({
    label: 'aim',
    Vertex,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const corner = d.vec2f(
        std.select(-1, 1, vertexIndex === 1 || vertexIndex === 2 || vertexIndex === 4),
        std.select(-1, 1, vertexIndex === 2 || vertexIndex === 4 || vertexIndex === 5),
      );
      const t = (d.f32(instanceIndex) + std.fract(arc.$.crept)) / DOTS;
      const spot =
        std.mix(arc.$.start, arc.$.end, t) + d.vec3f(0, arc.$.rise * 4 * t * (1 - t) + 0.12, 0);
      const ahead = std.normalize(cameras.current.$.position - spot);
      const right = std.normalize(std.cross(d.vec3f(0, 1, 0), ahead));
      const up = std.cross(ahead, right);
      // The dots shrink into the key they reach, and go before they are specks
      const small = std.smoothstep(1, 0.86, t);
      const shown = arc.$.size * std.step(0.09, t) * small * std.step(0.35, small);
      const world = spot + (right * corner.x + up * corner.y) * shown;
      return Vertex({ position: cameras.toClip(world), corner });
    },
    pixelOf: ({ corner }) => {
      'use gpu';
      const far = std.length(corner);
      if (far > 1) std.discard();
      return d.vec4f(std.mix(PAINT.ink, PAINT.deck * 0.5, std.smoothstep(0.66, 0.74, far)), 1);
    },
    draw(pass) {
      if (size > 0.25) pass.draw(6, DOTS);
    },
  });

  return {
    drawing,
    /** Shows the way of `flight`, or fades the last one out. */
    show(flight: Flight | undefined, dt: number, time: number, gravity: number) {
      last = flight ?? last;
      size += ((flight ? 1 : 0) - size) * (1 - Math.exp(-dt * 18));
      if (!last || size < 0.01) return;
      const { from, to } = last;
      const rise = (gravity * (last.seconds - THROW) ** 2) / 8;
      const length = Math.hypot(to[0] - from[0], to[2] - from[2], rise * 2);
      arc.write({
        start: d.vec3f(...from),
        rise,
        end: d.vec3f(...to),
        size: size * Math.min(RADIUS, (length / DOTS) * FILLS),
        crept: time * 5,
      });
    },
  };
}
