// The world's drawings: corners from the builders and the land's grid, inked by the painter

import { cameras, passes, type Scope } from '@typegpu/kit';
import { d, std } from 'typegpu';
import { Corner, KIND, LEVEL, type Builder } from './builder.ts';
import type { Dither } from './dither.ts';
import { gridAt, heightAt, LAND_CORNERS, normalAt } from './land.ts';
import { WAVE_SPEED } from './mechanism.ts';
import { SKY_LAG, type Motion } from './motion.ts';
import { Spot, type Paint } from './paint.ts';

const Vertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  local: d.vec3f,
  face: d.vec4f,
  uv: d.vec2f,
  pivot: d.vec2f,
  tone: d.f32,
  seed: d.f32,
  kind: d.u32,
});

/** Half the width of the wave's drawn front in world units. */
const FRONT = 1.05;

interface Parts {
  /** What stands still enough to cast shadows, and what doesn't: the ball and the sky. */
  readonly solids: Builder;
  readonly others: Builder;
  readonly motion: Motion;
  readonly paint: Paint;
  readonly dither: Dither;
}

export function createDrawings(root: Scope, { solids, others, motion, paint, dither }: Parts) {
  const { passed, beyond, place, swell } = motion;
  /** Width of outlines in pixels, half of it on each face. */
  const line = root.createUniform(d.f32, 1.1);

  /** Returns 1 where an outline runs: along the edges of flat faces, and round ones' silhouettes. */
  const outlined = (vertex: d.Infer<typeof Vertex>, slope: d.v2f) => {
    'use gpu';
    const face = vertex.face;
    if (face.w > 0) {
      const inside = std.min(face.xy, face.zw - face.xy) / std.max(slope, d.vec2f(1e-5));
      // Faces a few pixels across would be nothing but outline
      const small = std.min(face.z / std.max(slope.x, 1e-5), face.w / std.max(slope.y, 1e-5));
      return (
        std.saturate(line.$ - std.min(inside.x, inside.y) + 0.5) * std.saturate(small / 5 - 0.6)
      );
    }
    return d.f32(0);
  };

  const pixelOf = (vertex: d.Infer<typeof Vertex>) => {
    'use gpu';
    const across = std.dpdx(vertex.uv);
    const down = std.dpdy(vertex.uv);
    const slope = std.fwidth(vertex.face.xy);
    const normal = std.normalize(vertex.normal);
    const towards = std.normalize(cameras.current.$.position - vertex.world);
    const facing = std.abs(std.dot(normal, towards));
    const turning = std.fwidth(facing);

    let spot = d.vec3f(vertex.world);
    let later = d.f32(0);
    if (vertex.kind === KIND.sky || vertex.kind === KIND.star || vertex.kind === KIND.cloud) {
      spot = beyond(vertex.world);
      later = SKY_LAG;
    }
    const wave = passed(spot, later);
    const tone = paint.tone(
      Spot({
        world: vertex.world,
        normal,
        local: vertex.local,
        uv: vertex.uv,
        pivot: vertex.pivot,
        tone: vertex.tone,
        seed: vertex.seed,
        kind: vertex.kind,
        night: wave.night,
        since: wave.since,
      }),
    );

    // By day dots are ink on paper, by night paper on ink
    // The ball keeps its ink dots, which draw craters better
    const night = wave.night > 0.5 && vertex.kind !== KIND.knob;
    const coverage = std.select(1 - tone, tone, night);
    const dotted = dither.dots(coverage, vertex.uv, across, down, vertex.position.xy);
    let paper = std.select(1 - dotted, dotted, night);

    // Outlines are ink by day and paper by night
    let edge = outlined(vertex, slope);
    if (
      vertex.kind === KIND.leaf ||
      vertex.kind === KIND.cloud ||
      vertex.kind === KIND.knob ||
      vertex.kind === KIND.figure ||
      vertex.kind === KIND.solid ||
      vertex.kind === KIND.body
    ) {
      edge = std.max(edge, std.saturate(line.$ * 1.6 - facing / std.max(turning, 1e-4) + 0.5));
    }
    paper = std.mix(paper, std.select(d.f32(0), d.f32(1), night), edge);

    // The front itself: a band of what comes, then one of what was, so its edge shows both ways
    const run = wave.near * WAVE_SPEED;
    if (vertex.kind !== KIND.knob && std.abs(run) < FRONT) {
      paper = std.select(wave.brings, 1 - wave.brings, run < 0);
      if (vertex.kind === KIND.letter) {
        paper = 1 - paper;
      }
    }
    return d.vec4f(paper, 0, 0, 1);
  };

  const drawingOf = (builder: Builder) => {
    // Kept apart, so the builder's arrays go once they are uploaded
    const { count } = builder;
    const corners = root.createReadonly(d.arrayOf(Corner, count));
    corners.buffer.write(builder.data());
    return passes.drawing({
      Vertex,
      at: (vertexIndex) => {
        'use gpu';
        const corner = corners.$[vertexIndex];
        const placed = place(corner);
        return Vertex({
          position: cameras.toClip(placed.position),
          world: placed.position,
          normal: placed.normal,
          local: corner.position,
          face: corner.face,
          uv: corner.uv,
          pivot: corner.pivot,
          tone: corner.tone,
          seed: corner.seed,
          kind: corner.kind,
        });
      },
      pixelOf,
      interpolate: { tone: 'flat', seed: 'flat', pivot: 'flat' },
      draw: (pass) => pass.draw(count),
    });
  };

  const land = passes.drawing({
    Vertex,
    at: (vertexIndex) => {
      'use gpu';
      const at = gridAt(vertexIndex);
      const raised = heightAt(at.x, at.y) + swell(at.x, at.y);
      const world = d.vec3f(at.x, raised, at.y);
      const h = 0.35;
      const lean = d.vec3f(
        swell(at.x - h, at.y) - swell(at.x + h, at.y),
        0,
        swell(at.x, at.y - h) - swell(at.x, at.y + h),
      );
      return Vertex({
        position: cameras.toClip(world),
        world,
        normal: normalAt(at.x, at.y) + lean * (0.5 / h),
        local: d.vec3f(),
        face: d.vec4f(0, 0, -1, -1),
        uv: d.vec2f(at.x, at.y * LEVEL),
        pivot: at,
        tone: 0.9,
        seed: 0,
        kind: d.u32(KIND.land),
      });
    },
    pixelOf,
    draw: (pass) => pass.draw(LAND_CORNERS),
  });

  return { solids: drawingOf(solids), others: drawingOf(others), land, line };
}
