// What stands on the land: a house by the road for each beat of the drums, which hops as the
// needle passes it, and trees on the slopes

import { cameras, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { mulberry32 } from 'math/random';
import type { createLand } from './land.ts';
import { COUNT, EIGHTHS, hits } from './score.ts';
import { createSolids, faceOf, INKS, SolidVertex } from './solids.ts';
import { INK, LIGHT, OUTER, PAPER, PITCH, RED, type Stage } from './stage.ts';

const TREES = 2600;
/** How high a house hops, in its own heights. */
const HOP = 0.75;

const Thing = d.struct({
  /** Turns into the side, and how far across the groove from the road. */
  turns: d.f32,
  across: d.f32,
  size: d.f32,
  heading: d.f32,
  /** Its eighth of the tune, or -1 for what stays put. */
  eighth: d.f32,
});

export function createTown(root: TgpuRoot, stage: Stage, land: ReturnType<typeof createLand>) {
  const { now } = stage;
  const seed = mulberry32.create(7);
  const random = (low: number, high: number) => low + mulberry32.sample(seed) * (high - low);

  const Vertex = d.struct({
    position: d.vec4f,
    own: d.vec3f,
    side: d.vec3f,
    normal: d.vec3f,
    ink: d.f32,
    glow: d.f32,
    distance: d.f32,
  });

  /** Draws `solids` at each of `things`. */
  const crowd = (
    label: string,
    solids: ReturnType<typeof createSolids>,
    things: readonly d.Infer<typeof Thing>[],
  ) => {
    const vertices = solids.upload(root);
    const rows = root.createReadonly(d.arrayOf(Thing, things.length), [...things]);
    /** A vertex of a thing, moved out of its solid by `outline`, in world units. */
    const placed = (vertexIndex: number, instanceIndex: number, outline: number) => {
      'use gpu';
      const vertex = SolidVertex(vertices.$[vertexIndex]!);
      const thing = Thing(rows.$[instanceIndex]!);
      const turn = std.fract(thing.turns);
      const r = OUTER - PITCH * (thing.turns + 0.5 + thing.across);
      const angle = stage.angleOf(turn);

      // Eighths since the needle passed. It runs backwards as the record does
      const since = now.$.played * EIGHTHS - thing.eighth;
      const struck = std.select(
        d.f32(0),
        d.f32(1),
        thing.eighth >= 0 && std.abs(since - 0.2) < 0.45,
      );
      const swing = std.saturate((since + 0.25) / 0.9);
      const hop = struck * 4 * swing * (1 - swing);
      const squash = d.vec3f(1 - hop * 0.18, 1 + hop * 0.35, 1 - hop * 0.18);

      const heading = angle + thing.heading;
      const c = std.cos(heading);
      const s = std.sin(heading);
      const own = vertex.position * thing.size;
      const flat = d.vec2f(std.cos(angle), std.sin(angle)) * r;
      const solid = own + vertex.out * outline * now.$.country;
      // It pops up as the land does
      // A tree waits for the camera, as from high above it is but a speck
      const seen = std.select(std.smoothstep(0.55, 0.95, now.$.country), 1, thing.eighth >= 0);
      const grown = solid * squash * stage.risen(flat) * seen;
      const ground = stage.raised(land.read(turn, r).x, flat) - thing.size * 0.12;
      const world = d.vec3f(
        flat.x + grown.x * c - grown.z * s,
        ground + grown.y + hop * HOP * thing.size,
        flat.y + grown.x * s + grown.z * c,
      );
      const n = vertex.normal;
      return Vertex({
        position: cameras.toClip(world),
        own,
        side: n,
        normal: d.vec3f(n.x * c - n.z * s, n.y, n.x * s + n.z * c),
        ink: vertex.ink,
        glow: hop,
        distance: std.distance(world, cameras.current.$.position),
      });
    };
    const body = passes.drawing({
      label,
      Vertex,
      interpolate: { side: 'flat', normal: 'flat', ink: 'flat', glow: 'flat' },
      at: (vertexIndex, instanceIndex) => {
        'use gpu';
        return placed(vertexIndex, instanceIndex, d.f32(0));
      },
      pixelOf: ({ own, side, normal, ink, glow, distance }) => {
        'use gpu';
        const sun = std.saturate(std.dot(normal, LIGHT));
        const haze = std.smoothstep(0.7, 2.2, distance) * now.$.country;
        // Roofs are red, and all of a house while it hops
        const red = std.max(std.step(1.5, ink), std.step(0.5, ink) * std.step(0.04, glow));
        const light = std.mix(std.select(sun * 0.55, 0.72 + sun, ink > 0.5), 0.8 + sun, red);
        const covered = stage.dots(
          faceOf(own, side),
          faceOf(std.dpdx(own), side),
          faceOf(std.dpdy(own), side),
          std.mix(light, 0.95, haze * (1 - red)),
          0.6,
        );
        return d.vec4f(std.mix(INK, std.mix(PAPER, RED, red), covered), 1);
      },
      draw: (pass) => pass.draw(solids.vertices.length, things.length),
    });
    const Outline = d.struct({ position: d.vec4f });
    const outline = passes.drawing({
      label: `${label} outline`,
      Vertex: Outline,
      primitive: { cullMode: 'front' },
      at: (vertexIndex, instanceIndex) => {
        'use gpu';
        return Outline({ position: placed(vertexIndex, instanceIndex, 0.0011).position });
      },
      pixelOf: () => {
        'use gpu';
        return d.vec4f(INK, 1);
      },
      draw: (pass) => pass.draw(solids.vertices.length, things.length),
    });
    return [outline, body];
  };

  const beside = (at: number, across: number, size: number) =>
    Thing({
      turns: (at + 0.5) / EIGHTHS,
      across,
      size,
      heading: random(-0.12, 0.12),
      eighth: at + 0.5,
    });
  const kicks = hits.filter(({ drum }) => drum === 'kick');
  const snares = hits.filter(({ drum }) => drum === 'snare');

  // Heights of 1, scaled by a house's size. A roof is a prism: a box whose top has no width
  const church = createSolids();
  church.box([0, 0.3, 0.25], [0.5, 0.6, 0.9], INKS.paper);
  church.box([0, 0.75, 0.25], [0.6, 0.3, 1], INKS.red, 0, [0.02, 1]);
  church.box([0, 0.55, -0.4], [0.38, 1.1, 0.38], INKS.paper);
  church.box([0, 1.4, -0.4], [0.46, 0.6, 0.46], INKS.red, 0, [0.02, 0.02]);
  const hut = createSolids();
  hut.box([0, 0.3, 0], [0.7, 0.6, 1], INKS.paper);
  hut.box([0, 0.8, 0], [0.86, 0.45, 1.14], INKS.red, 0, [0.02, 1]);
  hut.box([0.18, 0.95, 0.2], [0.14, 0.5, 0.14], INKS.paper);
  const tree = createSolids();
  tree.lathe([0, 0, 0], [0, 0.3, 0], [0.07, 0.07], INKS.ink, 0, 4);
  tree.lathe([0, 0.2, 0], [0, 1.25, 0], [0.34, 0.001], INKS.ink, 0, 7);

  const trees = Array.from({ length: TREES }, () =>
    Thing({
      turns: random(0, COUNT) / EIGHTHS,
      across: random(0.2, 0.46) * (random(0, 1) < 0.5 ? -1 : 1),
      size: random(0.005, 0.0105),
      heading: random(0, 6),
      eighth: -1,
    }),
  );

  return [
    ...crowd(
      'churches',
      church,
      kicks.map(({ at }) => beside(at, 0.25, 0.017)),
    ),
    ...crowd(
      'huts',
      hut,
      snares.flatMap(({ at }) => [beside(at, -0.18, 0.0145), beside(at, -0.33, 0.0115)]),
    ),
    ...crowd('trees', tree, trees),
  ];
}
