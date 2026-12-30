import { cameras, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Beads } from './beads.ts';
import { turned, type Look } from './dots.ts';

const BeadVertex = d.struct({
  position: d.vec4f,
  /** From the bead's middle, 1 at its rim. */
  at: d.vec2f,
  round: d.f32,
  /** Pixels across the bead's radius. */
  pixels: d.f32,
});

const Skin = d.struct({ position: d.vec4f });

export interface Options {
  readonly beads: Pick<Beads, 'shown' | 'bead' | 'normalOf'>;
  readonly look: { readonly $: Look };
  readonly colours: { readonly $: { readonly ink: d.v3f; readonly paper: d.v3f } };
  readonly triangles: Float32Array;
}

/** The dots and beads, and the form as blank paper: every mark on it is a dot. */
export function createDrawing(root: TgpuRoot, { beads, look, colours, triangles }: Options) {
  const count = triangles.length / 3;
  const corners = root.createReadonly(d.arrayOf(d.vec4f, count));
  const padded = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) padded.set(triangles.subarray(i * 3, i * 3 + 3), i * 4);
  corners.write(padded);

  const paper = passes.drawing({
    ...passes.fullScreen,
    label: 'paper',
    pixelOf: () => {
      'use gpu';
      return d.vec4f(colours.$.paper, 1);
    },
    depthStencil: { depthCompare: 'always', depthWriteEnabled: false },
  });

  const form = passes.drawing({
    label: 'form',
    Vertex: Skin,
    at: (vertex) => {
      'use gpu';
      const world = turned(corners.$[vertex].xyz, look.$.turn);
      return Skin({ position: cameras.toClip(world) });
    },
    pixelOf: () => {
      'use gpu';
      return d.vec4f(colours.$.paper, 1);
    },
    draw: (pass) => pass.draw(count),
  });

  const ink = passes.drawing({
    label: 'ink',
    Vertex: BeadVertex,
    at: (vertex, instance) => {
      'use gpu';
      const i = beads.shown.slot(instance);
      const bead = beads.bead(i);
      const normal = beads.normalOf(i);
      const camera = cameras.current.$;
      const away = camera.position - bead.position;
      const far = std.length(away);
      const toEye = away / far;
      const corner = d.vec2f(d.f32(vertex & 1), d.f32(vertex >>> 1)) * 2 - 1;
      const pixels = bead.radius / (far * look.$.pixel);
      const local = corner * (1 + 1 / std.max(pixels, 0.5));
      // A printed dot lies on the surface, so it narrows as the surface turns away
      const lean = d.vec2f(std.dot(normal, camera.right), std.dot(normal, camera.up));
      const tilt = std.length(lean);
      const across = lean / std.max(tilt, 1e-4);
      const narrow = std.mix(std.clamp(std.dot(normal, toEye), 0.5, 1), 1, bead.round);
      const along = std.dot(local, across);
      const flat = local + across * (along * (narrow - 1));
      const world =
        bead.position +
        (camera.right * flat.x + camera.up * flat.y) * bead.radius +
        toEye * (0.022 * (1 - bead.round) + 0.004);
      return BeadVertex({
        position: cameras.toClip(world),
        at: local,
        round: bead.round,
        pixels,
      });
    },
    pixelOf: (vertex) => {
      'use gpu';
      const far = std.length(vertex.at);
      const soft = vertex.pixels;
      const cover = std.saturate((1 - far) * soft + 0.5);
      // A loose bead has a rim of paper around it and catches the light
      const rim = std.saturate((far - 0.9) * soft + 0.5);
      const glint = std.saturate(
        (0.22 - std.distance(vertex.at, d.vec2f(-0.32, 0.36))) * soft + 0.5,
      );
      const bare =
        std.max(rim, glint) *
        std.smoothstep(0.25, 0.8, vertex.round) *
        std.smoothstep(1.4, 3, soft);
      return d.vec4f(std.mix(colours.$.ink, colours.$.paper, bare), cover);
    },
    alphaToCoverage: true,
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => beads.shown.draw(pass),
  });

  return { paper, form, ink };
}
