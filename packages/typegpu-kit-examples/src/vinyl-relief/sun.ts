// The label in the middle of the record. From above it is flat print; from the grooves it is a
// dome, and the sun

import { cameras, passes, text, type Font } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { INK, LABEL, PAPER, RED, type Stage } from './stage.ts';

const RINGS = 40;
const SIDES = 96;
/** The dome's height at the bottom of the camera's drop, as a share of its radius. */
const TALL = 1.02;
const TURN = Math.PI * 2;
/** Lines of the label: text, size in world units, and distance from the middle, up positive. */
const LINES = [
  ['LONG PLAY', 0.052, 0.135],
  ['SIDE A', 0.026, 0.085],
  ['8 GROOVES, 32 BARS', 0.02, -0.095],
  ['1 COUNTRY', 0.02, -0.128],
] as const;

export function createSun(root: TgpuRoot, stage: Stage, font: Font) {
  const { now } = stage;

  /** Height of the dome at a flat distance from its middle. */
  const domed = (r: number) => {
    'use gpu';
    const across = std.saturate(r / LABEL);
    // Beats make the sun jump
    const tall = std.mix(0.03, TALL * (1 + 0.045 * stage.beaten()), now.$.country) * LABEL;
    return std.sqrt(std.max(1 - across * across, 0)) * tall;
  };

  const Vertex = d.struct({ position: d.vec4f, world: d.vec3f, arc: d.f32 });
  const dome = passes.drawing({
    label: 'sun',
    Vertex,
    primitive: { topology: 'triangle-strip' },
    at: (vertexIndex, ring) => {
      'use gpu';
      const arc = (d.f32(ring) + d.f32(vertexIndex & 1)) / RINGS;
      const angle = (d.f32(vertexIndex >>> 1) / SIDES) * TURN;
      const r = std.sin(arc * Math.PI * 0.5) * LABEL;
      const world = d.vec3f(std.cos(angle) * r, domed(r), std.sin(angle) * r);
      return Vertex({ position: cameras.toClip(world), world, arc });
    },
    pixelOf: ({ world, arc }) => {
      'use gpu';
      const r = std.length(world.xz);
      const width = std.fwidth(r);
      // Dots along the dome, from its top
      const uv = stage.welded((world.xz / std.max(r, 1e-4)) * arc * LABEL * 1.57);
      const low = 1 - std.saturate(world.y / (LABEL * TALL));
      const haze = std.smoothstep(0.35, 1.05, low) * 0.72 * now.$.country;
      let color = std.mix(RED, PAPER, stage.dots(uv, std.dpdx(uv), std.dpdy(uv), haze, 1.1));
      const flat = 1 - std.saturate(now.$.country * 3);
      color = std.mix(color, PAPER, ringed(r, LABEL * 0.93, 0.0022, width) * flat);
      color = std.mix(color, INK, std.saturate((0.016 - r) / width + 0.5) * flat);
      return d.vec4f(color, 1);
    },
    draw: (pass) => pass.draw((SIDES + 1) * 2, RINGS),
  });

  const lines = text.create(root, font, {
    capacity: LINES.length,
    length: 20,
    place: (position, offset) => {
      'use gpu';
      const flat = d.vec2f(position.x + offset.x, position.z - offset.y);
      const angle = now.$.spun * TURN;
      const c = std.cos(angle);
      const s = std.sin(angle);
      const world = d.vec3f(flat.x * c - flat.y * s, 0, flat.x * s + flat.y * c);
      world.y = domed(std.length(flat)) + 0.004;
      return cameras.toClip(world);
    },
    shade: (fragment) => {
      'use gpu';
      const fill = std.saturate(fragment.distance + 0.7) * (1 - std.saturate(now.$.country * 12));
      return d.vec4f(fragment.color.xyz * fill, fill);
    },
  });
  LINES.forEach(([line, em, up], i) => {
    lines.write(i, line, { em, tracking: 0.06 });
    lines.labels.patch({
      [i]: { position: [0, 0, -up], color: [PAPER.x, PAPER.y, PAPER.z, 1] },
    });
  });

  return { dome, print: lines.drawing };
}

const ringed = (r: number, at: number, half: number, width: number) => {
  'use gpu';
  return std.saturate((half - Math.abs(r - at)) / width + 0.5);
};
