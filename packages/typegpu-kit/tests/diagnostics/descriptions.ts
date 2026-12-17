import { d, type TgpuRoot } from 'typegpu';
import { passes, targets } from '../../src/index.ts';

declare const root: TgpuRoot;
const screen = targets.create(
  root,
  { width: 1, height: 1 },
  {
    hdr: { format: 'rgba16float' },
    id: { format: 'r32uint' },
    scratch: { format: 'rgba16float', storage: true, render: false },
    depth: { format: 'depth24plus' },
  },
);

const id = passes.output(d.u32, {
  write: (pixel: { id: number }) => {
    'use gpu';
    return pixel.id;
  },
});

export const storage = passes.create(root, { color: screen.scratch, depth: screen.depth });

const scene = passes.create(root, {
  color: screen.hdr,
  depth: screen.depth,
  outputs: { id: { target: screen.id, write: id } },
});

const Corner = d.struct({ position: d.vec4f });
const Glow = d.struct({ color: d.vec4f });

// `passes.drawing` infers the vertex and the pixel, so its callbacks need no annotations
const embers = passes.drawing({
  Vertex: Corner,
  at: () => {
    'use gpu';
    return Corner();
  },
  pixelOf: (vertex) => {
    'use gpu';
    return Glow({ color: d.vec4f(vertex.position.z) });
  },
  color: passes.shaded,
  draw: (pass) => pass.draw(3),
});

export const any: passes.AnyDrawing = embers;

// Embers carry no id for the `id` target
export const missing = scene.add(embers);
export const left = scene.without(scene.outputs.id).add(embers);

// A field the vertex lacks is an error where it is read
export const lacking = passes.drawing({
  Vertex: Corner,
  at: () => {
    'use gpu';
    return Corner();
  },
  pixelOf: (vertex) => {
    'use gpu';
    return Glow({ color: d.vec4f(vertex.uv.x) });
  },
  color: passes.shaded,
  draw: (pass) => pass.draw(3),
});
