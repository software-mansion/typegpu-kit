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

const id = {
  write: (_color: d.v4f, vertex: { id: number }) => {
    'use gpu';
    return d.vec4u(vertex.id);
  },
};

export const storage = passes.create(root, { color: screen.scratch, depth: screen.depth });

export const swapped = passes.create(root, { color: screen.depth });

const scene = passes.create(root, {
  color: screen.hdr,
  depth: screen.depth,
  outputs: { id: { target: screen.id, ...id } },
});

const Corner = d.struct({ position: d.vec4f });

// `passes.drawing` infers the vertex and the pixel, so its callbacks need no annotations
const ember = {
  Vertex: Corner,
  at: () => {
    'use gpu';
    return Corner();
  },
  draw: () => {},
};
const embers = passes.drawing({
  ...ember,
  pixelOf: (vertex) => {
    'use gpu';
    return d.vec4f(vertex.position.z);
  },
});

// Embers carry no id for the `id` target
scene.add(embers);
scene.add(passes.drawing({ ...ember, only: 'color' }));

// A target that reads the pixel takes the drawings whose `pixelOf` returns what it reads
const rough = {
  write: (_color: d.v4f, _vertex: unknown, pixel: { roughness: number }) => {
    'use gpu';
    return d.vec4f(pixel.roughness);
  },
};
const surfaces = passes.create(root, {
  color: screen.hdr,
  outputs: { rough: { target: screen.hdr, ...rough } },
});
const Surface = d.struct({ color: d.vec4f, roughness: d.f32 });
surfaces.add(
  passes.drawing({
    ...ember,
    pixelOf: () => {
      'use gpu';
      return Surface();
    },
  }),
);
surfaces.add(embers);

// A field the vertex lacks is an error where it is read
export const lacking = passes.drawing({
  ...ember,
  pixelOf: (vertex) => {
    'use gpu';
    return d.vec4f(vertex.uv.x);
  },
});

export const flat = passes.drawing({
  ...ember,
  pixelOf: () => {
    'use gpu';
    return d.vec3f(1);
  },
});

// An output can't take the name of a target the plan has a field for
export const named = passes.create(root, { outputs: { color: { target: screen.hdr } } });
