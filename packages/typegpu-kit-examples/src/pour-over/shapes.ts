import { meshes } from '@typegpu/kit/geometry';
import { d, std, tgpu } from 'typegpu';
import { hex } from './relief.ts';

// The farm's models, made of the kit's shapes. Each vertex carries its paint's number in uv.x

/** Paints by number: linear colour, and roughness in w. A roughness above 1 glows. */
const PAINTS = {
  wall: [0xf6ead2, 0.8],
  roof: [0x1f6a68, 0.55],
  brick: [0xb4513a, 0.9],
  door: [0x8a3a22, 0.6],
  lamp: [0xffb648, 2],
  hull: [0xf4efe2, 0.4],
  stripe: [0xd8391c, 0.4],
  plank: [0xb07a45, 0.6],
  coat: [0xf0a50c, 0.42],
  skin: [0xe8a27c, 0.6],
  beard: [0xf5f0e8, 0.9],
  boot: [0x24435c, 0.4],
  leaf: [0x1d5420, 0.34],
  young: [0x4f8530, 0.4],
  bark: [0x6b4a30, 0.9],
  cherry: [0xd11a1f, 0.22],
} as const;
type Paint = keyof typeof PAINTS;
const NAMES = Object.keys(PAINTS) as Paint[];

const paints = tgpu.const(
  d.arrayOf(d.vec4f, NAMES.length),
  NAMES.map((name) => {
    const [color, roughness] = PAINTS[name];
    return d.vec4f(hex(color), roughness);
  }),
);

/** Colour and roughness of the paint a vertex carries. */
export const paintOf = (uv: d.v2f) => {
  'use gpu';
  return d.vec4f(paints.$[d.u32(uv.x)]);
};

type Shape = ReturnType<typeof meshes.box>;

interface Placing {
  readonly at?: readonly [number, number, number];
  /** Radians around x, y and z, applied in that order. */
  readonly turn?: readonly [number, number, number];
  readonly scale?: readonly [number, number, number];
}

const placing = (at: d.v3f, turn: d.v3f, scale: d.v3f) => {
  'use gpu';
  const turned = std.rotationZ4(turn.z) * std.rotationY4(turn.y) * std.rotationX4(turn.x);
  return std.translation4(at) * turned * std.scaling4(scale);
};

const placed = (shape: Shape, paint: Paint, { at, turn, scale }: Placing = {}): Shape => {
  const number = NAMES.indexOf(paint) + 0.5;
  const place = placing(
    d.vec3f(...(at ?? [0, 0, 0])),
    d.vec3f(...(turn ?? [0, 0, 0])),
    d.vec3f(...(scale ?? [1, 1, 1])),
  );
  const painted = meshes.map(shape, meshes.Vertex, (vertex) => {
    'use gpu';
    return meshes.Vertex({
      position: vertex.position,
      normal: vertex.normal,
      uv: d.vec2f(number, vertex.uv.y),
    });
  });
  return meshes.transform(painted, place);
};

/** A shape bent by `at`, whose normals follow from the bend. */
const bent = (shape: Shape, at: (uv: d.v2f) => d.v3f): Shape =>
  meshes.map(shape, meshes.Vertex, (vertex) => {
    'use gpu';
    const e = 0.004;
    const uv = std.clamp(vertex.uv, d.vec2f(e), d.vec2f(1 - e));
    const across = at(uv + d.vec2f(e, 0)) - at(uv - d.vec2f(e, 0));
    const along = at(uv + d.vec2f(0, e)) - at(uv - d.vec2f(0, e));
    const normal = std.normalize(std.cross(along, across) + d.vec3f(0, 1e-9, 0));
    return meshes.Vertex({ position: at(vertex.uv), normal, uv: vertex.uv });
  });

/** Half the boat's length and beam, and its depth. */
export const BOAT = { half: 0.25, beam: 0.105, deep: 0.085 };

/** The hull as one skin: u from stern to bow, v down the inside and back up the outside. */
const hullAt = (uv: d.v2f) => {
  'use gpu';
  const x = uv.x * 2 - 1;
  const outside = uv.y > 0.5;
  const v = std.select(uv.y * 4 - 1, 3 - uv.y * 4, outside);
  const inset = std.select(0.017, 0, outside);
  const taper = std.pow(std.max(0, 1 - std.pow(std.abs(x), 2.4)), 0.62);
  const beam = std.max(0.002, BOAT.beam * taper * std.mix(1, 0.93, x) - inset);
  const angle = v * Math.PI * 0.5;
  const sheer = 0.034 * x * x;
  const deep = std.max(0.004, BOAT.deep * std.mix(0.55, 1, taper) - inset);
  const y = sheer - deep * std.pow(std.max(0, std.cos(angle)), 0.7);
  return d.vec3f(x * (BOAT.half - inset), y, beam * std.sin(angle));
};

export const boat = () => {
  const skin = bent(meshes.plane({ widthSegments: 26, depthSegments: 32 }), hullAt);
  const hull = placed(skin, 'hull');
  // The strake and the inside are painted by height and side in the material
  const bench = meshes.box({ width: 0.045, height: 0.012, depth: 0.17 });
  return meshes.concat(
    hull,
    placed(bench, 'plank', { at: [-0.015, -0.022, 0] }),
    placed(bench, 'plank', { at: [0.13, -0.014, 0], scale: [0.9, 1, 0.8] }),
    placed(bench, 'plank', { at: [-0.15, -0.014, 0], scale: [0.9, 1, 0.8] }),
  );
};

/** The boatman, sitting with his feet at y = 0 and looking along +x. */
export const boatman = () => {
  const limb = meshes.capsule({ radius: 0.022, height: 0.05, segments: 3 });
  return meshes.concat(
    placed(meshes.capsule({ radius: 0.05, height: 0.055, segments: 5 }), 'coat', {
      at: [0, 0.075, 0],
      scale: [0.95, 1, 1.12],
    }),
    placed(limb, 'boot', { at: [0.05, 0.012, 0.027], turn: [0, 0, 1.45] }),
    placed(limb, 'boot', { at: [0.05, 0.012, -0.027], turn: [0, 0, 1.45] }),
    placed(limb, 'coat', { at: [0.034, 0.098, 0.062], turn: [0.25, 0, 1.1] }),
    placed(limb, 'coat', { at: [0.034, 0.098, -0.062], turn: [-0.25, 0, 1.1] }),
    placed(meshes.sphere({ radius: 0.019, segments: 10, rings: 8 }), 'skin', {
      at: [0.072, 0.08, 0.066],
    }),
    placed(meshes.sphere({ radius: 0.019, segments: 10, rings: 8 }), 'skin', {
      at: [0.072, 0.08, -0.066],
    }),
  );
};

/** His head, the neck at the origin. */
export const head = () =>
  meshes.concat(
    placed(meshes.icosphere({ radius: 0.045, segments: 6 }), 'skin', { at: [0, 0.035, 0] }),
    placed(meshes.icosphere({ radius: 0.036, segments: 5 }), 'beard', {
      at: [0.022, 0.012, 0],
      scale: [0.9, 1.05, 1.08],
    }),
    placed(meshes.sphere({ radius: 0.011, segments: 10, rings: 8 }), 'skin', {
      at: [0.05, 0.036, 0],
    }),
    placed(meshes.sphere({ radius: 0.0055, segments: 8, rings: 6 }), 'boot', {
      at: [0.041, 0.05, 0.016],
    }),
    placed(meshes.sphere({ radius: 0.0055, segments: 8, rings: 6 }), 'boot', {
      at: [0.041, 0.05, -0.016],
    }),
  );

/** His sou'wester, the crown of his head at the origin. */
export const hat = () =>
  meshes.concat(
    placed(meshes.sphere({ radius: 0.049, segments: 24, rings: 14 }), 'coat', {
      at: [0, 0.004, 0],
      scale: [1, 0.86, 1],
    }),
    placed(meshes.sphere({ radius: 0.078, segments: 28, rings: 10 }), 'coat', {
      at: [-0.016, -0.004, 0],
      turn: [0, 0, 0.16],
      scale: [1.05, 0.12, 0.92],
    }),
  );

/** An oar along +z, the rowlock at the origin. */
export const oar = () =>
  meshes.concat(
    placed(meshes.cylinder({ radius: 0.0075, height: 0.3, radialSegments: 8 }), 'plank', {
      at: [0, 0, 0.09],
      turn: [Math.PI / 2, 0, 0],
    }),
    placed(
      meshes.roundedBox({ width: 0.036, height: 0.008, depth: 0.09, radius: 0.004 }),
      'stripe',
      {
        at: [0, 0, 0.27],
      },
    ),
  );

export const house = () => {
  const wall = meshes.box({ width: 0.25, height: 0.17, depth: 0.19 });
  const pane = meshes.box({ width: 0.042, height: 0.052, depth: 0.012 });
  const slope = 0.82;
  const tile = meshes.roundedBox({ width: 0.3, height: 0.022, depth: 0.165, radius: 0.008 });
  // A box turned on its edge fills the gable under the roof
  const gable = meshes.box({ width: 0.246, height: 0.13, depth: 0.13 });
  return meshes.concat(
    placed(wall, 'wall', { at: [0, 0.07, 0] }),
    placed(gable, 'wall', { at: [0, 0.15, 0], turn: [Math.PI / 4, 0, 0], scale: [1, 0.98, 0.98] }),
    placed(tile, 'roof', { at: [0, 0.2, 0.062], turn: [slope, 0, 0] }),
    placed(tile, 'roof', { at: [0, 0.2, -0.062], turn: [-slope, 0, 0] }),
    placed(meshes.box({ width: 0.045, height: 0.12, depth: 0.045 }), 'brick', {
      at: [0.075, 0.245, -0.03],
    }),
    placed(meshes.box({ width: 0.058, height: 0.016, depth: 0.058 }), 'wall', {
      at: [0.075, 0.306, -0.03],
    }),
    placed(meshes.box({ width: 0.052, height: 0.09, depth: 0.012 }), 'door', {
      at: [0, 0.033, 0.095],
    }),
    placed(pane, 'lamp', { at: [-0.078, 0.082, 0.094] }),
    placed(pane, 'lamp', { at: [0.078, 0.082, 0.094] }),
    placed(pane, 'lamp', { at: [-0.124, 0.08, 0], turn: [0, Math.PI / 2, 0] }),
    placed(pane, 'lamp', { at: [0.124, 0.08, 0], turn: [0, Math.PI / 2, 0] }),
    placed(meshes.cylinder({ radius: 0.02, height: 0.014, radialSegments: 20 }), 'lamp', {
      at: [-0.122, 0.17, 0],
      turn: [0, 0, Math.PI / 2],
    }),
  );
};

/** A coffee leaf: a ball pressed flat, folded down its middle and drooping to its tip. */
const leafAt = (vertex: d.Infer<typeof meshes.Vertex>) => {
  'use gpu';
  const p = vertex.position;
  const along = p.x + 0.5;
  const wide = std.sqrt(std.max(0, along)) * 0.95;
  const z = p.z * wide * 0.62;
  const y = p.y * 0.05 + std.abs(z) * 0.4 + along * 0.32 - along * along * 0.62;
  const side = std.sign(p.y + 0.0001);
  return meshes.Vertex({
    position: d.vec3f(along, y, z),
    normal: std.normalize(d.vec3f(-0.1, side, -std.sign(z) * 0.4 * side + p.z * 0.5)),
    uv: vertex.uv,
  });
};

/** A coffee bush about one unit high: pairs of glossy leaves up a stem, and ripe cherries. */
export const bush = () => {
  const leaf = meshes.map(
    meshes.sphere({ radius: 0.5, segments: 10, rings: 5 }),
    meshes.Vertex,
    leafAt,
  );
  const cherry = meshes.sphere({ radius: 0.075, segments: 10, rings: 7 });
  const parts = [
    placed(meshes.cylinder({ radius: 0.035, height: 0.85, radialSegments: 6 }), 'bark', {
      at: [0, 0.4, 0],
    }),
  ];
  for (let k = 0; k < 13; k++) {
    const up = k / 12;
    const turn = k * 2.4;
    const long = 0.72 - up * 0.38;
    parts.push(
      placed(leaf, up > 0.8 ? 'young' : 'leaf', {
        at: [0, 0.16 + up * 0.72, 0],
        turn: [0, turn, 0],
        scale: [long, long * (0.7 + up), long],
      }),
    );
    if (k % 2 === 1 && k < 11) {
      const out = 0.13 + (k % 3) * 0.05;
      parts.push(
        placed(cherry, 'cherry', {
          at: [Math.cos(turn + 1) * out, 0.2 + up * 0.62, -Math.sin(turn + 1) * out],
        }),
      );
    }
  }
  return meshes.concat(...parts);
};
