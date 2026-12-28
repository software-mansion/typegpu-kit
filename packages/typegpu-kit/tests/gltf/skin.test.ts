import { describe, expect, it } from 'vitest';
import * as gltf from '../../src/gltf/read.ts';
import type * as meshPool from '../../src/render/meshPool.ts';
import type * as skins from '../../src/render/skins.ts';
import { builder } from './glb.ts';

/** The values with -0 as 0, which `toEqual` tells apart. */
const plain = (values: ArrayLike<number>) => Array.from(values, (v) => v + 0);

const TRIANGLE = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
const QUARTER_Z = [0, 0, Math.SQRT1_2, Math.SQRT1_2];

/** A column-major translation. */
const moving = (x: number, y: number, z: number) => [
  1,
  0,
  0,
  0,
  0,
  1,
  0,
  0,
  0,
  0,
  1,
  0,
  x,
  y,
  z,
  1,
];

/** A column-major x-axis scale. */
const scaledX = (sx: number) => [sx, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

/** A column-major `diag(sx, 1, 1) * Rz(-45°)` matrix with a compressed rotated axis. */
const rotatedScaleX = (sx: number) => {
  const c = Math.SQRT1_2;
  return [sx * c, -c, 0, 0, sx * c, c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
};

/** A column-major matrix from a position, a unit quaternion and a scale. */
function matrixOf(
  [px, py, pz]: readonly number[],
  [x, y, z, w]: readonly number[],
  [sx, sy, sz]: readonly number[],
) {
  return [
    (1 - 2 * (y! * y! + z! * z!)) * sx!,
    2 * (x! * y! + w! * z!) * sx!,
    2 * (x! * z! - w! * y!) * sx!,
    0,
    2 * (x! * y! - w! * z!) * sy!,
    (1 - 2 * (x! * x! + z! * z!)) * sy!,
    2 * (y! * z! + w! * x!) * sy!,
    0,
    2 * (x! * z! + w! * y!) * sz!,
    2 * (y! * z! - w! * x!) * sz!,
    (1 - 2 * (x! * x! + y! * y!)) * sz!,
    0,
    px!,
    py!,
    pz!,
    1,
  ];
}

function multiply(a: readonly number[], b: readonly number[]) {
  return Array.from({ length: 16 }, (_, i) => {
    const column = Math.floor(i / 4);
    const row = i % 4;
    let sum = 0;
    for (let k = 0; k < 4; k++) sum += a[k * 4 + row] * b[column * 4 + k];
    return sum;
  });
}

/** Where each vertex of `mesh` goes under `skin` posed at rest: its joints' chains times their binds. */
function rested(skin: skins.SkinData, mesh: meshPool.MeshData) {
  const worlds: number[][] = [];
  for (const joint of skin.joints) {
    const local = matrixOf(joint.position, joint.rotation, joint.scale);
    worlds.push(joint.parent === -1 ? local : multiply(worlds[joint.parent], local));
  }
  const skinning = skin.joints.map((joint, j) =>
    multiply(worlds[j], Array.from(joint.inverseBind)),
  );

  const out = new Float32Array(mesh.positions.length);
  for (let v = 0; v < mesh.positions.length / 3; v++) {
    const [x, y, z] = mesh.positions.subarray(v * 3, v * 3 + 3);
    for (let k = 0; k < 4; k++) {
      const m = skinning[mesh.joints![v * 4 + k]];
      const weight = mesh.weights![v * 4 + k];
      for (let r = 0; r < 3; r++) {
        out[v * 3 + r] += weight * (m[r] * x! + m[4 + r] * y! + m[8 + r] * z! + m[12 + r]);
      }
    }
  }
  return out;
}

/**
 * An armature at x = 1 holding a hip a metre up, and a hand a metre above that holding a sword:
 * a triangle skinned to the hip and the hand, the sword's triangle hanging rigid from the hand.
 * Skin 0 lists the hip and the hand. `json` replaces what it names.
 */
function rigged(
  json: Record<string, unknown> = {},
  weights = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 0.25, 0.25, 0, 0]),
) {
  const file = builder();
  const position = file.accessor(TRIANGLE, 'VEC3');
  const joints = file.accessor(new Uint8Array([0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0]), 'VEC4');
  const shares = file.accessor(weights, 'VEC4');
  const binds = file.accessor(
    new Float32Array([...moving(-1, -1, 0), ...moving(-1, -2, 0)]),
    'MAT4',
  );

  const times = file.accessor(new Float32Array([0, 1]), 'SCALAR');
  const turns = file.accessor(new Float32Array([0, 0, 0, 1, ...QUARTER_Z]), 'VEC4');
  const steps = file.accessor(new Float32Array([0, 0.5]), 'SCALAR');
  const heights = file.accessor(new Float32Array([0, 1, 0, 0, 2, 0]), 'VEC3');
  const shifts = file.accessor(new Float32Array([1, 0, 0, 1, 0, 0]), 'VEC3');
  // In-tangent, value and out-tangent at each of two keys.
  const curve = file.accessor(
    new Float32Array([0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0]),
    'VEC3',
  );

  Object.assign(file.json, {
    scenes: [{ nodes: [0] }],
    nodes: [
      { name: 'armature', translation: [1, 0, 0], children: [1, 3] },
      { name: 'hip', translation: [0, 1, 0], children: [2] },
      { name: 'hand', translation: [0, 1, 0], children: [4] },
      { name: 'body', mesh: 0, skin: 0, translation: [5, 5, 5] },
      { name: 'sword', mesh: 1, translation: [0, 0.5, 0] },
    ],
    meshes: [
      {
        primitives: [{ attributes: { POSITION: position, JOINTS_0: joints, WEIGHTS_0: shares } }],
      },
      { primitives: [{ attributes: { POSITION: position } }] },
    ],
    skins: [{ joints: [1, 2], inverseBindMatrices: binds }],
    animations: [
      {
        name: 'wave',
        samplers: [
          { input: times, output: turns },
          { input: steps, output: heights, interpolation: 'STEP' },
          { input: times, output: shifts },
        ],
        channels: [
          { sampler: 0, target: { node: 2, path: 'rotation' } },
          { sampler: 1, target: { node: 1, path: 'translation' } },
          { sampler: 2, target: { node: 0, path: 'translation' } },
          { sampler: 0, target: { node: 2, path: 'weights' } },
        ],
      },
      {
        samplers: [{ input: times, output: curve, interpolation: 'CUBICSPLINE' }],
        channels: [{ sampler: 0, target: { node: 1, path: 'translation' } }],
      },
    ],
    ...json,
  });
  return file;
}

/** Whether `a` is `b` within a millionth. */
const near = (a: ArrayLike<number>, b: readonly number[]) =>
  Array.from(a).every((value, i) => Math.abs(value - b[i]) < 1e-6);

describe('gltf.read with a skin', () => {
  it('reads the joints and every node above them, parents first, as they rest and were bound', () => {
    const { skin } = gltf.read(rigged().build());
    expect(skin!.joints.map(({ name, parent }) => [name, parent])).toEqual([
      ['armature', -1],
      ['hip', 0],
      ['hand', 1],
    ]);
    expect(skin!.joints.map(({ position }) => plain(position))).toEqual([
      [1, 0, 0],
      [0, 1, 0],
      [0, 1, 0],
    ]);
    // The armature isn't in the file's skin, so it binds where it rests.
    expect(skin!.joints.map(({ inverseBind }) => plain(inverseBind))).toEqual([
      moving(-1, 0, 0),
      moving(-1, -1, 0),
      moving(-1, -2, 0),
    ]);
  });

  it('binds skinned vertices to the joints they list, and a mesh hanging from a joint to it', () => {
    const [mesh] = gltf.read(rigged().build()).meshes;
    // The sword, first in the tree, rests where its node puts it; the skinned mesh ignores its
    // node's transform.
    expect(plain(mesh!.positions)).toEqual([1, 2.5, 0, 2, 2.5, 0, 1, 3.5, 0, ...TRIANGLE]);
    const held = [2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0];
    const listed = [1, 1, 1, 1, 2, 1, 1, 1, 1, 2, 1, 1];
    expect(Array.from(mesh!.joints!)).toEqual([...held, ...listed]);
    const whole = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0];
    const shared = [1, 0, 0, 0, 1, 0, 0, 0, 0.5, 0.5, 0, 0];
    expect(Array.from(mesh!.weights!)).toEqual([...whole, ...shared]);
  });

  it('reads clips by the names of the nodes they move, skipping morph weights', () => {
    const [wave, unnamed] = gltf.read(rigged().build()).clips;
    expect(wave!.name).toBe('wave');
    expect(wave!.duration).toBe(1);
    expect(
      wave!.channels.map(({ joint, path, interpolation }) => [joint, path, interpolation]),
    ).toEqual([
      ['hand', 'rotation', 'linear'],
      ['hip', 'position', 'step'],
      ['armature', 'position', 'linear'],
    ]);
    expect(plain(wave!.channels[1].values)).toEqual([0, 1, 0, 0, 2, 0]);

    expect(unnamed!.name).toBe('animation 1');
    expect(unnamed!.channels[0].interpolation).toBe('cubic');
    expect(unnamed!.channels[0].values).toHaveLength(18);
  });

  it('keeps a part holding a skinned mesh bound to the skin, at the model origin', () => {
    const bytes = rigged().build();
    const { parts, meshes, skin } = gltf.read(bytes, { parts: ['body'] });
    const [body] = parts.body.meshes;

    expect(parts.body.position).toEqual([0, 0, 0]);
    expect(parts.body.rotation).toEqual([0, 0, 0, 1]);
    expect(plain(body!.positions)).toEqual(Array.from(TRIANGLE));
    expect(Array.from(body!.joints!)).toEqual([1, 1, 1, 1, 2, 1, 1, 1, 1, 2, 1, 1]);
    expect(Array.from(body!.weights!)).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 0.5, 0.5, 0, 0]);
    expect(near(rested(skin!, body!), Array.from(body!.positions))).toBe(true);
    // The sword stays in `meshes`, still hanging from the hand
    expect(Array.from(meshes[0].joints!)).toEqual([2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0]);

    // A part around the whole rig reads as the model does
    const whole = gltf.read(bytes, { parts: ['armature'] }).parts.armature.meshes;
    expect(whole).toEqual(gltf.read(bytes).meshes);
  });
});

/** Three vertices that follow the first, the second and the first joint their skin lists. */
const FOLLOWING = new Uint8Array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);

/**
 * A body on skin 0 and a glove on skin 1, each a triangle of its own material. The hip is a metre
 * up and the hand a metre above it. A skin lists `joints` with their `binds`, or without any.
 */
function dressed(
  skins: readonly { joints: number[]; binds?: number[][] }[],
  json: Record<string, unknown> = {},
) {
  const file = builder();
  const attributes = {
    POSITION: file.accessor(TRIANGLE, 'VEC3'),
    JOINTS_0: file.accessor(FOLLOWING, 'VEC4'),
    WEIGHTS_0: file.accessor(new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]), 'VEC4'),
  };
  Object.assign(file.json, {
    scenes: [{ nodes: [0, 2, 3] }],
    nodes: [
      { name: 'hip', translation: [0, 1, 0], children: [1] },
      { name: 'hand', translation: [0, 1, 0] },
      { name: 'body', mesh: 0, skin: 0 },
      { name: 'glove', mesh: 1, skin: 1 },
    ],
    meshes: [
      { primitives: [{ attributes, material: 0 }] },
      { primitives: [{ attributes, material: 1 }] },
    ],
    materials: [{ name: 'body' }, { name: 'glove' }],
    skins: skins.map(({ joints, binds }) => ({
      joints,
      ...(binds && {
        inverseBindMatrices: file.accessor(new Float32Array(binds.flat()), 'MAT4'),
      }),
    })),
    ...json,
  });
  return file.build();
}

/** The joint each vertex of a mesh from `dressed` follows. */
const followed = ({ joints }: meshPool.MeshData) => [0, 4, 8].map((at) => joints![at]);

describe('gltf.read with several skins', () => {
  const HIP = moving(0, -1, 0);
  const HAND = moving(0, -2, 0);
  const REST = moving(0, 0, 0);
  const opposite = dressed([
    { joints: [0, 1], binds: [HIP, HAND] },
    { joints: [1, 0], binds: [HAND, HIP] },
  ]);

  it('reads skins of the same joints as one, each mesh through its own list', () => {
    const { skin, meshes } = gltf.read(opposite);
    expect(skin!.joints.map(({ name, parent }) => [name, parent])).toEqual([
      ['hip', -1],
      ['hand', 0],
    ]);
    expect(skin!.joints.map(({ inverseBind }) => plain(inverseBind))).toEqual([HIP, HAND]);
    expect(meshes.map(followed)).toEqual([
      [0, 1, 0],
      [1, 0, 1],
    ]);
  });

  it('checks a mesh against the joints of its own skin', () => {
    const short = dressed([
      { joints: [0, 1], binds: [HIP, HAND] },
      { joints: [1], binds: [HAND] },
    ]);
    expect(() => gltf.read(short)).toThrow('bound to joint index 1. The skin has only 1 joints.');
  });

  it('throws for skins that bind a joint differently, naming it', () => {
    const moved = dressed([
      { joints: [0, 1], binds: [HIP, HAND] },
      { joints: [1, 0], binds: [moving(0, -3, 0), HIP] },
    ]);
    expect(() => gltf.read(moved)).toThrow('Two skins bind joint hand differently');
  });

  it('reads a skin without inverse binds as bound at the identity, whichever comes first', () => {
    const none = { joints: [0, 1] };
    const identity = { joints: [0, 1], binds: [REST, REST] };
    const placed = { joints: [0, 1], binds: [REST, HAND] };
    for (const skins of [
      [none, identity],
      [identity, none],
    ]) {
      const { skin } = gltf.read(dressed(skins));
      expect(skin!.joints.map(({ inverseBind }) => plain(inverseBind))).toEqual([REST, REST]);
    }
    for (const skins of [
      [none, placed],
      [placed, none],
    ]) {
      expect(() => gltf.read(dressed(skins))).toThrow('Two skins bind joint hand differently');
    }
  });

  it('allows for rounding relative to the size of a bind, rejecting small-scale flips', () => {
    const handAt = (y: number, other: number) =>
      dressed([
        { joints: [0, 1], binds: [HIP, moving(0, y, 0)] },
        { joints: [0, 1], binds: [HIP, moving(0, other, 0)] },
      ]);
    expect(gltf.read(handAt(-20_000, -20_001)).skin!.joints).toHaveLength(2);
    expect(() => gltf.read(handAt(-20_000, -20_003))).toThrow('joint hand');
    expect(() => gltf.read(handAt(-0.002, -0.003))).toThrow('joint hand');

    expect(
      gltf.read(
        dressed([
          { joints: [0, 1], binds: [HIP, scaledX(0.00005)] },
          { joints: [0, 1], binds: [HIP, scaledX(0.00005 + 1e-9)] },
        ]),
      ).skin!.joints,
    ).toHaveLength(2);
    expect(() =>
      gltf.read(
        dressed([
          { joints: [0, 1], binds: [HIP, scaledX(0.00005)] },
          { joints: [0, 1], binds: [HIP, scaledX(-0.00004)] },
        ]),
      ),
    ).toThrow('Two skins bind joint hand differently');

    // Rotated nonuniform scales must not let the unit axis mask differences on the compressed axis
    expect(
      gltf.read(
        dressed([
          { joints: [0, 1], binds: [HIP, rotatedScaleX(1e-5)] },
          { joints: [0, 1], binds: [HIP, rotatedScaleX(1e-5)] },
        ]),
      ).skin!.joints,
    ).toHaveLength(2);
    for (const [first, second] of [
      [1e-5, 9e-5],
      [9e-5, 1e-5],
      [0, 1e-5],
      [1e-5, 0],
    ]) {
      expect(() =>
        gltf.read(
          dressed([
            { joints: [0, 1], binds: [HIP, rotatedScaleX(first!)] },
            { joints: [0, 1], binds: [HIP, rotatedScaleX(second!)] },
          ]),
        ),
      ).toThrow('Two skins bind joint hand differently');
    }
  });

  it('rejects non-finite inverse bind matrices in any skin order', () => {
    for (const bad of [Infinity, NaN]) {
      const broken = [...HAND];
      broken[12] = bad;
      for (const skins of [
        [
          { joints: [0, 1], binds: [HIP, HAND] },
          { joints: [0, 1], binds: [HIP, broken] },
        ],
        [
          { joints: [0, 1], binds: [HIP, broken] },
          { joints: [0, 1], binds: [HIP, HAND] },
        ],
      ]) {
        expect(() => gltf.read(dressed(skins))).toThrow(
          "inverse bind matrices that aren't numbers",
        );
      }
    }
  });

  it('reads two separate skeletons as one skin with two roots', () => {
    const pair = dressed(
      [
        { joints: [0, 1], binds: [HIP, HAND] },
        { joints: [4, 5], binds: [REST, HIP] },
      ],
      {
        scenes: [{ nodes: [0, 2, 3, 4] }],
        nodes: [
          { name: 'hip', translation: [0, 1, 0], children: [1] },
          { name: 'hand', translation: [0, 1, 0] },
          { name: 'body', mesh: 0, skin: 0 },
          { name: 'glove', mesh: 1, skin: 1 },
          { name: 'tail', children: [5] },
          { name: 'tip', translation: [0, 1, 0] },
        ],
      },
    );
    const { skin, meshes } = gltf.read(pair);
    expect(skin!.joints.map(({ name, parent }) => [name, parent])).toEqual([
      ['hip', -1],
      ['hand', 0],
      ['tail', -1],
      ['tip', 2],
    ]);
    expect(meshes.map(followed)).toEqual([
      [0, 1, 0],
      [2, 3, 2],
    ]);
    for (const mesh of meshes) {
      expect(near(rested(skin!, mesh), Array.from(mesh.positions))).toBe(true);
    }
  });

  it('reads a rigid mesh beside a skinned one the file hides, without its skin', () => {
    const { meshes, skin } = gltf.read(
      dressed([{ joints: [0, 1] }], {
        nodes: [
          { name: 'hip', children: [1] },
          { name: 'hand' },
          { mesh: 0, skin: 0, extensions: { KHR_node_visibility: { visible: false } } },
          { mesh: 1 },
        ],
      }),
    );
    expect([meshes.length, skin]).toEqual([1, undefined]);
  });

  it('binds skinned parts through their own skins', () => {
    const { parts, meshes, skin } = gltf.read(opposite, { parts: ['body', 'glove'] });
    expect(meshes).toEqual([]);
    expect(parts.body.meshes.map(followed)).toEqual([[0, 1, 0]]);
    expect(parts.glove.meshes.map(followed)).toEqual([[1, 0, 1]]);
    expect(parts.glove.position).toEqual([0, 0, 0]);
    expect(near(rested(skin!, parts.glove.meshes[0]), Array.from(TRIANGLE))).toBe(true);
  });
});
