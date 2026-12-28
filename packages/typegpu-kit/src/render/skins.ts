/**
 * This module binds models to a skeleton as plain data: it fits a sword to a hand, or a second
 * character to the skeleton of the first. It needs no GPU.
 *
 * @module
 */

import { mat4d, vec3d } from 'wgpu-matrix';
import type { MeshData, ModelData } from './meshPool.ts';

type Triple = readonly [number, number, number];

/** This type describes a joint returned by `gltf.read`. */
export interface JointData {
  /** Names the joint targeted by clip channels. */
  readonly name: string;
  /** Gives the parent joint index, which must precede this joint. A root joint uses -1. */
  readonly parent: number;
  /** Sets the rest position in parent space. */
  readonly position: Triple;
  /** Sets rotation as a unit quaternion `[x, y, z, w]`. */
  readonly rotation: readonly [number, number, number, number];
  readonly scale: Triple;
  /**
   * Transforms model space to joint space at binding. The matrix contains 16 floats in
   * column-major order.
   */
  readonly inverseBind: ArrayLike<number>;
}

/** This type describes the joints that move a model, as returned by `gltf.read`. */
export interface SkinData {
  readonly joints: readonly JointData[];
}

/**
 * Finds the joint named `name`. Throws listing the names the skin has.
 *
 * @param skin the skin to look in
 * @param name the joint's name in the file
 * @returns its index, as a `solve` hook and `poses.jointMatrix` take it
 */
export function jointNamed(skin: SkinData, name: string): number {
  const { joints } = skin;
  const at = joints.findIndex((each) => each.name === name);
  if (at < 0) {
    const all = joints.map((each) => `'${each.name}'`);
    throw new Error(`The skin has no joint named '${name}'; it has ${all.join(', ')}.`);
  }
  return at;
}

/**
 * Whether `m` can be inverted, however small it scales.
 *
 * @hidden
 */
export function invertible(m: ArrayLike<number>) {
  const axes = [0, 4, 8].map((c) => Math.hypot(m[c], m[c + 1], m[c + 2]));
  const least = 1e-12 * axes[0] * axes[1] * axes[2] * Math.abs(m[15]);
  return Math.abs(mat4d.determinant(m)) > least;
}

/**
 * The inverse of `m`, or an error that names `what` it is.
 *
 * @hidden
 */
export function inverted(m: ArrayLike<number>, what: string) {
  if (!invertible(m)) throw new Error(`${what} can't be inverted.`);
  return mat4d.inverse(m);
}

/**
 * Moves a mesh by a column-major matrix. Normals follow by the cofactors, which is the inverse
 * transpose without its division, and a mirror turns the triangles around to keep their front.
 *
 * @hidden
 */
export function move(
  mesh: Pick<MeshData, 'positions' | 'normals' | 'indices'>,
  m: ArrayLike<number>,
): { positions: Float32Array; normals: Float32Array; indices: Uint32Array } {
  const positions = Float32Array.from(mesh.positions);
  const normals = Float32Array.from(mesh.normals);
  const indices = Uint32Array.from(mesh.indices);
  const [a, b, c] = [0, 4, 8].map((at) => vec3d.create(m[at], m[at + 1], m[at + 2]));
  const [x, y, z] = [vec3d.cross(b, c), vec3d.cross(c, a), vec3d.cross(a, b)];
  const mirrored = vec3d.dot(a, x) < 0;

  for (let i = 0; i < positions.length; i += 3) {
    const [px, py, pz] = [positions[i], positions[i + 1], positions[i + 2]];
    const [nx, ny, nz] = [normals[i], normals[i + 1], normals[i + 2]];
    let square = 0;
    for (let r = 0; r < 3; r++) {
      const normal = x[r] * nx + y[r] * ny + z[r] * nz;
      positions[i + r] = a[r] * px + b[r] * py + c[r] * pz + m[12 + r];
      normals[i + r] = normal;
      square += normal * normal;
    }
    const scale = (mirrored ? -1 : 1) / (Math.sqrt(square) || 1);
    for (let r = 0; r < 3; r++) normals[i + r] *= scale;
  }
  if (mirrored) {
    for (let i = 0; i < indices.length; i += 3) {
      [indices[i + 1], indices[i + 2]] = [indices[i + 2], indices[i + 1]];
    }
  }
  return { positions, normals, indices };
}

/** These options attach a model to a joint. */
export interface AttachOptions {
  /**
   * Gives a column-major matrix from the model's space to the joint's, such as a turn for an item
   * modelled facing the other way. Default the model is in the joint's space.
   */
  readonly offset?: ArrayLike<number>;
}

/**
 * Attaches `model` to one joint of `skin`, such as a sword to a hand. It binds every mesh vertex
 * to that joint so posed instances follow it. The model coordinates must be in joint space, or
 * `offset` takes them there. Throws for an `offset` other than 16 numbers, and for a mesh whose
 * positions, normals and indices disagree on its vertices.
 *
 * @param model the model it holds
 * @param skin the skin whose joint holds it
 * @param joint the name of the joint that holds it
 * @returns the model, its meshes bound to the joint
 */
export function attach(
  model: ModelData,
  skin: SkinData,
  joint: string,
  options: AttachOptions = {},
): ModelData {
  const { offset } = options;
  const index = jointNamed(skin, joint);
  if (offset && offset.length !== 16) {
    throw new RangeError(
      `attach's \`offset\` is a 4×4 matrix of 16 numbers, got ${offset.length}.`,
    );
  }
  // Take the model to the joint, then to where the joint binds, which its inverse bind undoes
  const bind = inverted(skin.joints[index].inverseBind, `Joint '${joint}''s inverse bind`);
  const into = offset ? mat4d.multiply(bind, offset) : bind;
  inverted(into, `The offset for joint '${joint}'`);

  const meshes = model.meshes.map((mesh, i) => {
    const count = mesh.positions.length / 3;
    if (
      !Number.isInteger(count) ||
      mesh.normals.length !== mesh.positions.length ||
      mesh.indices.length % 3 !== 0 ||
      Array.prototype.some.call(mesh.indices, (at: number) => at >= count)
    ) {
      throw new RangeError(
        `attach can't bind mesh ${i}: its positions, normals and indices don't agree on ${count} vertices.`,
      );
    }
    return {
      ...mesh,
      ...move(mesh, into),
      joints: Uint16Array.from({ length: count * 4 }, (_, k) => (k % 4 ? 0 : index)),
      weights: Float32Array.from({ length: count * 4 }, (_, k) => (k % 4 ? 0 : 1)),
    };
  });
  return { meshes, images: model.images, skin };
}

const agree = (a: ArrayLike<number>, b: ArrayLike<number>) =>
  Array.from(a).every((value, i) => Math.abs(value - b[i]) <= 1e-4 * Math.max(1, Math.abs(value)));

/**
 * Rebinds a skinned `model` from `from` to `to` by joint name. Use this when files list the same
 * rig joints in different orders, so one set of poses can move them all. Meshes without joints
 * stay unchanged. Throws if `to` lacks a joint or has a different inverse bind.
 *
 * @param model a model skinned to `from`
 * @param from the skin it was made for
 * @param to the skin whose poses move it
 * @returns the model, skinned to `to`
 */
export function rebind(model: ModelData, from: SkinData, to: SkinData): ModelData {
  const named = new Map<string, number>();
  for (const [i, { name }] of to.joints.entries()) {
    if (named.has(name)) throw new Error(`Two of the skin's joints are named '${name}'.`);
    named.set(name, i);
  }

  const remap = from.joints.map(({ name, inverseBind }) => {
    const at = named.get(name);
    if (at === undefined) throw new Error(`The skin has no joint named '${name}'.`);
    if (!agree(inverseBind, to.joints[at].inverseBind)) {
      throw new Error(`The skins bind their joint '${name}' in different places.`);
    }
    return at;
  });

  const meshes = model.meshes.map((mesh) => {
    if (!mesh.joints) return mesh;
    const joints = Uint16Array.from(mesh.joints, (joint) => {
      const at = remap[joint];
      if (at === undefined) {
        throw new Error(`A mesh is bound to joint ${joint}, and its skin has ${remap.length}.`);
      }
      return at;
    });
    return { ...mesh, joints };
  });
  return { meshes, images: model.images, skin: to };
}
