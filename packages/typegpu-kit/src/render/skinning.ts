import * as table from '../table.ts';
import { unfilled } from '../inject.ts';
import { meshes } from '../geometry/index.ts';
import { d, std, tgpu } from 'typegpu';
import {
  boundsOf,
  Influences,
  influencesAt,
  partAt,
  partsOf,
  Sphere,
  type Vertex,
} from './meshPool.ts';

// What `poses` animates and its vertices read, which only the kit's own code and tests see

/**
 * This schema selects a clip or line and whether it loops. Its cycle is at `offset + time * speed /
 * duration` cycles, where a line's duration mixes its clips' by `mix`. Clip `0xffffffff` plays
 * nothing.
 */
export const Playing = d.struct({
  clip: d.u32,
  loops: d.u32,
  offset: d.f32,
  speed: d.f32,
  mix: d.f32,
});

/**
 * This schema holds a layer's current and preceding plays. The fade starts at `fadeStart` and
 * lasts `fade` seconds.
 */
export const Track = d.struct({
  playing: Playing,
  previous: Playing,
  fadeStart: d.f32,
  fade: d.f32,
  weight: d.f32,
});

/**
 * This table holds a track for the base and for each of three layers. Each track is a field of its
 * own, so a CPU write to one leaves the others as kernels wrote them. `born` marks a pose added
 * since the last `animate`, which leaves in `joints` a sphere around where it placed them, and in
 * `stretch` the most one lengthens what it moves.
 */
export const Pose = table.define('Pose', {
  device: {
    joints: Sphere,
    track0: Track,
    track1: Track,
    track2: Track,
    track3: Track,
    born: d.u32,
    stretch: d.f32,
  },
});

/**
 * This schema holds the time `animate` poses at and where the halves of the joints buffer start:
 * the one it writes this frame and the one it wrote the frame before.
 */
export const PoseTime = d.struct({ time: d.f32, now: d.u32, before: d.u32 });

const missing = unfilled('the poses', 'figures', 'a `poses.create`');
/** Reads joints in pose order. Each joint occupies the top three rows of its skinning matrix. */
export const poseJoints = tgpu.accessor(d.arrayOf(d.vec4f), missing);
export const jointCount = tgpu.accessor(d.u32, missing);
/** Gives the first row of the joints' half that vertices read. */
export const jointHalf = tgpu.accessor(d.u32, missing);

const Rows = d.struct({ x: d.vec4f, y: d.vec4f, z: d.vec4f });

const blended = (influences: d.Infer<typeof Influences>, id: number) => {
  'use gpu';
  // Read jointCount first so missing injection reports the poses rather than their table
  const joints = jointCount.$;
  const first = Pose.slotOf(id) * joints;
  const half = jointHalf.$;
  // A mesh without joints keeps its place, such as a sword beside the hand that holds it
  const still = std.select(0, 1, std.allEq(influences.weights, d.vec4f()));
  let x = d.vec4f(still, 0, 0, 0);
  let y = d.vec4f(0, still, 0, 0);
  let z = d.vec4f(0, 0, still, 0);
  for (const k of tgpu.unroll([0, 1, 2, 3])) {
    const weight = influences.weights[k];
    // Most vertices follow fewer than four joints, and the reads are what skinning costs on a phone
    if (weight !== 0) {
      const at = half + (first + influences.joints[k]) * 3;
      x += poseJoints.$[at] * weight;
      y += poseJoints.$[at + 1] * weight;
      z += poseJoints.$[at + 2] * weight;
    }
  }
  return Rows({ x, y, z });
};

/**
 * Returns the matrix that moves a vertex in pose `id`, for vertices you keep outside a mesh pool:
 * `joints` are its four joints in the skin and `weights` add up to 1.
 */
export const skinMatrix = (id: number, joints: d.v4u, weights: d.v4f) => {
  'use gpu';
  const rows = blended(Influences({ joints, weights }), id);
  return std.transpose(d.mat4x4f(rows.x, rows.y, rows.z, d.vec4f(0, 0, 0, 1)));
};

/** Transforms the position of pool vertex `i` by the weighted joints in pose `id`. */
export const skinnedPosition = (i: number, position: d.v3f, id: number) => {
  'use gpu';
  const rows = blended(influencesAt(i), id);
  const p = d.vec4f(position, 1);
  return d.vec3f(std.dot(rows.x, p), std.dot(rows.y, p), std.dot(rows.z, p));
};

/**
 * Moves pool vertex `i` by the weighted joints in pose `id`, such as in a kind's `deform`. A mesh
 * without joints stays where it is.
 */
export const skinned = (i: number, vertex: Vertex, id: number) => {
  'use gpu';
  const rows = blended(influencesAt(i), id);
  const p = d.vec4f(vertex.position, 1);
  const n = vertex.normal;
  // The cofactors turn a normal as the inverse transpose does, so stretched joints shade right
  const x = std.cross(rows.y.xyz, rows.z.xyz);
  const y = std.cross(rows.z.xyz, rows.x.xyz);
  const z = std.cross(rows.x.xyz, rows.y.xyz);
  const facing = std.sign(std.dot(rows.x.xyz, x));
  return meshes.Vertex({
    position: d.vec3f(std.dot(rows.x, p), std.dot(rows.y, p), std.dot(rows.z, p)),
    normal: d.vec3f(std.dot(x, n), std.dot(y, n), std.dot(z, n)) * facing,
    uv: vertex.uv,
  });
};

/**
 * Returns a sphere in object space around `model` in pose `id`, whatever its clips, layers, `local`
 * or `solve` do, for a kind's `bounds`. `model` is the instance's, and its data needs a `skin`.
 */
export const around = (id: number, model: number) => {
  'use gpu';
  const slot = Pose.slotOf(id);
  const sphere = Sphere(Pose.joints(slot));
  const placed = sphere.radius;
  const stretch = Pose.stretch(slot);
  const parts = partsOf(model, 0);
  for (let i = parts.x; i < parts.x + parts.y; i++) {
    const part = partAt(i);
    let radius = placed + part.reach * stretch;
    if (part.reach === 0) {
      // A mesh without joints keeps its place
      const box = boundsOf(part.mesh);
      radius = std.distance(sphere.center, box.center) + std.length(box.half);
    }
    sphere.radius = std.max(sphere.radius, radius);
  }
  return sphere;
};

/**
 * Makes a kind's instances follow the pose their `pose` field names, and culls them by it:
 * `instances.define('Guard', poses.posed)`, or spread with fields and hooks of your own.
 */
export const posed = {
  host: { pose: d.u32 },
  deform: (vertex: Vertex, instance: { readonly pose: number }, vertexIndex: number) => {
    'use gpu';
    return skinned(vertexIndex, vertex, instance.pose);
  },
  bounds: (instance: { readonly pose: number; readonly model: number }) => {
    'use gpu';
    return around(instance.pose, instance.model);
  },
};
