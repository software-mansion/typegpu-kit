import { instances, materials, type MeshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { srgbToLinear } from '@typegpu/color';
import { mat3, quat, vec3, type Vec3 } from 'wgpu-matrix';
import { d, std, type TgpuRoot } from 'typegpu';
import { DISC, LIMBS } from './layout.ts';
import { drawFace, Face } from './face.ts';

type Triple = [number, number, number];

/** What the sleeper is doing, from the story. Angles in radians, lengths in metres. */
export interface Pose {
  x: number;
  y: number;
  z: number;
  /** How far the dial leans from straight up towards the foot of the bed. */
  lean: number;
  /** Turn over its own upright axis, onto its side. */
  roll: number;
  /** Tilt of its head towards a shoulder. */
  tilt: number;
  /** Metres its body swells as it breathes in. */
  breath: number;
  /** How far the knees are drawn up, from 0 to 1. */
  knees: number;
  /** Which way the knees lie, from -1 to 1. */
  sway: number;
  /** Swings the bell hammer, from -1 to 1. */
  hammer: number;
}

const paint = (r: number, g: number, b: number) => srgbToLinear(d.vec3f(r, g, b));
const TOMATO = materials.glossy(paint(0.9, 0.2, 0.13), 0.28);
const BRASS = materials.glossy(paint(0.98, 0.74, 0.3), 0.2);
const STEEL = materials.metal(paint(0.75, 0.74, 0.76), 0.3);
const SOCK = { white: paint(0.96, 0.93, 0.88), stripe: paint(0.2, 0.55, 0.52) };

/** The clock's shell: a lathe from its back over the rim to the bezel round its dial. */
const shell = meshes.parametric(
  {
    at: (u, v) => {
      'use gpu';
      const angle = u * Math.PI * 2;
      const turn = v * Math.PI;
      // A rounded rectangle in section: `c` runs out, `s` towards the dial
      const out = std.pow(std.sin(turn), 0.35);
      const up = -std.cos(turn);
      const high = std.sign(up) * std.pow(std.abs(up), 0.55);
      const radius = DISC.radius * std.min(out * 1.02, 1);
      return d.vec3f(std.cos(angle) * radius, high * DISC.half, -std.sin(angle) * radius);
    },
  },
  { cols: 64, rows: 32 },
);

/** A dome over its flat side, for the bells. */
const dome = meshes.parametric(
  {
    at: (u, v) => {
      'use gpu';
      const angle = u * Math.PI * 2;
      const turn = v * Math.PI * 0.5;
      const flare = 1 + 0.12 * std.pow(v, 8);
      return d.vec3f(
        std.cos(angle) * std.sin(turn) * flare,
        std.cos(turn) * 0.82,
        std.sin(angle) * std.sin(turn) * flare,
      );
    },
  },
  { cols: 40, rows: 16 },
);

const Sock = instances.define('Sock', {
  material: (pixel) => {
    'use gpu';
    const row = pixel.instance;
    const turned = d.vec4f(row.rotation.xyz * -1, row.rotation.w);
    const at = instances.rotate(turned, pixel.point.position - row.position) / row.scale.x;
    const soft = std.fwidth(at.y) + 0.01;
    const band = std.smoothstep(0.25 - soft, 0.25 + soft, std.abs(std.fract(at.y * 0.9) - 0.5));
    return materials.matte(std.mix(SOCK.stripe, SOCK.white, band));
  },
});

export type Sleeper = ReturnType<typeof createSleeper>;

/** Where the body's parts sit in its own frame: right, up towards twelve, and out of the dial. */
const BELL = { side: 0.21, up: 0.43, out: 0, radius: 0.165 };
const HIP = { side: 0.13, up: -0.33 };
const SHOULDER = { side: 0.33, up: 0.1 };

/**
 * The sleeper: a twin-bell alarm clock with a face for a dial, noodle limbs and striped socks. The
 * CPU poses it and gives the duvet the round cones it lies on.
 */
export function createSleeper(root: TgpuRoot, pool: MeshPool) {
  const face = root.createUniform(Face);
  const parts = {
    shell: pool.add(shell),
    dome: pool.add(dome),
    ball: pool.add(meshes.sphere({ radius: 1, segments: 32, rings: 20 })),
    rod: pool.add(meshes.cylinder({ radius: 1, height: 1, radialSegments: 20 })),
    ring: pool.add(meshes.torus({ radius: 1, tube: 0.055, ringSegments: 72, tubeSegments: 12 })),
    plate: pool.add(meshes.cylinder({ radius: 1, height: 1, radialSegments: 64 })),
    foot: pool.add(meshes.capsule({ radius: 1, height: 1.2, segments: 12 })),
  };

  const Dial = instances.define('Dial', {
    material: (pixel) => {
      'use gpu';
      const row = pixel.instance;
      const turned = d.vec4f(row.rotation.xyz * -1, row.rotation.w);
      const at = instances.rotate(turned, pixel.point.position - row.position) / row.scale.x;
      return drawFace(at.xz * d.vec2f(1, -1), face.$);
    },
  });

  const metal = instances.create(root, pool, { capacity: 24 });
  const dials = instances.create(root, pool, { kind: Dial, capacity: 1 });
  const socks = instances.create(root, pool, { kind: Sock, capacity: 2 });
  const body = metal.add(parts.shell, TOMATO);
  const bezel = metal.add(parts.ring, BRASS);
  const dial = dials.add(parts.plate, TOMATO);
  const bells = [metal.add(parts.dome, BRASS), metal.add(parts.dome, BRASS)];
  const posts = [metal.add(parts.rod, STEEL), metal.add(parts.rod, STEEL)];
  const stalk = metal.add(parts.rod, STEEL);
  const striker = metal.add(parts.ball, STEEL);
  const feet = [socks.add(parts.foot), socks.add(parts.foot)];

  const right = vec3.create();
  const up = vec3.create();
  const out = vec3.create();
  const middle = vec3.create();
  const basis = mat3.create();
  const turn = quat.create();
  const along = vec3.create();
  const Y: Triple = [0, 1, 0];

  /** World place of a point in the body's own frame. */
  const at = (side: number, high: number, near: number, into: Vec3 = vec3.create()) => {
    vec3.addScaled(middle, right, side, into);
    vec3.addScaled(into, up, high, into);
    return vec3.addScaled(into, out, near, into);
  };

  /** Turns `v` round a unit axis in place. */
  const about = (v: Vec3, axis: Vec3, angle: number) =>
    vec3.transformQuat(v, quat.fromAxisAngle(axis, angle, turn), v);

  const between = (id: (typeof posts)[number], from: Vec3, to: Vec3, radius: number) => {
    vec3.sub(to, from, along);
    const length = vec3.length(along);
    quat.rotationTo(Y, vec3.normalize(along, along), turn);
    metal.write(id, {
      position: vec3.lerp(from, to, 0.5),
      rotation: turn,
      scale: [radius, length, radius],
    });
  };

  /** Joints the limbs are drawn between, set by `pose`. */
  const joints = {
    shoulders: [vec3.create(), vec3.create()],
    hips: [vec3.create(), vec3.create()],
    knees: [vec3.create(), vec3.create()],
    ankles: [vec3.create(), vec3.create()],
    crown: vec3.create(),
    up,
    out,
    right,
  };

  const limbs = Array.from({ length: LIMBS }, () => ({
    a: d.vec4f(0, -9, 0, 0.01),
    b: d.vec4f(0, -9, 0, 0.01),
  }));
  const shape = { middle: d.vec4f(), axis: d.vec4f(), limbs };
  const limb = (k: number, a: Vec3, ra: number, b: Vec3, rb: number) => {
    limbs[k].a = d.vec4f(a[0], a[1], a[2], ra);
    limbs[k].b = d.vec4f(b[0], b[1], b[2], rb);
  };

  return {
    face,
    joints,
    /** What the duvet lies on, as `pose` left it. */
    shape,
    renderers: [metal.renderer(), dials.renderer(), socks.renderer()],

    pose(pose: Pose) {
      const { lean, roll, tilt } = pose;
      vec3.set(pose.x, pose.y, pose.z, middle);
      // The dial leans towards the foot of the bed, then the body turns over its upright axis
      vec3.set(0, Math.sin(lean), -Math.cos(lean), up);
      vec3.set(0, Math.cos(lean), Math.sin(lean), out);
      vec3.set(1, 0, 0, right);
      about(right, up, roll);
      about(out, up, roll);
      about(right, out, tilt);
      about(up, out, tilt);

      // Columns are where the mesh's x, y and z point: y out of the dial, z towards six o'clock
      const down = vec3.negate(up);
      mat3.set(
        ...(right as unknown as Triple),
        ...(out as unknown as Triple),
        ...(down as unknown as Triple),
        basis,
      );
      const facing = quat.fromMat(basis);
      const swell = 1 + pose.breath / DISC.half;
      metal.write(body, { position: middle, rotation: facing, scale: [1, swell, 1] });
      const front = DISC.half * swell;
      metal.write(bezel, {
        position: at(0, 0, front * 0.93),
        rotation: facing,
        scale: [DISC.radius * 0.9, DISC.radius * 1.4, DISC.radius * 0.9],
      });
      dials.write(dial, {
        position: at(0, 0, front * 0.985 - 0.01),
        rotation: facing,
        scale: [DISC.radius * 0.89, 0.03, DISC.radius * 0.89],
      });

      for (const [k, side] of [-1, 1].entries()) {
        const foot = at(side * BELL.side * 0.75, BELL.up * 0.72, 0);
        const seat = at(side * BELL.side, BELL.up + 0.015, 0);
        between(posts[k], foot, at(side * BELL.side * 1.12, BELL.up + 0.14, 0), 0.016);
        // Each bell leans out from the crown
        const lead = vec3.normalize(vec3.addScaled(vec3.mulScalar(up, 1), right, side * 0.42));
        quat.rotationTo(Y, lead, turn);
        metal.write(bells[k], { position: seat, rotation: turn, scale: BELL.radius });

        vec3.copy(at(side * SHOULDER.side, SHOULDER.up, 0.02), joints.shoulders[k]);
        vec3.copy(at(side * HIP.side, HIP.up, 0), joints.hips[k]);
        const hip = joints.hips[k];
        const bent = pose.knees;
        // The legs point where the sleeper faces
        const step = (from: Vec3, wide: number, ahead: number, high: number, into: Vec3) =>
          vec3.set(
            from[0] + right[0] * wide - right[2] * ahead,
            high,
            from[2] + right[2] * wide + right[0] * ahead,
            into,
          );
        step(
          hip,
          side * 0.05 + pose.sway * 0.22 * bent,
          0.4 - 0.1 * bent,
          0.1 + 0.3 * bent - Math.abs(pose.sway) * 0.1 * bent,
          joints.knees[k],
        );
        const ankle = joints.ankles[k];
        step(hip, side * 0.07 + pose.sway * 0.06, 0.78 - 0.3 * bent, 0.085, ankle);
        const toe = step(ankle, side * 0.04, 0.085, ankle[1] + 0.075, vec3.create());
        vec3.sub(toe, ankle, along);
        quat.rotationTo(Y, vec3.normalize(along, along), turn);
        socks.write(feet[k], {
          position: vec3.lerp(ankle, toe, 0.5),
          rotation: turn,
          scale: [0.074, 0.074, 0.074],
        });

        limb(k, seat, BELL.radius * 0.92, at(side * BELL.side * 1.1, BELL.up + 0.06, 0), 0.1);
        limb(2 + k, hip, 0.075, joints.knees[k], 0.07);
        limb(4 + k, joints.knees[k], 0.07, ankle, 0.075);
        limb(6 + k, ankle, 0.08, toe, 0.075);
      }

      const swing = pose.hammer * 0.07;
      between(stalk, at(0, BELL.up * 0.75, 0), at(swing, BELL.up + 0.13, 0), 0.013);
      metal.write(striker, { position: at(swing, BELL.up + 0.14, 0), scale: 0.036 });
      vec3.copy(at(0, DISC.radius * 0.94, 0.02), joints.crown);

      shape.middle = d.vec4f(middle[0], middle[1], middle[2], pose.breath);
      shape.axis = d.vec4f(out[0], out[1], out[2], 0);
      // The pillow holds the hem up
      limb(8, vec3.fromValues(-0.3, 0.02, -0.86), 0.14, vec3.fromValues(0.3, 0.02, -0.86), 0.14);
    },
  };
}
