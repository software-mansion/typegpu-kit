import { d, tgpu, type TgpuUniform } from 'typegpu';
import { describe, expect, it } from 'vitest';
import { mat4, vec3, vec4 } from 'wgpu-matrix';
import { Camera, cameras, history } from '../src/index.ts';
import { recordingRoot } from '../src/testing.ts';

const size = { width: 200, height: 100 };
type Recording = ReturnType<typeof recordingRoot>;

/** The camera's view-projection, eye and screen axes, as last written. */
function written(recording: Recording, uniform: TgpuUniform<typeof Camera>) {
  const floats = new Float32Array(
    recording.bytes(recording.root.unwrap(uniform.buffer)).slice().buffer,
  );
  return {
    viewProjection: floats.subarray(0, 16),
    position: [...floats.subarray(16, 19)],
    right: [...floats.subarray(20, 23)],
    up: [...floats.subarray(24, 27)],
  };
}

const writesTo = (recording: Recording, ...uniforms: TgpuUniform<typeof Camera>[]) => {
  const buffers = uniforms.map((each) => recording.root.unwrap(each.buffer));
  return recording.log.writes.filter((each) => buffers.includes(each.buffer)).length;
};

/** Ground that rises 3 units past x = `at`. */
const wall = (at: number) => (x: number) => (x > at ? 3 : 0);
const near = (actual: ArrayLike<number>, expected: ArrayLike<number>) =>
  Array.from(actual).forEach((value, i) => expect(value).toBeCloseTo(expected[i]!, 5));
const vector = (v: ArrayLike<number>) => d.vec3f(v[0]!, v[1]!, v[2]!);

/** The uniform as a shader reads it, so the camera's `'use gpu'` functions run on the CPU. */
function viewOf(recording: Recording, uniform: TgpuUniform<typeof Camera>) {
  const { viewProjection, position, right, up } = written(recording, uniform);
  const matrix = d.mat4x4f();
  viewProjection.forEach((value, i) => (matrix[i] = value));
  return Camera({
    viewProjection: matrix,
    position: vector(position),
    right: vector(right),
    up: vector(up),
  });
}

/** Where a point in the world lands on the screen, in normalized device coordinates. */
function screenOf(view: d.Infer<typeof Camera>, point: ArrayLike<number>) {
  const clip = vec4.transformMat4([point[0]!, point[1]!, point[2]!, 1], [...view.viewProjection]);
  return [clip[0]! / clip[3]!, clip[1]! / clip[3]!];
}

const look = mat4.lookAt([2, 3, 6], [0, 1, 0], [0, 1, 0]);
const lens = mat4.perspective(0.8, 2, 0.1, 500);

/** A slope that rises along +z, where the eye sits at yaw 0. */
const slope = (_x: number, z: number) => z * 0.5;
const from = (x: number) => mat4.translation([-x, 0, 0]);

describe('orbit camera', () => {
  it('writes at creation and on changes, keeping last frame’s view and its screen axes', () => {
    const recording = recordingRoot();
    const orbit = cameras.orbit(recording.root, {
      size,
      target: [0, 0, 0],
      distance: 10,
      pitch: 0,
    });
    const now = () => written(recording, orbit.uniform);
    const then = () => written(recording, orbit.previous).position;
    expect(writesTo(recording, orbit.uniform)).toBe(1);
    near(now().position, [0, 0, 10]);
    near(then(), now().position);
    near(now().right, [1, 0, 0]);
    near(now().up, [0, 1, 0]);
    orbit.update(1 / 60);
    expect(writesTo(recording, orbit.uniform)).toBe(1);

    // A long step reaches the goal at once, last frame's view the one before it
    const start = now().position;
    orbit.goal.yaw = Math.PI / 2;
    orbit.goal.pitch = Math.PI / 4;
    orbit.update(10);
    near(then(), start);
    near(now().right, [0, 0, -1]);
    near(now().up, [-Math.SQRT1_2, Math.SQRT1_2, 0]);
    const moved = now().position;
    orbit.update(1 / 60);
    near(then(), moved);
    const settled = writesTo(recording, orbit.uniform, orbit.previous);
    orbit.update(1 / 60);
    expect(writesTo(recording, orbit.uniform, orbit.previous)).toBe(settled);

    const resized = { width: 100, height: 100 };
    const square = cameras.orbit(recording.root, {
      size: resized,
      target: [0, 0, 0],
      distance: 10,
    });
    square.update(0);
    const before = writesTo(recording, square.uniform);
    resized.width = 300;
    square.update(0);
    expect(writesTo(recording, square.uniform)).toBe(before + 1);
  });

  it('projects its target to the middle and places the eye as eyeOf does', () => {
    const recording = recordingRoot();
    const orbit = cameras.orbit(recording.root, {
      size,
      target: [1, 2, 3],
      distance: 4,
      yaw: Math.PI / 2,
      pitch: Math.PI / 4,
    });
    const { viewProjection, position } = written(recording, orbit.uniform);
    const clip = vec4.transformMat4([1, 2, 3, 1], viewProjection);
    near([clip[0]! / clip[3]!, clip[1]! / clip[3]!], [0, 0]);
    const out = [0, 0, 0];
    expect(cameras.eyeOf(orbit.pose, out)).toBe(out);
    near(position, out);
  });

  it('keeps the point under the pointer while it pans and zooms, within its distances', () => {
    const { root } = recordingRoot();
    const orbit = cameras.orbit(root, {
      size,
      target: [1, 2, 3],
      distance: 8,
      yaw: 0.7,
      pitch: 0.4,
      fov: 1.1,
      distanceRange: [3, 20],
    });
    // The point the target's distance ahead, 40 right of and 25 above the middle of the view
    const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
    orbit.rayAt(140 / 200, 25 / 100, ray);
    const middle = { origin: [0, 0, 0], direction: [0, 0, 0] };
    orbit.rayAt(0.5, 0.5, middle);
    const along = 8 / vec3.dot(ray.direction, middle.direction);
    const point = vec3.addScaled(ray.origin, ray.direction, along);
    const at = [0, 0, 0];

    cameras.pan(orbit.goal, 10, -20, { height: 100 });
    orbit.jump();
    orbit.projectAt(point, at);
    near(at.slice(0, 2), [150 / 200, 5 / 100]);
    cameras.pan(orbit.goal, -10, 20, { height: 100 });
    orbit.jump();

    // Halfway through the easing too, and where the range ends the zoom
    for (const by of [0.5, 0.1, 100]) {
      cameras.zoom(orbit, by, { dx: 40, dy: -25, height: 100 });
      for (const dt of [0.05, 10]) {
        orbit.update(dt);
        orbit.projectAt(point, at);
        near(at.slice(0, 2), [140 / 200, 25 / 100]);
      }
    }
    expect(orbit.pose.distance).toBe(20);
  });

  it('stands at its target at distance 0, walks the way it faces, and is aimed from an eye', () => {
    const recording = recordingRoot();
    const eye = cameras.orbit(recording.root, {
      size,
      target: [1, 2, 3],
      distance: 0,
      pitch: 0,
      damping: Infinity,
    });
    const now = () => written(recording, eye.uniform);
    near(now().position, [1, 2, 3]);
    near(now().right, [1, 0, 0]);
    near(now().up, [0, 1, 0]);
    // A quarter turn to the right, then two steps ahead and one to the right
    cameras.turn(eye.goal, 100, 0, { sensitivity: Math.PI / 200 });
    cameras.walk(eye.goal, 2, 1);
    eye.update(0);
    near(now().position, [1, 2, 3]);
    eye.update(1 / 60);
    near(now().position, [3, 2, 4]);
    near(now().right, [0, 0, 1]);

    // The same view as a matrix that looks from the eye
    cameras.aim(eye.goal, [2, 3, 6], [0, 1, 0]);
    eye.goal.fov = 0.8;
    eye.update(1 / 60);
    const matrix = mat4.multiply(mat4.perspective(0.8, 2, 0.1, 500), look);
    Array.from(matrix).forEach((value, i) => expect(now().viewProjection[i]).toBeCloseTo(value, 4));
    // From straight above, where `lookAt` finds no up, it keeps the yaw
    const { yaw } = eye.goal;
    cameras.aim(eye.goal, [0, 9, 0], [0, 1, 0]);
    expect(eye.goal).toMatchObject({ yaw, pitch: Math.PI / 2, distance: 8, target: [0, 1, 0] });
  });

  it('clamps its goal to the ranges, the floor and the reach', () => {
    const { root } = recordingRoot();
    const clamped = cameras.orbit(root, {
      size,
      target: [0, 0, 0],
      distance: 10,
      pitchRange: [0, 1],
      distanceRange: [2, 20],
    });
    clamped.goal.pitch = 3;
    clamped.goal.distance = 100;
    clamped.update(0);
    expect(clamped.goal).toMatchObject({ pitch: 1, distance: 20 });

    const raised = cameras.orbit(root, {
      size,
      target: [0, 1, 0],
      distance: 10,
      pitch: -0.3,
      pitchRange: [-1, 1],
      floor: slope,
    });
    const eye = cameras.eyeOf(raised.goal, [0, 0, 0]);
    expect(eye[1]).toBeGreaterThanOrEqual(slope(eye[0]!, eye[2]!));
    expect(eye[1]).toBeCloseTo(slope(eye[0]!, eye[2]!), 2);
    expect(raised.pose.pitch).toBe(raised.goal.pitch);
    raised.goal.pitch = 0.9;
    raised.jump();
    expect(raised.goal.pitch).toBe(0.9);
    const steep = cameras.orbit(root, {
      size,
      target: [0, 0, 0],
      distance: 10,
      pitch: 0,
      pitchRange: [-1, 0.2],
      floor: () => 5,
    });
    expect(steep.goal.pitch).toBe(0.2);

    let room = 4;
    const held = cameras.orbit(root, { size, target: [0, 0, 0], distance: 10, reach: () => room });
    for (let i = 0; i < 60; i++) held.update(1 / 60);
    expect([held.pose.distance, held.goal.distance]).toEqual([4, 10]);
    room = Infinity;
    for (let i = 0; i < 120; i++) held.update(1 / 60);
    expect(held.pose.distance).toBe(10);
  });

  it('takes a new field of view and new clipping planes, writing once each', () => {
    const recording = recordingRoot();
    const orbit = cameras.orbit(recording.root, { size, target: [0, 0, 0], distance: 10 });
    const lookAt = mat4.lookAt(cameras.eyeOf(orbit.goal, [0, 0, 0]), [0, 0, 0], [0, 1, 0]);
    orbit.goal.fov = 0.4;
    orbit.update(10);
    near(
      written(recording, orbit.uniform).viewProjection,
      mat4.multiply(mat4.perspective(0.4, 2, 0.1, 500), lookAt),
    );
    const before = writesTo(recording, orbit.uniform);
    orbit.update(1 / 60);
    expect(writesTo(recording, orbit.uniform)).toBe(before);
    orbit.clip.far = 50;
    orbit.update(1 / 60);
    expect(writesTo(recording, orbit.uniform)).toBe(before + 1);
    near(
      written(recording, orbit.uniform).viewProjection,
      mat4.multiply(mat4.perspective(0.4, 2, 0.1, 50), lookAt),
    );
  });

  it.each([
    ['yaw', 0, 1, 1],
    ['yaw the short way round', 3.1, -3.1, Math.PI * 2 - 3.1],
  ])('eases %s towards its goal, settles on it, then writes nothing', (_, initial, to, goal) => {
    const recording = recordingRoot();
    const orbit = cameras.orbit(recording.root, {
      size,
      target: [0, 0, 0],
      distance: 10,
      yaw: initial,
      pitch: 0,
    });
    const yaw = () => {
      const [x, , z] = written(recording, orbit.uniform).position;
      const angle = Math.atan2(x!, z!);
      return angle < 0 ? angle + Math.PI * 2 : angle;
    };
    const start = yaw();
    orbit.goal.yaw = to;
    orbit.update(1 / 60);
    const step = yaw();
    expect((step - start) * (goal - step)).toBeGreaterThan(0);
    for (let i = 0; i < 300; i++) orbit.update(1 / 60);
    expect(yaw()).toBeCloseTo(goal, 4);
    const writes = recording.log.writes.length;
    orbit.update(1 / 60);
    expect(recording.log.writes).toHaveLength(writes);
  });

  it('jumps an orbit or flat view to the goal at once, keeping last frame’s, then writes nothing', () => {
    const recording = recordingRoot();
    const orbit = cameras.orbit(recording.root, { size, target: [0, 0, 0], distance: 10 });
    const start = written(recording, orbit.uniform).position;
    Object.assign(orbit.goal, { yaw: 2, distance: 6, fov: 1 });
    orbit.goal.target[1] = 3;
    orbit.jump();
    expect(orbit.pose).toEqual(orbit.goal);
    near(written(recording, orbit.uniform).position, cameras.eyeOf(orbit.goal, [0, 0, 0]));
    near(written(recording, orbit.previous).position, start);
    orbit.jump();
    const settled = writesTo(recording, orbit.uniform, orbit.previous);
    orbit.jump();
    expect(writesTo(recording, orbit.uniform, orbit.previous)).toBe(settled);

    const flat = cameras.flat(recording.root, { size, height: 10 });
    flat.goal.x = 4;
    flat.goal.height = 2;
    flat.jump();
    expect(flat.pose).toEqual({ x: 4, y: 0, height: 2 });
    expect(written(recording, flat.uniform).position[0]).toBe(4);
  });
});

describe('flat camera', () => {
  it('centres its goal, snapped, from creation', () => {
    const recording = recordingRoot();
    const view = cameras.flat(recording.root, { size, height: 10, center: [3.3, 1.2], snap: 0.5 });
    const { viewProjection, position, right, up } = written(recording, view.uniform);
    expect([position.slice(0, 2), right, up]).toEqual([
      [3.5, 1],
      [1, 0, 0],
      [0, 1, 0],
    ]);
    const ndc = [
      [3.5, 1],
      [3.5, 6],
      [13.5, 1],
    ].map(([x, y]) => vec4.transformMat4([x!, y!, 0, 1], viewProjection));
    near([ndc[0]![0]!, ndc[0]![1]!, ndc[1]![1]!, ndc[2]![0]!], [0, 0, 1, 1]);
  });

  it('fits a rectangle by cover or contain, refits it on resize and eases its zoom', () => {
    const { root } = recordingRoot();
    const resized = { width: 200, height: 100 };
    const rectangle = { width: 16, height: 12 };
    const cover = cameras.flat(root, { size: resized, fit: { ...rectangle, mode: 'cover' } });
    const contain = cameras.flat(root, { size: resized, fit: { ...rectangle, mode: 'contain' } });
    expect([cover.goal.height, contain.goal.height]).toEqual([8, 12]);
    cover.goal.height = 4;
    cover.update(1 / 60);
    expect(cover.pose.height).toBeGreaterThan(4);
    cover.update(10);
    expect(cover.pose.height).toBeCloseTo(4, 4);
    resized.width = 50;
    cover.update(0);
    contain.jump();
    expect([cover.pose.height, contain.pose.height]).toEqual([12, 32]);
    expect(() => cameras.flat(root, { size })).toThrow('cameras.flat: give a `height` or a `fit`.');
  });
});

describe('rays through the screen', () => {
  const ndc = [0.3, -0.6];

  it('look from an orbit camera at its target, through its projection', () => {
    const recording = recordingRoot();
    const target = [1, 2, -3] as const;
    for (const aspect of [0.5, 1, 2.4]) {
      for (const yaw of [0, 1, -2.5]) {
        for (const pitch of [-1.2, 0, 0.7]) {
          const surface = { width: 120 * aspect, height: 120 };
          const orbit = cameras.orbit(recording.root, {
            size: surface,
            target,
            distance: 7,
            yaw,
            pitch,
            fov: 0.9,
          });
          const view = viewOf(recording, orbit.uniform);
          near(cameras.forwardOf(view), vec3.normalize(vec3.sub(target, view.position)));
          const projection = mat4.perspective(0.9, aspect, 0.1, 500);
          near(cameras.lensOf(view), [projection[0]!, projection[5]!]);
          const ray = cameras.rayOf(view, d.vec2f(ndc[0]!, ndc[1]!));
          near(ray.origin, view.position);
          expect(vec3.length(ray.direction)).toBeCloseTo(1, 5);
          for (const t of [1, 4])
            near(screenOf(view, vec3.addScaled(ray.origin, ray.direction, t)), ndc);
        }
      }
    }
  });

  it('match `rayOf` in JS, project back and start where projectAt puts a point', () => {
    const recording = recordingRoot();
    const orbit = cameras.orbit(recording.root, {
      size,
      target: [1, 2, -3],
      distance: 7,
      yaw: 1,
      pitch: 0.7,
    });
    const flat = cameras.flat(recording.root, { size, height: 10, center: [3, -1] });
    const sheared = [
      mat4.frustum(-0.15, 0.25, -0.1, 0.2, 0.1, 100),
      mat4.ortho(-7, 13, -6, 4, 0.1, 100),
    ].map((projection) => {
      projection.set([-0.03, 0, 0, 0.04], 1);
      projection[8] += 0.02;
      const camera = cameras.custom(recording.root);
      camera.write(mat4.lookAt([3, 4, 5], [0, 0, 0], [0, 1, 0]), projection);
      return camera;
    });
    const origin = [0, 0, 0];
    const direction = new Float32Array(3);
    const out = [0, 0, 0];
    for (const camera of [orbit, flat, ...sheared]) {
      const view = viewOf(recording, camera.uniform);
      const ray = cameras.rayOf(view, d.vec2f(ndc[0]!, ndc[1]!));
      camera.ray(ndc[0]!, ndc[1]!, { origin, direction });
      near(origin, ray.origin);
      near(direction, ray.direction);
      near([vec3.dot(vec3.subtract(origin, view.position), cameras.forwardOf(view))], [0]);
      expect(camera.project(vec3.addScaled(origin, direction, 0.5), out)).toBe(true);
      near(out.slice(0, 2), ndc);
      expect(out[2]).toBeGreaterThan(0);
      expect(out[2]).toBeLessThan(1);
    }

    const tall = { width: 300, height: 500 };
    const point = [1.6, 2.4, -2.5];
    const at = [0, 0, 0];
    const through = { origin: [0, 0, 0], direction: [0, 0, 0] };
    for (const camera of [
      cameras.orbit(recording.root, { size: tall, target: [1, 2, -3], distance: 7 }),
      cameras.flat(recording.root, { size: tall, height: 10, center: [3, -1] }),
    ]) {
      expect(camera.aspect).toBe(0.6);
      expect(camera.projectAt(point, at)).toBe(true);
      camera.rayAt(at[0]!, at[1]!, through);
      const along = vec3.dot(vec3.subtract(point, through.origin), through.direction);
      near(vec3.addScaled(through.origin, through.direction, along), point);
    }

    // Nothing projects behind the eye, nor before the first write
    out.fill(7);
    const ahead = cameras.orbit(recording.root, { size, target: [0, 0, 0], distance: 5, pitch: 0 });
    expect(ahead.project([0, 0, 6], out)).toBe(false);
    expect(cameras.custom(recording.root).project([0, 0, 0], out)).toBe(false);
    expect(out).toEqual([7, 7, 7]);
  });

  it('meet heights ahead within their reach, and miss those level with them or behind', () => {
    const orbit = cameras.orbit(recordingRoot().root, {
      size,
      target: [1, 0, -3],
      distance: 7,
      yaw: 0.5,
      pitch: 0.7,
    });
    const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
    const out = [0, 0, 0];
    orbit.rayAt(0.5, 0.5, ray);
    near([cameras.hitHeight(ray, 0, out)!], [7]);
    near(out, [1, 0, -3]);
    near([cameras.hitHeight(ray, 1)!], [7 - 1 / Math.sin(0.7)]);
    expect(cameras.hitHeight(ray, 10, out)).toBeUndefined();
    const level = { origin: [0, 1, 0], direction: [1, 0, 0] };
    expect(cameras.hitHeight(level, 0)).toBeUndefined();
    const low = { origin: [0, 1, 0], direction: [Math.sqrt(1 - 0.005 ** 2), -0.005, 0] };
    expect(cameras.hitHeight(low, 0)).toBeCloseTo(200);
    expect(cameras.hitHeight(low, 0, undefined, { grazing: 0.01 })).toBeUndefined();

    // A height function, refined to within a 65 536th of a step
    expect(cameras.hitHeight(ray, () => 0)).toBeCloseTo(7, 4);
    expect(cameras.hitHeight(level, wall(5), out)).toBeCloseTo(5, 4);
    expect(out[1]).toBe(1);
    expect(cameras.hitHeight(level, wall(5), out, { grazing: 0.01 })).toBeUndefined();
    expect(cameras.hitHeight(level, wall(2000))).toBeUndefined();
    expect(cameras.hitHeight(level, wall(2000), undefined, { reach: 2500, step: 1 })).toBeCloseTo(
      2000,
      2,
    );
    expect(cameras.hitHeight(level, wall(9), undefined, { reach: 10, step: 8 })).toBeCloseTo(9, 4);
    expect(cameras.hitHeight(level, wall(11), undefined, { reach: 10, step: 8 })).toBeUndefined();
    expect(() => cameras.hitHeight(level, wall(5), undefined, { step: 0 })).toThrow(RangeError);
    for (const reach of [0, -1, NaN]) {
      expect(cameras.hitHeight(level, wall(5), undefined, { reach })).toBeUndefined();
    }
    expect(() => cameras.hitHeight(level, wall(5), undefined, { reach: Infinity })).toThrow(
      'Set `step` explicitly when `reach` is infinite.',
    );
    expect(
      cameras.hitHeight(level, wall(2000), undefined, { reach: Infinity, step: 1 }),
    ).toBeCloseTo(2000, 2);
    // Ground met exactly at the reach is a hit, and just beyond it a miss
    const down = { origin: [0, 2, 0], direction: [0, -1, 0] };
    expect(cameras.hitHeight(down, () => 0, undefined, { reach: 2 })).toBe(2);
    expect(cameras.hitHeight(down, () => 0, undefined, { reach: 1.999 })).toBeUndefined();
  });
});

describe('camera functions on the CPU', () => {
  it('see spheres within each plane of a perspective view and over a flat one', () => {
    const recording = recordingRoot();
    // The eye at +z 10, half a view 4.23 high and 8.46 wide at the origin
    const orbit = cameras.orbit(recording.root, {
      size,
      target: [0, 0, 0],
      distance: 10,
      pitch: 0,
      near: 0.5,
      far: 50,
    });
    const flat = cameras.flat(recording.root, { size, height: 10, center: [3, -1] });
    const seen = viewOf(recording, orbit.uniform);
    const above = viewOf(recording, flat.uniform);
    const sees = (view: d.Infer<typeof Camera>, center: number[], radius: number) =>
      cameras.sees(view, vector(center), radius);

    expect(sees(seen, [0, 0, 0], 0.1)).toBe(true);
    expect(sees(seen, [0, 0, 12], 1)).toBe(false);
    expect(sees(above, [3, -1, 0], 0.1)).toBe(true);
    // Past the right, top, near and far planes; then past the flat view's 20 by 10 rectangle
    for (const [view, center, out] of [
      [seen, [9.5, 0, 0], 0.8],
      [seen, [0, 5, 0], 0.71],
      [seen, [0, 0, 9.8], 0.3],
      [seen, [0, 0, -41], 1],
      [above, [14, 0, 0], 1],
      [above, [0, -7, 0], 1],
    ] as const) {
      expect(sees(view, [...center], out - 0.05)).toBe(false);
      expect(sees(view, [...center], out + 0.05)).toBe(true);
    }

    // The way back points at the eye, or against a flat camera's direction
    near(cameras.towards(seen, vector([6, 0, 2])), [-0.6, 0, 0.8]);
    for (const point of [
      [3, -1, 0],
      [20, 5, -4],
    ])
      near(cameras.towards(above, vector(point)), [0, 0, 1]);
  });

  it('gives the distance along the view to a point from its depth, perspective and flat', () => {
    const recording = recordingRoot();
    const orbit = cameras.orbit(recording.root, {
      size,
      target: [1, 2, -3],
      distance: 7,
      yaw: 1,
      pitch: 0.7,
    });
    const flat = cameras.flat(recording.root, { size, height: 10, center: [3, -1] });
    for (const camera of [orbit, flat]) {
      const view = viewOf(recording, camera.uniform);
      const forward = cameras.forwardOf(view);
      for (const [ahead, across] of [
        [0.5, 0],
        [3, 1.5],
        [6, -2],
      ] as const) {
        const point = vec3.add(
          vec3.addScaled(view.position, forward, ahead),
          vec3.scale(view.right, across),
        );
        const clip = vec4.transformMat4([...point, 1], [...view.viewProjection]);
        expect(cameras.distanceOf(view, clip[2]! / clip[3]!)).toBeCloseTo(ahead, 3);
      }
    }
  });
});

describe('custom and layered cameras', () => {
  it('write the eye and screen axes from a view matrix as the orbit camera does', () => {
    const recording = recordingRoot();
    const orbit = cameras.orbit(recording.root, {
      size,
      target: [1, 2, -3],
      distance: 6,
      yaw: 0.7,
      pitch: 0.4,
    });
    const custom = cameras.custom(recording.root);
    const eye = [
      1 + 6 * Math.cos(0.4) * Math.sin(0.7),
      2 + 6 * Math.sin(0.4),
      -3 + 6 * Math.cos(0.4) * Math.cos(0.7),
    ];
    custom.write(mat4.lookAt(eye, [1, 2, -3], [0, 1, 0]), mat4.perspective(0.8, 2, 0.1, 500));
    const fromOrbit = written(recording, orbit.uniform);
    const fromCustom = written(recording, custom.uniform);
    near(fromCustom.position, eye);
    for (const key of ['position', 'right', 'up', 'viewProjection'] as const)
      near(fromCustom[key], fromOrbit[key]);

    // Last frame's view fills at the first write and follows a write behind
    const moving = cameras.custom(recording.root);
    const then = () => written(recording, moving.previous).position;
    moving.write(from(1), mat4.identity());
    near(then(), [1, 0, 0]);
    moving.write(from(2), mat4.identity());
    near(then(), [1, 0, 0]);
    moving.write(from(2), mat4.identity());
    near(then(), [2, 0, 0]);
    const writes = recording.log.writes.length;
    moving.write(from(2), mat4.identity());
    expect(recording.log.writes.length).toBe(writes);
  });

  it('throw for a view that mirrors the world, and take it with the image mirrored too', () => {
    const recording = recordingRoot();
    const custom = cameras.custom(recording.root);
    // A view of the world reflected in the ground, y = 0
    const mirrored = mat4.multiply(look, mat4.scaling([1, -1, 1]));
    expect(() => custom.write(mirrored, lens)).toThrow('mirrors the world');
    expect(() => cameras.layered(recording.root, 1).write(0, mirrored, lens)).toThrow(
      'mirrors the world',
    );
    custom.write(mat4.multiply(mat4.scaling([-1, 1, 1]), mirrored), lens);
    const view = viewOf(recording, custom.uniform);
    near(view.position, [2, -3, 6]);
    near(cameras.forwardOf(view), vec3.normalize([-2, 2, -6]));
    const ray = cameras.rayOf(view, d.vec2f(0.3, -0.6));
    near(screenOf(view, vec3.add(ray.origin, ray.direction)), [0.3, -0.6]);
  });

  it('write the view of one layer where it sits, only when it changes, into one uniform array', async () => {
    const recording = recordingRoot();
    const views = cameras.layered(recording.root, 3);
    const gpu = recording.root.unwrap(views.uniform.buffer);
    const stride = 112;
    const custom = cameras.custom(recording.root);
    custom.write(look, lens);
    const writes = recording.log.writes.length;
    views.write(1, look, lens);
    expect(recording.log.writes.slice(writes)).toEqual([
      { buffer: gpu, offset: stride, size: stride },
    ]);
    views.write(1, look, lens);
    expect(recording.log.writes).toHaveLength(writes + 1);
    const all = new Float32Array(recording.bytes(gpu).slice().buffer);
    const own = written(recording, custom.uniform);
    near(all.subarray(stride / 4, stride / 4 + 16), own.viewProjection);
    near(all.subarray(stride / 4 + 16, stride / 4 + 19), own.position);
    expect(all.subarray(0, stride / 4).every((value) => value === 0)).toBe(true);
    expect(() => views.write(3, look, lens)).toThrow(RangeError);
    expect(() => cameras.layered(recording.root, 0)).toThrow(RangeError);

    const vertex = tgpu.vertexFn({ out: { position: d.builtin.position } })(() => {
      'use gpu';
      return { position: cameras.current.$.viewProjection * d.vec4f(1) };
    });
    const fragment = tgpu.fragmentFn({ out: d.vec4f })(() => {
      'use gpu';
      return d.vec4f(1);
    });
    await recording.root
      .pipe(views.inject())
      .createRenderPipeline({ vertex, fragment, targets: { format: 'rgba8unorm' } })
      .initAsync();
    expect(recording.log.shaders.at(-1)).toMatch(/var<uniform> \w+: array<Camera, 3>/);
  });
});

const clipOf = () => {
  'use gpu';
  return cameras.current.$.viewProjection * d.vec4f(cameras.current.$.position, 1);
};
const clipBefore = history.previously(clipOf);
const project = (point: d.v3f) => {
  'use gpu';
  return d.vec4f(point, 7.25);
};

describe('camera accessor', () => {
  it('selects the previous hook for both explicit and temporal reads', () => {
    const { root } = recordingRoot();
    const camera = cameras.custom(root);
    const current = () => {
      'use gpu';
      return Camera(camera.uniform.$);
    };
    const previous = () => {
      'use gpu';
      return Camera(camera.previous.$);
    };
    const out = root.createMutable(d.vec4f);
    const compute = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      out.$ = clipOf() + clipBefore() + d.vec4f(cameras.previous.$.position, cameras.farDepth());
    });
    const uniforms = (view: cameras.View) =>
      tgpu
        .resolve([root.pipe(view.inject()).createComputePipeline({ compute })])
        .match(/var<uniform>/g);
    const still = cameras.define({ current });
    expect([still.reversed, uniforms(still)?.length]).toEqual([false, 1]);
    const moving = cameras.define({ current, previous, reversed: true });
    expect([moving.reversed, uniforms(moving)?.length]).toEqual([true, 2]);

    const orbit = cameras.orbit(root, { size, target: [0, 0, 0], distance: 1 });
    const toClipBefore = history.previously(cameras.toClip);
    const vertex = tgpu.vertexFn({ out: { position: d.builtin.position } })(() => {
      'use gpu';
      const point = d.vec3f(1, 2, 3);
      return { position: cameras.toClip(point) - toClipBefore(point) };
    });
    const fragment = tgpu.fragmentFn({ out: d.vec4f })(() => {
      'use gpu';
      return d.vec4f(1);
    });
    const targets = { format: 'rgba8unorm' } as const;
    const wgsl = tgpu.resolve([
      root.pipe(orbit.inject()).createRenderPipeline({ vertex, fragment, targets }),
    ]);
    expect(wgsl.match(/var<uniform>/g)).toHaveLength(2);
    expect(wgsl.match(/\.viewProjection \* vec4f\(point, 1f\)/g)).toHaveLength(2);
    expect(() => root.createRenderPipeline({ vertex, fragment, targets }).initSync()).toThrow(
      'The pipeline is missing a fill for `cameras.current`. Pass `camera: view` to `passes.create`',
    );
  });

  it('resets projection and depth convention to the innermost camera injected', () => {
    const { root } = recordingRoot();
    const camera = cameras.custom(root);
    const outer = cameras.define({
      current: () => {
        'use gpu';
        return Camera(camera.uniform.$);
      },
      project,
      reversed: false,
    });
    const out = root.createMutable(d.vec4f);
    const compute = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      out.$ = cameras.toClip(d.vec3f(1)) * cameras.nearerDepth()(cameras.current.$.position.z, 0.5);
    });
    const cfg = root.pipe(outer.inject());
    expect(tgpu.resolve([cfg.createComputePipeline({ compute })])).toContain('7.25');
    for (const [view, reversed] of [
      [camera, false],
      [cameras.layered(root, 1), false],
      [cameras.layered(root, 3, { reversed: true }), true],
      [cameras.flat(root, { size, height: 2, reversed: true }), true],
      [cameras.orbit(root, { size, target: [0, 0, 0], distance: 1, reversed: true }), true],
    ] as const) {
      expect(view.reversed).toBe(reversed);
      const inner = cfg.pipe(view.inject());
      const wgsl = tgpu.resolve([inner.createComputePipeline({ compute })]);
      expect(wgsl).toContain('.viewProjection *');
      expect(wgsl).toContain(reversed ? 'max(' : 'min(');
      const override = tgpu.resolve([
        inner.with(cameras.project, project).createComputePipeline({ compute }),
      ]);
      expect(override).toContain('7.25');
    }
  });
});
