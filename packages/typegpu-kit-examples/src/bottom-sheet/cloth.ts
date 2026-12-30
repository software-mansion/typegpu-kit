// The bed sheet: a grid of points solved with extended position-based dynamics (XPBD) in small
// substeps, held by its threads, pushed by the body and the scenery, and parted from itself

import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { createPoints, drawnAt, eachPoint, EMPTY, kernel, materialOf } from './grid.ts';
import { createLayers } from './layers.ts';
import { FACE, HEAD, HOUSE, POINTS, SIDE } from './layout.ts';
import { Cone, CONES, overHouse, Scenery, sceneryAt, slopeAt } from './solids.ts';
import { createSurface } from './surface.ts';
import { createThreads } from './threads.ts';

const ROOF = HOUSE.roof[0];

/** Seconds per fixed step, the substeps of each, and the most steps a frame runs. */
export const STEP = 1 / 120;
const SUBSTEPS = 8;
export const MOST_STEPS = 4;
const DT = STEP / SUBSTEPS;

const GRAVITY = 24;
/** Share of the speed across the cloth that the air takes, per second, and along it. */
const AIR = { across: 5, along: 0.25 };
/** The fastest a point moves, in units a second, so a wild drag stays inside what cones catch. */
const FASTEST = 60;
/** How far the cloth keeps from what it touches. */
const SKIN = 0.03;
/** Grip on the scenery: the share of the depth pushed that slides back. */
const GRIP = 0.5;
/** How far out of the phone the house ends, and how fast a sheet called back slides there. */
const CLEAR = 2.22;
const SLIDE = 0.005;
/** Radius of the U the fold hangs in, and half the length of cloth round it. */
const FOLD = { radius: 0.075, half: 0.125 };
/** The farthest a loose fold pulls a point in a substep. */
const GATHERS = 0.008;
/** Material radius that sticks to the top of the head, and that a finger pinches. */
const CAP = { face: 1.85, back: 1.3 };
/** The angle from the top of the head past which the sheet hangs straight down. */
const BROW = 1.4;
const PINCH = 0.34;
/** How near a ray must pass to a point for a finger to take hold of it. */
const REACH = 0.2;
/** Steps of depth a picked point is told apart by, per unit. */
const DEPTH_STEPS = 1000;

/** What holds and pushes the sheet at one instant. Strengths run from 0 for none to 1. */
export const Pose = d.struct({
  cones: d.arrayOf(Cone, CONES),
  /** Top of the head, and how strongly the sheet sticks to it. */
  crown: d.vec4f,
  /** The way to the body's right as we see it, and how far it turned in the step, in radians. */
  right: d.vec4f,
  /** Where the middle of the fold hangs, and how strongly. */
  rail: d.vec4f,
  /** How far the fold's ends lag below its middle, the material row it hangs by, how firmly the
   * back is tucked behind, or below 0 when it lies on the roof's ridge and only its middle holds,
   * and its width as a share of the sheet's. */
  fold: d.vec4f,
  /** The finger, and how strongly it pulls. */
  hold: d.vec4f,
  /** The air's own speed, and the body's grip on the cloth. */
  wind: d.vec4f,
});
export type PoseInput = d.InferInput<typeof Pose>;

const Substep = d.struct({ step: d.u32, start: d.f32, end: d.f32 });
const Ray = d.struct({ origin: d.vec3f, direction: d.vec3f });

const At = tgpu.bindGroupLayout({ sub: { uniform: Substep } }).$name('substep');

export interface ClothOptions {
  readonly place: d.InferInput<typeof Scenery>;
  /** How stiff the cotton is to bend, from 0 for silk to 1 for starch. */
  readonly starch: number;
}

/** Simulates the sheet. Step it with the poses of the frame's steps, then read `position`. */
export function createCloth(root: TgpuRoot, options: ClothOptions) {
  const at = createPoints(root, 'sheet position');
  const before = createPoints(root, 'sheet before');
  const speed = createPoints(root, 'sheet speed');
  const threads = createThreads(root, at, options.starch);
  const layers = createLayers(root, at, speed);
  const surface = createSurface(root, at);
  const facing = surface.normal.as('mutable');

  const poses = root.createUniform(d.arrayOf(Pose, MOST_STEPS + 1));
  const place = root.createUniform(Scenery, options.place);
  const ray = root.createUniform(Ray);
  const nearest = root.createMutable(d.atomic(d.u32), EMPTY);
  /** Material place the finger holds, and 1 while it holds one. */
  const held = root.createMutable(d.vec4f);

  /** Lays the sheet over its fold, hanging still. */
  const lay = eachPoint(({ gid }) => {
    'use gpu';
    if (gid.x >= POINTS) return;
    const m = materialOf(gid.x);
    const rail = poses.$[0].rail;
    const ripple = std.sin(m.x * 5.3) * 0.05 + std.sin(m.x * 11.7 + 1) * 0.02;
    const side = std.select(d.f32(1), d.f32(-1), m.y > 0);
    const p = d.vec3f(
      m.x * 0.965,
      rail.y - std.abs(m.y),
      rail.z + side * FOLD.radius + ripple * std.saturate(std.abs(m.y) * 2),
    );
    at.$[gid.x] = d.vec4f(p, 1);
    before.$[gid.x] = d.vec4f(p, 1);
    speed.$[gid.x] = d.vec4f();
    facing.$[drawnAt(gid.x)] = d.vec4f(0, 0, side, 0);
  });

  /** Moves every point by its speed, then pulls those that something holds towards it. */
  const predict = eachPoint(({ gid }) => {
    'use gpu';
    if (gid.x >= POINTS) return;
    const step = At.$.sub.step;
    const t = At.$.sub.end;
    const m = materialOf(gid.x);
    const old = poses.$[step];
    const now = poses.$[step + 1];
    const p = at.$[gid.x].xyz;
    let v = speed.$[gid.x].xyz;

    const fold = std.mix(old.fold, now.fold, t);
    const wind = std.mix(old.wind.xyz, now.wind.xyz, t);
    const n = facing.$[drawnAt(gid.x)].xyz;
    const slip = v - wind;
    const across = n * std.dot(n, slip);
    v -= across * (AIR.across * DT) + (slip - across) * (AIR.along * DT);
    // Tucks the back behind the front
    const tucked = std.select(d.f32(0.35), d.f32(-1), m.y > fold.y);
    v += d.vec3f(0, -GRAVITY, tucked * std.max(fold.z, 0)) * DT;
    const fast = std.length(v);
    v *= std.min(1, FASTEST / std.max(fast, 1e-3));

    before.$[gid.x] = d.vec4f(p, 1);
    let next = p + v * DT;

    const rail = std.mix(old.rail, now.rail, t);
    const over = m.y - fold.y;
    if (rail.w > 0 && std.abs(over) < FOLD.half) {
      const turn = over / FOLD.radius;
      const lag = std.smoothstep(0.05, 1, std.abs(m.x) / SIDE) * fold.x;
      const target = d.vec3f(
        rail.x + m.x * fold.w,
        rail.y - lag - FOLD.radius * (1 - std.cos(turn)),
        rail.z - FOLD.radius * std.sin(turn) - lag * 0.15,
      );
      // Over a roof only the middle is held, and the rest falls round it
      const middle = std.smoothstep(ROOF, ROOF * 0.7, std.abs(m.x));
      const grip = std.select(d.f32(1), middle, fold.z < 0);
      // It gathers a fallen sheet at a walk, and only then holds it firmly
      let pull = (target - next) * (rail.w * rail.w * 0.5 * grip);
      pull *= std.min(1, (GATHERS + rail.w ** 6) / std.max(std.length(pull), 1e-5));
      next += pull;
    }

    const crown = std.mix(old.crown, now.crown, t);
    const cap = m - d.vec2f(0, FACE.crown);
    const out = std.length(cap);
    const reach = std.mix(CAP.face, CAP.back, std.saturate(cap.y / HEAD + 0.5));
    if (crown.w > 0 && out < reach) {
      // Laid over the head like a cap, so that the face keeps its place on the front
      const right = std.normalize(std.mix(old.right.xyz, now.right.xyz, t));
      const back = d.vec3f(right.z, 0, -right.x);
      const angle = std.min(out / HEAD, BROW);
      const hanging = std.max(out - BROW * HEAD, 0);
      const toward = (right * cap.x + back * cap.y) / std.max(out, 1e-4);
      const target =
        crown.xyz +
        (toward * std.sin(angle) + d.vec3f(0, std.cos(angle) - 1, 0)) * (HEAD + SKIN) -
        d.vec3f(0, hanging, 0);
      const grip = crown.w * (1 - std.smoothstep(0.3, 1, out / reach));
      // It slides round the head, never through it
      let pull = target - next;
      const outward = std.normalize(next - crown.xyz + d.vec3f(0, HEAD + SKIN, 0));
      pull -= outward * std.min(std.dot(pull, outward), 0);
      pull *= std.min(1, 0.4 / std.max(std.length(pull), 1e-4));
      next += pull * (grip * 0.05);
    }

    const hold = std.mix(old.hold, now.hold, t);
    const pinch = held.$;
    const off = std.distance(m, pinch.xy);
    if (hold.w * pinch.w > 0 && off < PINCH) {
      const grip = std.smoothstep(PINCH, 0.08, off) * hold.w;
      next += (hold.xyz - next) * (grip * 0.16);
    }

    at.$[gid.x] = d.vec4f(next, 1);
  });

  /** Pushes points out of the body and the scenery with friction, and takes their new speed. */
  const settle = eachPoint(({ gid }) => {
    'use gpu';
    if (gid.x >= POINTS) return;
    const step = At.$.sub.step;
    const to = At.$.sub.end;
    const share = to - At.$.sub.start;
    const start = before.$[gid.x].xyz;
    let p = at.$[gid.x].xyz;

    for (let k = 0; k < CONES; k++) {
      const old = poses.$[step].cones[k];
      const now = poses.$[step + 1].cones[k];
      const spin = poses.$[step + 1].right.w;
      const grip = poses.$[step + 1].wind.w;
      const a = std.mix(old.a, now.a, to);
      const b = std.mix(old.b, now.b, to);
      if (a.w <= 0.01) continue;
      const axis = b.xyz - a.xyz;
      const s = std.saturate(std.dot(p - a.xyz, axis) / std.max(std.dot(axis, axis), 1e-6));
      const heart = a.xyz + axis * s;
      const out = p - heart;
      const distance = std.length(out);
      const depth = std.mix(a.w, b.w, s) + SKIN - distance;
      if (depth <= 0) continue;
      const n = out / std.max(distance, 1e-4);
      p += n * depth;
      // The skin moves with the body, and drags the cloth along
      const moved =
        std.mix(now.a.xyz - old.a.xyz, now.b.xyz - old.b.xyz, s) * share +
        std.cross(d.vec3f(0, spin, 0), out) * share;
      const slid = p - start - moved;
      const sideways = slid - n * std.dot(slid, n);
      const far = std.max(std.length(sideways), 1e-6);
      p -= sideways * std.min(1, (grip * (depth + 0.03 * far)) / far);
    }

    // A sheet called back to its fold slides off the front of the house, never round it
    const housed = poses.$[step + 1].fold.z <= 0;
    let carried = d.f32(0);
    if (!housed && p.z < CLEAR && overHouse(p, place.$)) carried = std.min(CLEAR - p.z, SLIDE);
    p.z += carried;
    const depth = SKIN - sceneryAt(p, place.$, housed);
    if (depth > 0) {
      const n = slopeAt(p, place.$, housed);
      p += n * std.min(depth, 0.12);
      const slid = p - start;
      const sideways = slid - n * std.dot(slid, n);
      const far = std.max(std.length(sideways), 1e-6);
      p -= sideways * std.min(1, (GRIP * depth) / far + 0.01);
    }

    at.$[gid.x] = d.vec4f(p, 1);
    speed.$[gid.x] = d.vec4f((p - start - d.vec3f(0, 0, carried)) / DT, 0);
  });

  /** Finds the point nearest the eye that a finger's ray passes. */
  const feel = eachPoint(({ gid }) => {
    'use gpu';
    if (gid.x >= POINTS) return;
    const from = at.$[gid.x].xyz - ray.$.origin;
    const depth = std.dot(from, ray.$.direction);
    if (depth <= 0 || std.length(from - ray.$.direction * depth) > REACH) return;
    std.atomicMin(nearest.$, (d.u32(depth * DEPTH_STEPS) << 15) | gid.x);
  });
  const take = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const found = std.atomicExchange(nearest.$, EMPTY);
    held.$ = d.vec4f(
      materialOf(found & 0x7fff),
      0,
      std.select(d.f32(1), d.f32(0), found === EMPTY),
    );
  });

  const hang = kernel(root, lay);
  const move = kernel(root, predict);
  const push = kernel(root, settle);
  const point = kernel(root, feel);
  const hold = kernel(root, take, 1);

  const substeps = Array.from({ length: MOST_STEPS * SUBSTEPS }, (_, i) =>
    root.createBindGroup(At, {
      sub: root.createUniform(Substep, {
        step: Math.floor(i / SUBSTEPS),
        start: (i % SUBSTEPS) / SUBSTEPS,
        end: ((i % SUBSTEPS) + 1) / SUBSTEPS,
      }),
    }),
  );

  return {
    /** The drawn grid's points, and their normals with how deep in a fold each lies. */
    position: surface.position,
    normal: surface.normal,
    /** The scenery the sheet touches. */
    place,
    setStarch: threads.setStarch,

    /** Lays the sheet over the fold of `pose`, hanging still. */
    lay(pass: TgpuComputePass, pose: PoseInput) {
      poses.patch({ 0: pose });
      hang(pass);
      surface.record(pass);
    },

    /** Lets a finger take hold where a ray meets the sheet, if it does. */
    grab(pass: TgpuComputePass, origin: ArrayLike<number>, direction: ArrayLike<number>) {
      ray.write({
        origin: [origin[0], origin[1], origin[2]],
        direction: [direction[0], direction[1], direction[2]],
      });
      point(pass);
      hold(pass);
    },

    /** Runs a step between each pose and the next, then draws the surface through the points. */
    step(pass: TgpuComputePass, between: readonly PoseInput[]) {
      poses.write([...between, ...Array(MOST_STEPS + 1 - between.length).fill(between.at(-1))]);
      for (let i = 0; i < (between.length - 1) * SUBSTEPS; i++) {
        pass.setBindGroup(At, substeps[i]);
        move(pass);
        threads.record(pass);
        push(pass);
        if (i % SUBSTEPS === SUBSTEPS - 1) layers.record(pass);
      }
      surface.record(pass);
    },
  };
}

export type Cloth = ReturnType<typeof createCloth>;
