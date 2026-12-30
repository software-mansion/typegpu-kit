import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import {
  Air,
  AROUND,
  CLOTH,
  CORD,
  FLAT,
  NEAR,
  PARTICLES,
  RINGS,
  STEP,
  SUBSTEPS,
  type Fleet,
} from './canopy.ts';
import { areaOf } from './cloth.ts';
import { pushedOut } from './ground.ts';

const WORKGROUP = 64;
const DT = STEP / SUBSTEPS;
const GRAIN = CLOTH / PARTICLES;
/** Particles half way round. */
const HALF = AROUND / 2;
/** Speed limit of a particle, which no drag of the pointer passes. */
const FASTEST = 45;
/** Speed the vent leaves the pack with. */
const PILOT = 5;
/** Seconds a canopy takes to fold away. */
const STOWING = 0.7;
/** How far a held canopy gathers round the pointer, in particles. */
const FISTFUL = 5;
/** Height above which only the window is there to touch. */
const GLASS = 20;
/** Fastest air that a canopy catches; what comes faster spills round it. */
const SPILL = 9;

/** The speed of the air at a point: the wind, its slow swells, and the pointer's gust. */
export const windAt = (air: d.Infer<typeof Air>, p: d.v3f) => {
  'use gpu';
  const t = air.time;
  const swell = d.vec3f(
    std.sin(p.y * 0.31 + t * 0.9 + p.z * 0.17) + std.sin(p.x * 0.23 - t * 0.57),
    0.5 * std.sin(p.x * 0.37 + t * 0.73 + p.z * 0.29),
    std.sin(p.x * 0.19 + t * 0.66) + std.sin(p.y * 0.27 - t * 0.81),
  );
  const toward = p - air.start;
  const off = toward - air.along * std.dot(toward, air.along);
  const near = std.exp(-std.dot(off, off) / (air.reach * air.reach));
  return air.wind + swell * (0.22 + 0.1 * std.length(air.wind)) + air.gust * near;
};

/** Blows the canopies, moves them, and keeps them out of the ground and each other. */
export function createAir(root: TgpuRoot, fleet: Fleet) {
  const { points, live, orders, bodies, air, hand, grip, before, speeds } = fleet;
  const position = points.as('mutable');
  const seen = points.as('readonly');
  const lived = live.as('readonly');
  const order = orders.as('readonly');
  const body = bodies.as('readonly');

  const at = (base: number, u: number, r: number) => {
    'use gpu';
    return seen.$[base + r * AROUND + ((u + AROUND) % AROUND)].xyz;
  };

  /** The outward normal of a canopy at a particle, from its neighbours. */
  const normalOf = (base: number, u: number, r: number) => {
    'use gpu';
    const round = at(base, u + 1, r) - at(base, u + AROUND - 1, r);
    const up = std.select(r - 1, d.u32(0), r === 0);
    const down = at(base, u, std.min(r + 1, d.u32(RINGS - 1))) - at(base, u, up);
    const n = std.cross(down, round);
    return n / std.max(std.length(n), 1e-6);
  };

  /** Air presses a canopy from inside, by how full it is, and drags on nylon it meets square. */
  const blow = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const slot = std.intdiv(gid.x, d.u32(PARTICLES));
    if (slot >= air.$.count) return;
    const file = lived.$[slot];
    const k = gid.x % PARTICLES;
    const u = k % AROUND;
    const r = std.intdiv(k, d.u32(AROUND));
    const base = file * PARTICLES;
    const p = d.vec3f(seen.$[base + k].xyz);

    // What the last substep's constraints left is the speed
    let v = (p - before.$[base + k].xyz) / DT;
    if (speeds.$[base + k].w < 0.5) {
      // Fresh out of the pack, thrown up vent first
      v = body.$[file].drift + d.vec3f(0, PILOT * (1 - (0.8 * d.f32(r)) / RINGS), 0);
    }
    const n = normalOf(base, u, r);
    const steer = d.vec3f(body.$[file].steer);
    const square = areaOf(d.f32(r)) / GRAIN;
    const relative = windAt(air.$, p) + steer - v;
    const into = std.dot(relative, n);

    // Pressure of the air caught inside, which the vent bleeds near the top
    const rising = std.clamp(std.dot(steer - body.$[file].drift, body.$[file].axis), 0, SPILL);
    const fill = body.$[file].fill;
    const bled = std.smoothstep(-0.02, 0.12, d.f32(r) / RINGS);
    const caught = 0.5 * air.$.density * 1.25 * rising * std.max(rising, 1.2) * fill * bled;
    // Drag may not turn the particle round within one substep
    // Over a file that lies on the ground it settles
    const thin = std.select(d.f32(1), 0.35, body.$[file].landed > 0);
    const drag = std.min(thin * 0.5 * air.$.density * 1.1 * std.abs(into) * square * DT, 0.4) / DT;
    v += (n * (caught * square + into * drag) - d.vec3f(0, air.$.gravity, 0)) * DT;
    // Once the cords are out, air rams into a mouth that is not yet wide and drives its folds apart
    const axis = body.$[file].axis;
    const out = p - body.$[file].centre;
    const wayOut = out - axis * std.dot(out, axis);
    const cords =
      std.length(body.$[file].centre - body.$[file].at[0]) / (CORD * std.sqrt(order.$[file].size));
    const wide = body.$[file].radius / (FLAT * 0.66 * order.$[file].size);
    const ram =
      0.5 *
      air.$.density *
      rising *
      rising *
      std.saturate(1.05 - wide) *
      4.5 *
      std.smoothstep(0.7, 0.95, cords);
    v +=
      (wayOut / std.max(std.length(wayOut), 0.05)) *
      (ram * square * std.saturate((d.f32(r) / RINGS) * 2 - 0.4) * DT);
    // Air rubs along the nylon, most while it streams folded behind its file
    const along = relative - n * into;
    const rub = 0.12 + (1 - fill) * (1 - fill) * 1.1 * std.length(along);
    v += along * std.min(rub * DT, 0.4);
    const speed = std.length(v);
    v *= std.min(1, FASTEST / std.max(speed, 1e-4));
    speeds.$[base + k] = d.vec4f(v, 1);
  });
  const blowing = root.createComputePipeline({ compute: blow });

  /** Where a folded canopy's particle lies in its pack, on the back of its file. */
  const packed = (file: number, u: number, r: number) => {
    'use gpu';
    const a = body.$[file].at[0];
    const b = body.$[file].at[1];
    const right = std.normalize(b - a);
    const up = std.normalize((a + b) * 0.5 - body.$[file].at[2]);
    const back = std.cross(right, up) * -1;
    const angle = (d.f32(u) / AROUND) * Math.PI * 2;
    const s = d.f32(r) / RINGS;
    // The pack goes flat once it is on the page
    const wide =
      (0.06 + 0.16 * s) *
      (1 -
        std.smoothstep(0.5, 1, body.$[file].stowed / STOWING) * std.step(body.$[file].stowed, 8));
    return (
      (a + b) * 0.5 +
      up * (0.34 - 0.3 * s) +
      back * (0.1 + 0.1 * std.sin(angle * 5) * s) +
      right * std.cos(angle) * wide +
      back * std.sin(angle) * wide * 0.5
    );
  };

  const drift = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const slot = std.intdiv(gid.x, d.u32(PARTICLES));
    if (slot >= air.$.count) return;
    const file = lived.$[slot];
    const k = gid.x % PARTICLES;
    const u = k % AROUND;
    const r = std.intdiv(k, d.u32(AROUND));
    const i = file * PARTICLES + k;
    const p = d.vec3f(position.$[i].xyz);

    if (order.$[file].open === 0) {
      // Folded away: drawn in fast when it was out, and carried in the pack
      const home = packed(file, u, r);
      const gone = body.$[file].stowed / STOWING;
      const close = std.min(0.02 + 2.5 * gone * gone, 1);
      position.$[i] = d.vec4f(std.mix(p, home, close), 0);
      before.$[i] = d.vec4f(position.$[i]);
      speeds.$[i] = d.vec4f(0);
      return;
    }

    let next = p + speeds.$[i].xyz * DT;

    // Another canopy near this one is a soft ball
    for (let n = 0; n < NEAR; n++) {
      const other = body.$[file].near[n];
      if (other < 0) continue;
      const apart = next - body.$[other].centre;
      const reach = body.$[other].radius * 0.95;
      const length = std.length(apart);
      if (length < reach && length > 0.01) {
        // Pushed off it, and dragged along by it, so two that meet wrap and fall together
        next += (apart / length) * (reach - length) * 0.12;
        next += (body.$[other].drift * DT - (next - p)) * 0.05;
      }
      const card = next - (body.$[other].at[0] + body.$[other].at[1] + body.$[other].at[2]) / 3;
      const near = std.length(card);
      if (near < 0.95 && near > 0.01) next += (card / near) * (0.95 - near) * 0.5;
    }

    // Nylon that lies on something stays where it lies
    const clear = pushedOut(next, 0.05);
    const pressed = std.length(clear - next);
    if (pressed > 0) {
      // Glass is slippery
      const rough = std.select(d.f32(1), 0.04, next.y > GLASS);
      const slide = std.saturate(
        1 - (rough * (pressed * 1.5 + 0.004)) / std.max(std.length(clear - p), 1e-5),
      );
      next = p + (clear - p) * slide;
      next.y = std.max(next.y, clear.y);
    }

    const held = hand.$;
    if (held.file === d.i32(file) && held.cloth === 1 && grip.$.grab === held.grab) {
      const taken = d.u32(std.max(grip.$.particle, 0));
      const turn = d.i32((u + AROUND + HALF - (taken % AROUND)) % AROUND);
      const du = std.abs(turn - HALF);
      const dr = std.abs(d.i32(r) - d.i32(std.intdiv(taken, d.u32(AROUND))));
      const far = std.length(d.vec2f(d.f32(du), d.f32(dr))) / FISTFUL;
      if (far < 1) {
        const target = held.start + held.along * grip.$.depth;
        // No faster than its neighbours can follow
        const pull = (target - next) * ((1 - far) * 0.075);
        next += pull * std.min(1, (FASTEST * DT) / std.max(std.length(pull), 1e-5));
      }
    }
    before.$[i] = d.vec4f(p, 0);
    position.$[i] = d.vec4f(next, 0);
  });
  const drifting = root.createComputePipeline({ compute: drift });

  /** Finds the particle of the held canopy nearest the pointer's ray. */
  const take = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    if (hand.$.file < 0 || hand.$.cloth === 0 || grip.$.grab === hand.$.grab) return;
    const base = d.u32(hand.$.file) * PARTICLES;
    let best = d.i32(0);
    let least = d.f32(1e9);
    let depth = d.f32(0);
    for (let k = d.u32(0); k < PARTICLES; k++) {
      const toward = seen.$[base + k].xyz - hand.$.start;
      const along = std.dot(toward, hand.$.along);
      const off = toward - hand.$.along * along;
      // The near side of the canopy wins between two as close to the ray
      const score = std.length(off) + along * 0.05;
      if (score < least) {
        least = score;
        best = d.i32(k);
        depth = along;
      }
    }
    grip.$.particle = best;
    grip.$.depth = depth;
    grip.$.grab = hand.$.grab;
  });
  const taking = root.createComputePipeline({ compute: take });

  const normals = fleet.normals.as('mutable');
  /** Writes the normals the canopies are drawn with, and how far a cord's seam is folded. */
  const smooth = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const slot = std.intdiv(gid.x, d.u32(PARTICLES));
    if (slot >= air.$.count) return;
    const base = lived.$[slot] * PARTICLES;
    const k = gid.x % PARTICLES;
    const u = k % AROUND;
    const r = std.intdiv(k, d.u32(AROUND));
    const n = normalOf(base, u, r);
    const beside = normalOf(base, u + 1, r) + normalOf(base, u + AROUND - 1, r);
    // Hollows between folds see less of the sky
    const p = at(base, u, r);
    const mean = (at(base, u + 2, r) + at(base, u + AROUND - 2, r)) * 0.5;
    const fold = std.dot(mean - p, n) / std.max(std.length(at(base, u + 2, r) - p), 1e-4);
    normals.$[base + k] = d.vec4f(
      (n * 2 + beside) / std.max(std.length(n * 2 + beside), 1e-5),
      fold,
    );
  });
  const smoothing = root.createComputePipeline({ compute: smooth });

  const threads = PARTICLES / WORKGROUP;
  return {
    /** Picks what a new grab holds; run it before the substeps. */
    take: (pass: TgpuComputePass) => taking.with(pass).dispatchWorkgroups(1),
    blow: (pass: TgpuComputePass, count: number) =>
      blowing.with(pass).dispatchWorkgroups(count * threads),
    drift: (pass: TgpuComputePass, count: number) =>
      drifting.with(pass).dispatchWorkgroups(count * threads),
    smooth: (pass: TgpuComputePass, count: number) =>
      smoothing.with(pass).dispatchWorkgroups(count * threads),
  };
}
