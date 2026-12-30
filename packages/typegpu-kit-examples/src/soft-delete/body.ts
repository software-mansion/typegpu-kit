import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { windAt } from './air.ts';
import {
  AROUND,
  CLOTH,
  CORD,
  CORNERS,
  FLAT,
  FREE,
  PANEL,
  PARTICLES,
  REST,
  RINGS,
  SEAMS,
  STEP,
  SUBSTEPS,
  WAKE,
  type Fleet,
} from './canopy.ts';
import { BIN, heightAt, pushedOut } from './ground.ts';
import { WINDOW } from './layout.ts';

const DT = STEP / SUBSTEPS;
const GRAIN = CLOTH / PARTICLES;
const WORKGROUP = 8;
/** Particles in a quarter and an eighth of a turn. */
const QUARTER = AROUND / 4;
const EIGHTH = AROUND / 8;
/** Area that a tumbling file shows the air, square units. */
const PAPER = 0.4;
/** Seconds the drift towards the landing takes to set in. */
const SETTING = 0.9;
/** How far in front of the window a canopy clears it. */
const ROOM = 3.4;
/** Gap between two canopies within which they look out for each other. */
const REACH = 0.6;
/** Drag of the pack at the head of a falling file, a second, which turns it upright to open. */
const PILOT = 2.2;
/** Fastest a file springs back from the ground, and the seconds a blow takes. */
const SPRING = 1.6;
const BLOW = 0.12;
/** Weight from which a file sticks in the ground, and how deep. */
const STICKS = 5;
const DEPTH = 0.8;
/** Drag on a file in the hand, a second. */
const STEADIED = 5;
const FASTEST = 40;
/** Height under which something solid counts as ground, and how far above the ground a file flies again. */
const LOW = WINDOW.y - WINDOW.height / 2 - 1;
const CLEARED = 2.5;
/** How hard the air turns a file's face to the picture as it hangs, units a second squared for a radian. */
const FACING = 24;
/** How fast that turn dies away, a second. */
const STEADY = 4;
/** Fastest the air carries a canopy towards its landing, across the picture and into it. */
const GLIDE = { across: 9, away: 4.4 };

const [LEFT, RIGHT, FOOT] = CORNERS;
const HEAD = Math.hypot(LEFT[0] - RIGHT[0], LEFT[1] - RIGHT[1]);
const SIDE = Math.hypot(LEFT[0] - FOOT[0], LEFT[1] - FOOT[1]);
const LOCAL = tgpu.const(
  d.arrayOf(d.vec3f, 3),
  CORNERS.map(([x, y, z]) => d.vec3f(x, y, z)),
);

/** Swings the files on their cords, and works out how each canopy fills. */
export function createBodies(root: TgpuRoot, fleet: Fleet) {
  const { files, points, orders, bodies, air, hand } = fleet;
  const position = points.as('mutable');
  const order = orders.as('readonly');
  const body = bodies.as('mutable');

  /** Keeps two corners of a file `rest` apart. */
  const tie = (file: number, i: number, j: number, rest: number) => {
    'use gpu';
    const apart = body.$[file].at[j] - body.$[file].at[i];
    const length = std.max(std.length(apart), 1e-4);
    const move = apart * ((0.5 * (length - rest)) / length);
    body.$[file].at[i] += move;
    body.$[file].at[j] -= move;
  };

  /** A corner of a file parked in its cell. */
  const parked = (file: number, corner: number) => {
    'use gpu';
    const lean = order.$[file].lean;
    const local = LOCAL.$[corner];
    const turned = d.vec3f(
      local.x * std.cos(lean) - local.y * std.sin(lean),
      local.x * std.sin(lean) + local.y * std.cos(lean),
      local.z,
    );
    // Never without a size, from which no direction could be told
    return order.$[file].cell + turned * std.clamp(order.$[file].scale, 0.01, 1);
  };

  const swing = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const file = gid.x;
    if (file >= files) return;
    const o = order.$[file];
    const b = body.$[file];
    const open = o.open === 1;
    b.stowed = std.select(std.min(b.stowed + DT, 9), 0, open);

    if (o.mode !== FREE) {
      for (let c = 0; c < 3; c++) {
        b.at[c] = parked(file, c);
        b.was[c] = d.vec3f(b.at[c]);
      }
      b.mode = o.mode;
      b.fill = 0;
      b.landed = 0;
      b.pull = 0;
      b.drift = d.vec3f(0);
      b.steer = d.vec3f(0);
      b.centre = d.vec3f(b.at[0]);
      b.axis = d.vec3f(0, 1, 0);
      return;
    }

    if (b.landed > REST && std.length(air.$.gust) < WAKE && hand.$.file !== d.i32(file)) return;
    const fresh = b.mode !== FREE;
    if (fresh) {
      for (let c = 0; c < 3; c++) b.at[c] = parked(file, c);
    }
    const middle = (b.at[0] + b.at[1] + b.at[2]) / 3;
    const n = std.normalize(std.cross(b.at[1] - b.at[0], b.at[0] - b.at[2]));
    b.mode = FREE;
    const wind = windAt(air.$, middle);
    // An open canopy shades its file from the wind of the fall
    const paper = (0.5 * air.$.density * PAPER * std.select(1, 0.35, b.fill > 0.3)) / o.mass;
    let carried = d.vec3f(0);
    const span = b.at[1] - b.at[0];
    const across = std.normalize(d.vec3f(-span.z, 0, span.x) + d.vec3f(0, 0, 1e-4));
    const rate = std.dot(span - (b.was[1] - b.was[0]), across) / DT;
    const askew = std.atan2(span.z, span.x) * FACING + rate * STEADY;
    // Only while it hangs upright, or the turn would end with its back to the picture
    const upright = std.saturate((b.at[0].y + b.at[1].y) * 0.5 - b.at[2].y);
    const twist = std.select(d.f32(0), askew * upright, open && b.landed === 0);
    const held = hand.$.file === d.i32(file);
    // The hand steadies what it carries, and the pack at the head of a falling file turns it upright
    let drag = d.f32(0.05);
    if (held && hand.$.cloth === 0) drag = STEADIED;
    else if (!open) drag = PILOT / std.max(1, o.mass * 0.4);
    for (let c = 0; c < 3; c++) {
      let v = (b.at[c] - b.was[c]) / DT;
      const arm = b.at[c] - middle;
      if (fresh) v = o.kick + std.cross(d.vec3f(o.spin, 0), arm);
      // A falling sheet meets the air with its leading edge, so it tips and flutters
      const relative = wind - v;
      const lead = 1 - (0.55 * std.dot(arm, relative)) / std.max(std.length(relative), 0.1);
      const into = std.dot(relative, n);
      v += n * (into * std.min(std.abs(into) * paper * lead, 60) * DT);
      v += relative * (std.select(drag, 0.05, c === 2 && !held) * DT);
      if (c < 2) v += across * (twist * (1 - 2 * d.f32(c)) * DT);
      v.y -= air.$.gravity * DT;
      v *= std.min(1, FASTEST / std.max(std.length(v), 1e-4));
      carried += v / 3;
      b.was[c] = d.vec3f(b.at[c]);
      b.at[c] += v * DT;
    }

    let hem = d.vec3f(0);
    if (open) {
      const own = 3 / o.mass;
      const theirs = 1 / (GRAIN * o.size * o.size);
      const cord = CORD * std.sqrt(o.size);
      let force = d.f32(0);
      const rim = file * PARTICLES + (RINGS - 1) * AROUND;
      for (let k = 0; k < SEAMS; k++) {
        const i = rim + d.u32(k) * PANEL;
        const end = d.vec3f(position.$[i].xyz);
        hem += end / SEAMS;
        // The cords of each half of the canopy meet at one corner of the file
        const corner = std.select(
          d.u32(0),
          1,
          std.cos(((d.f32(k) + 0.5) / SEAMS) * Math.PI * 2) > 0,
        );
        const apart = end - b.at[corner];
        const length = std.max(std.length(apart), 1e-4);
        const over = length - cord;
        if (over > 0) {
          const share = over / length / (own + theirs);
          position.$[i] = d.vec4f(end - apart * (share * theirs), 0);
          b.at[corner] += apart * (share * own);
          force += over / (own + theirs);
        }
      }
      const load = force / (DT * DT) / (o.mass * std.max(air.$.gravity, 1));
      b.pull = std.mix(b.pull, load, 0.06);
    } else {
      b.pull = 0;
    }
    for (let turn = 0; turn < 3; turn++) {
      tie(file, 0, 1, d.f32(HEAD));
      tie(file, 0, 2, SIDE);
      tie(file, 1, 2, SIDE);
    }

    if (held && hand.$.cloth === 0) {
      const target = hand.$.start + hand.$.along * hand.$.depth;
      let pull = (target - (b.at[0] + b.at[1]) * 0.5) * 0.12;
      pull *= std.min(1, (FASTEST * DT) / std.max(std.length(pull), 1e-4));
      b.at[0] += pull;
      b.at[1] += pull;
      b.at[2] += pull * 0.3;
      b.landed = 0;
    }

    let grounded = false;
    const sticks = o.mass > STICKS && !held;
    for (let c = 0; c < 3; c++) {
      if (sticks && b.landed > 0) {
        // Stuck as it hit
        b.at[c] = d.vec3f(b.was[c]);
        continue;
      }
      const clear = pushedOut(b.at[c], std.select(d.f32(0.1), -DEPTH, sticks));
      const pressed = std.length(clear - b.at[c]);
      if (pressed > 0) {
        // The window it brushes past is no ground
        grounded = grounded || clear.y < LOW;
        const moved = clear - b.was[c];
        const slide = std.saturate(1 - (pressed * 0.8 + 0.002) / std.max(std.length(moved), 1e-5));
        b.at[c] = b.was[c] + moved * slide;
        b.at[c].y = std.max(b.at[c].y, clear.y);
      }
    }
    if (grounded || b.landed > 0) b.landed += DT;
    // What puts the corners back in place would throw the file up
    if (!held && (grounded || (b.landed > 0 && b.landed < BLOW))) {
      for (let c = 0; c < 3; c++) b.was[c].y = std.max(b.was[c].y, b.at[c].y - SPRING * DT);
    }
    // Blown or lifted clear of the ground, it flies again
    const foot = b.at[2];
    const off = std.length(foot.xz - d.vec2f(BIN.x, BIN.z));
    if (!grounded && off > BIN.rim + 1 && foot.y - heightAt(foot.x, foot.z) > CLEARED) b.landed = 0;

    const top = (b.at[0] + b.at[1]) * 0.5;
    const home = o.goal - d.vec2f(top.x, top.z);
    const glide = home * 0.35;
    const aloft = std.select(d.f32(1), 0.15, b.landed > 0);
    let steer = d.vec3f(
      std.clamp(glide.x, -GLIDE.across, GLIDE.across) * aloft,
      0,
      std.clamp(glide.y, -GLIDE.away, GLIDE.away) * aloft,
    );
    // Clear of the window first, then away over the land
    const beside = std.max(
      std.abs(top.x - WINDOW.x) - WINDOW.width / 2,
      WINDOW.y - WINDOW.height / 2 - top.y,
    );
    if (top.z > WINDOW.z - 1 && beside < 3)
      steer.z = std.select(d.f32(0), 2.6, top.z < WINDOW.z + ROOM);
    // It opens in still air, then the drift sets in
    if (b.fill < 0.35) steer *= 0.15;
    b.steer = std.mix(b.steer, steer, DT / SETTING);

    if (!open) {
      b.centre = d.vec3f(top);
      b.axis = std.normalize(top - b.at[2]);
      b.drift = d.vec3f(carried);
      b.fill = 0;
      b.radius = 0.2;
      return;
    }
    const base = file * PARTICLES;
    let vent = d.vec3f(0);
    for (let k = d.u32(0); k < 4; k++) vent += position.$[base + k * QUARTER].xyz * 0.25;
    let radius = d.f32(0);
    for (let k = d.u32(0); k < 8; k++) {
      radius += std.length(position.$[base + (RINGS - 1) * AROUND + k * EIGHTH].xyz - hem) / 8;
    }
    const centre = (hem + vent) * 0.5;
    const drift = (centre - b.centre) / DT;
    // A canopy streaming out of its pack stretches, which is no speed of its own
    b.drift = std.mix(b.drift, std.select(carried, drift, b.fill > 0.05), 0.08);
    b.centre = d.vec3f(centre);
    b.radius = radius;
    const axis = vent - top;
    b.axis = axis / std.max(std.length(axis), 1e-3);

    // Air enters by the mouth, so an open mouth fills faster and opens wider: the snap
    const rising = std.max(std.dot(b.steer - b.drift, b.axis), 0);
    const mouth = std.min(radius / (FLAT * 0.62 * o.size), 1.1);
    let fill = b.fill;
    fill += std.min(rising, 9) * (0.5 + 3 * mouth * mouth) * (1 - fill) * DT;
    let leak = d.f32(0.25);
    if (held && hand.$.cloth === 1) leak = 9;
    if (b.landed > 0) leak = 5;
    // Canopies pressed together spill their air
    leak += 0.8 * b.crowd;
    b.fill = fill * (1 - leak * DT);
  });
  const swinging = root.createComputePipeline({ compute: swing });

  /** Lists the canopies each canopy is close enough to touch. */
  const meet = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const file = gid.x;
    if (file >= files) return;
    let near = d.vec4i(-1);
    let gaps = d.vec4f(REACH);
    let crowd = d.f32(0);
    if (order.$[file].open === 1) {
      const centre = body.$[file].centre;
      const radius = body.$[file].radius;
      for (let k = d.u32(0); k < files; k++) {
        if (k === file || order.$[k].mode !== FREE) continue;
        const apart = std.length(body.$[k].centre - centre);
        const wide = body.$[k].radius + radius;
        const gap = std.min(apart - wide, std.length(body.$[k].at[0] - centre) - radius - 1);
        if (order.$[k].open === 1) crowd += std.saturate(1.1 - apart / wide);
        // Keeps the nearest few, nearest first
        if (gap < gaps.x) {
          gaps = d.vec4f(gap, gaps.xyz);
          near = d.vec4i(d.i32(k), near.xyz);
        } else if (gap < gaps.y) {
          gaps = d.vec4f(gaps.x, gap, gaps.yz);
          near = d.vec4i(near.x, d.i32(k), near.yz);
        } else if (gap < gaps.z) {
          gaps = d.vec4f(gaps.xy, gap, gaps.z);
          near = d.vec4i(near.xy, d.i32(k), near.z);
        } else if (gap < gaps.w) {
          gaps.w = gap;
          near.w = d.i32(k);
        }
      }
    }
    body.$[file].near = d.vec4i(near);
    body.$[file].crowd = std.min(crowd, 1);
  });
  const meeting = root.createComputePipeline({ compute: meet });

  const groups = Math.ceil(files / WORKGROUP);
  return {
    swing: (pass: TgpuComputePass) => swinging.with(pass).dispatchWorkgroups(groups),
    meet: (pass: TgpuComputePass) => meeting.with(pass).dispatchWorkgroups(groups),
  };
}
