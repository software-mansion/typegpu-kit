// Water on the relief by virtual pipes: each cell pushes water to its lower neighbours, never more
// than it holds, so none is made or lost but by the spring, the rain, the ground and the edge.

import { d, std, type TgpuCommandEncoder, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { bubble, CELL, CELLS } from './layout.ts';
import { cellAt, cellKernel, COUNT, GROUPS, placeOf, type Relief } from './relief.ts';

/** Seconds a step takes. */
export const STEP = 1 / 480;

export const Weather = d.struct({
  /** Where the cloud rains, and how much water a second falls at its middle, in units of depth. */
  rainAt: d.vec2f,
  rain: d.f32,
  /** Where the river springs, and its flow. */
  springAt: d.vec2f,
  spring: d.f32,
  /** Where a drop lands, and the depth a second it adds while it does. */
  dropAt: d.vec2f,
  drop: d.f32,
  gravity: d.f32,
  /** How much of the water is whipped white, as a flash flood comes through. */
  white: d.f32,
  /** Depth the dry ground drinks a second. */
  thirst: d.f32,
  time: d.f32,
  /** Seconds since the last frame. */
  dt: d.f32,
});

/** What a cell remembers: foam, how wet the rock is, the highest water stood, and silt. */
const Memory = d.vec4f;

const RAIN_RADIUS = 0.42;
const SPRING_RADIUS = 0.2;
const DROP_RADIUS = 0.08;
/** Friction of the bed, and the share of it that falls off with depth. */
const DRAG = { still: 0.7, bed: 0.03 };
/** The fastest water goes, in units a second. */
const FASTEST = 5;
/** Waves run no faster than on water this deep, so a step stays stable under any flood. */
const DEEPEST = 0.32;

export function createWater(root: TgpuRoot, relief: Relief) {
  const { ground } = relief;
  const weather = root.createUniform(Weather);
  const depth = root.createMutable(d.arrayOf(d.f32, COUNT));
  /** Discharge a cell sends to its left, right, back and front, in units² a second. */
  const flux = root.createMutable(d.arrayOf(d.vec4f, COUNT));
  const memory = [
    root.createMutable(d.arrayOf(Memory, COUNT)),
    root.createMutable(d.arrayOf(Memory, COUNT)),
  ] as const;

  const texture = () =>
    root
      .createTexture({ size: [CELLS.x, CELLS.z], format: 'rgba16float' })
      .$usage('storage', 'sampled');
  const [land, river, face] = [texture(), texture(), texture()];
  const store = d.textureStorage2d('rgba16float', 'write-only');
  const landStore = land.createView(store);
  const riverStore = river.createView(store);
  const faceStore = face.createView(store);

  /** What stands in the way at a neighbour: its water level, or the drop past the bubble's edge. */
  const levelAt = (x: number, z: number) => {
    'use gpu';
    if (x < 0 || z < 0 || x >= CELLS.x || z >= CELLS.z) {
      return d.f32(0);
    }
    const index = d.u32(z * CELLS.x + x);
    return ground.$[index] + depth.$[index];
  };

  const push = cellKernel(function pushWater({ gid }) {
    'use gpu';
    const index = gid.y * CELLS.x + gid.x;
    const x = d.i32(gid.x);
    const z = d.i32(gid.y);
    const held = depth.$[index];
    if (held < 1e-5) {
      flux.$[index] = d.vec4f();
      return;
    }
    const level = ground.$[index] + held;
    const drop =
      d.vec4f(level) -
      d.vec4f(levelAt(x - 1, z), levelAt(x + 1, z), levelAt(x, z - 1), levelAt(x, z + 1));
    const pushed =
      (std.min(drop, d.vec4f(held * 3)) * (weather.$.gravity * std.min(held, DEEPEST) * STEP)) /
      CELL;
    const speed = std.length(flux.$[index].xz - flux.$[index].yw) / std.max(held, 0.004);
    const drag = 1 + STEP * (DRAG.still + (DRAG.bed * speed) / std.max(held, 0.006));
    let out = std.max((flux.$[index] + pushed) / drag, d.vec4f());
    out = std.min(out, d.vec4f(held * FASTEST));
    const leaving = (out.x + out.y + out.z + out.w) * (STEP / CELL);
    out *= std.min(1, held / std.max(leaving, 1e-9));
    flux.$[index] = d.vec4f(out);
  });

  const settle = cellKernel(function settleWater({ gid }) {
    'use gpu';
    const index = gid.y * CELLS.x + gid.x;
    const x = d.i32(gid.x);
    const z = d.i32(gid.y);
    const out = flux.$[index];
    let into = d.f32(0);
    if (x > 0) {
      into += flux.$[index - 1].y;
    }
    if (x < CELLS.x - 1) {
      into += flux.$[index + 1].x;
    }
    if (z > 0) {
      into += flux.$[index - CELLS.x].w;
    }
    if (z < CELLS.z - 1) {
      into += flux.$[index + CELLS.x].z;
    }
    const p = placeOf(gid);
    const rained = std.exp(-std.dot(p - weather.$.rainAt, p - weather.$.rainAt) / RAIN_RADIUS ** 2);
    const sprung = std.exp(
      -std.dot(p - weather.$.springAt, p - weather.$.springAt) / SPRING_RADIUS ** 2,
    );
    const held = depth.$[index] + (into - (out.x + out.y + out.z + out.w)) * (STEP / CELL);
    const splash = p - weather.$.dropAt;
    const landing = weather.$.drop * std.exp(-std.dot(splash, splash) / DROP_RADIUS ** 2);
    // Films soak in, so what is left to see is a stream or a pool
    const film = 0.05 * (1 - std.smoothstep(0.006, 0.02, held));
    const drunk = weather.$.thirst / (1 + held * 150) + film;
    // A pool as deep as this is fed from upstream, so a cloudburst heaps up no hill of water
    const flood = weather.$.white * 0.16;
    const fed = 1 - std.smoothstep(0.08 + flood, 0.2 + flood, held);
    const next =
      held +
      (weather.$.rain * rained * fed +
        weather.$.spring * sprung * (1 - std.smoothstep(0.18, 0.34, held - flood)) +
        landing -
        drunk) *
        STEP;
    // Water at the bubble's edge falls off it
    depth.$[index] = std.select(d.f32(0), std.max(next, 0), bubble(p) < -CELL);
  });

  const remember = (from: 0 | 1) => {
    const before = memory[from];
    const after = memory[from === 0 ? 1 : 0];
    const recall = (at: d.v2f) => {
      'use gpu';
      const cell = std.floor(at);
      const t = at - cell;
      const x = d.i32(cell.x);
      const z = d.i32(cell.y);
      return std.mix(
        std.mix(before.$[cellAt(x, z)], before.$[cellAt(x + 1, z)], t.x),
        std.mix(before.$[cellAt(x, z + 1)], before.$[cellAt(x + 1, z + 1)], t.x),
        t.y,
      );
    };

    return root.createComputePipeline({
      compute: cellKernel(function rememberWater({ gid }) {
        'use gpu';
        const index = gid.y * CELLS.x + gid.x;
        const x = d.i32(gid.x);
        const z = d.i32(gid.y);
        const p = placeOf(gid);
        const w = cellAt(x - 1, z);
        const e = cellAt(x + 1, z);
        const n = cellAt(x, z - 1);
        const s = cellAt(x, z + 1);

        const held = depth.$[index];

        const out = flux.$[index];
        const flow =
          d.vec2f(
            flux.$[w].y - out.x + out.y - flux.$[e].x,
            flux.$[n].w - out.z + out.w - flux.$[s].z,
          ) * 0.5;
        let velocity = flow / std.max(held, 0.006);
        velocity *= std.min(1, FASTEST / std.max(std.length(velocity), 1e-4));

        // Foam rides the water, is made where it falls or meets, and fades in still pools
        const dt = weather.$.dt;
        const carried = recall(d.vec2f(gid.xy) - velocity * (dt / CELL));
        const here = before.$[index];
        const steep =
          d.vec2f(
            ground.$[w] + depth.$[w] - ground.$[e] - depth.$[e],
            ground.$[n] + depth.$[n] - ground.$[s] - depth.$[s],
          ) /
          (2 * CELL);
        const speed = std.length(velocity);
        const falling = std.saturate(std.dot(steep, velocity) * 0.35 - 0.35);
        const meeting = std.saturate(
          (flux.$[w].y +
            flux.$[e].x +
            flux.$[n].w +
            flux.$[s].z -
            (out.x + out.y + out.z + out.w)) *
            3,
        );
        const made =
          (falling * 9 +
            meeting * 5 +
            std.smoothstep(1.6, 3.4, speed) * 1.6 +
            std.smoothstep(0.5, 1.6, speed) * weather.$.white * 7) *
          std.smoothstep(0.008, 0.03, held);
        let foam = carried.x + (made * (1 - carried.x) - carried.x * 1.5) * dt;
        foam = std.select(d.f32(0), std.saturate(foam), held > 0.0015);

        const rained = std.exp(-std.dot(p - weather.$.rainAt, p - weather.$.rainAt) / 0.3);
        const soaked = std.max(
          std.saturate(held * 260),
          std.saturate(weather.$.rain * rained * 12),
        );
        const damp =
          here.y +
          (std.max(soaked - here.y, 0) * 9 - here.y * (0.16 + weather.$.thirst * 0.5)) * dt;
        const tide = std.max(here.z - dt * (0.012 + weather.$.thirst * 0.05), held);
        const silt = carried.w + (std.saturate(speed * 0.4) - carried.w) * std.min(dt * 1.5, 1);
        after.$[index] = d.vec4f(foam, std.saturate(damp), tide, silt);

        const h = ground.$[index];
        // Past a shore the level goes on flat, so the shoreline is where it meets the ground
        const level = d.vec4f(
          std.select(h + held, ground.$[w] + depth.$[w], depth.$[w] > 0.0015),
          std.select(h + held, ground.$[e] + depth.$[e], depth.$[e] > 0.0015),
          std.select(h + held, ground.$[n] + depth.$[n], depth.$[n] > 0.0015),
          std.select(h + held, ground.$[s] + depth.$[s], depth.$[s] > 0.0015),
        );
        const up = std.normalize(d.vec3f(level.x - level.y, 2 * CELL, level.z - level.w));
        const rock = std.normalize(
          d.vec3f(ground.$[w] - ground.$[e], 2 * CELL, ground.$[n] - ground.$[s]),
        );
        std.textureStore(landStore.$, gid.xy, d.vec4f(h, rock.x, rock.z, std.saturate(damp)));
        std.textureStore(riverStore.$, gid.xy, d.vec4f(held, velocity, foam));
        std.textureStore(faceStore.$, gid.xy, d.vec4f(h + held, up.x, up.z, tide));
      }),
    });
  };

  const pushing = root.createComputePipeline({ compute: push });
  const settling = root.createComputePipeline({ compute: settle });
  const remembering = [remember(0), remember(1)] as const;
  let turn: 0 | 1 = 0;

  return {
    weather,
    /** Height and slope of the rock, and how wet it is. */
    land,
    /** Depth, velocity and foam. */
    river,
    /** Height and slope of the water's surface, and the highest it stood of late. */
    face,
    step(pass: TgpuComputePass, steps: number) {
      for (let i = 0; i < steps; i++) {
        pushing.with(pass).dispatchWorkgroups(GROUPS.x, GROUPS.z);
        settling.with(pass).dispatchWorkgroups(GROUPS.x, GROUPS.z);
      }
      remembering[turn].with(pass).dispatchWorkgroups(GROUPS.x, GROUPS.z);
      turn = turn === 0 ? 1 : 0;
    },
    /** Dries all of it, before a compute pass opens. */
    clear(encoder: TgpuCommandEncoder) {
      depth.buffer.clear(encoder);
      flux.buffer.clear(encoder);
      for (const each of memory) each.buffer.clear(encoder);
    },
  };
}

export type Water = ReturnType<typeof createWater>;
