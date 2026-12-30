// The landscape and its water in one surface: fields, sand and rock, and above them a clear,
// electric blue river that bends, tints and mirrors what it covers

import { cameras, passes, shading } from '@typegpu/kit';
import type { Inject } from '@typegpu/kit/inject';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { BASIN, CELL, CORNER, DEPTH, GRID, LENGTH, outside } from './relief.ts';
import type { Water } from './water.ts';

/** Cells a side of a triangle spans. */
const STRIDE = 2;
/** Steps round the outline. */
const EDGE = 900;
/** Light lost per world unit of water, and the blue it scatters back. */
const LOSS = d.vec3f(19, 5.2, 1.1);
const BLUE = d.vec3f(0.0, 0.27, 1.0);
const FOAM = d.vec3f(0.93, 0.97, 1);

const GRASS = [d.vec3f(0.17, 0.27, 0.045), d.vec3f(0.33, 0.38, 0.075)] as const;
const CROPS = tgpu.const(d.arrayOf(d.vec3f, 5), [
  d.vec3f(0.5, 0.36, 0.09),
  d.vec3f(0.24, 0.33, 0.06),
  d.vec3f(0.4, 0.4, 0.13),
  d.vec3f(0.14, 0.24, 0.05),
  d.vec3f(0.45, 0.27, 0.1),
]);
const SAND = d.vec3f(0.56, 0.42, 0.25);
const SOIL = d.vec3f(0.2, 0.11, 0.055);
const ROCK = [d.vec3f(0.27, 0.23, 0.19), d.vec3f(0.43, 0.37, 0.3)] as const;

const Corner = d.struct({ position: d.vec4f, world: d.vec3f });
const EdgeCorner = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  /** Heights of the ground and of the water's surface here, and whether this is the water. */
  levels: d.vec3f,
});

/** A lit room for glossy things to mirror: a window, a warm wall and a dim floor. */
export const roomIn = (direction: d.v3f) => {
  'use gpu';
  const up = direction.y;
  const wall = std.mix(
    d.vec3f(0.5, 0.42, 0.36),
    d.vec3f(0.62, 0.78, 0.95),
    std.smoothstep(-0.1, 0.7, up),
  );
  const across = std.smoothstep(0.32, 0.2, std.abs(direction.x + 0.25));
  const pane = across * std.smoothstep(0.5, 0.6, up) * std.smoothstep(0.97, 0.88, up);
  return wall * 0.75 + d.vec3f(2.6, 2.7, 2.8) * pane;
};

/** A point of the bar's outline, and the way out there, `t` from 0 to 1 round it. */
export const outlineAt = (t: number, grow: number) => {
  'use gpu';
  const radius = CORNER + grow;
  const w = LENGTH / 2 - CORNER;
  const h = DEPTH / 2 - CORNER;
  const arc = (Math.PI / 2) * CORNER;
  const all = 4 * (w + h + arc);
  let s = std.fract(t) * all;
  let turn = d.f32(0);
  let half = d.vec2f(w, h);
  // A quarter at a time: a straight side, then its corner
  for (let k = 0; k < 4; k++) {
    const side = half.x * 2;
    if (s < side + arc) {
      break;
    }
    s -= side + arc;
    turn += Math.PI / 2;
    half = d.vec2f(half.y, half.x);
  }
  const side = half.x * 2;
  const angle = std.max(s - side, 0) / CORNER;
  const out = d.vec2f(std.sin(angle), std.cos(angle));
  const local = d.vec2f(std.min(s, side) - half.x, half.y) + out * radius;
  // Starts on the side towards the viewer, runs along +x, then turns to the back
  const c = std.cos(turn);
  const n = std.sin(turn);
  return d.vec4f(
    local.x * c + local.y * n,
    local.y * c - local.x * n,
    out.x * c + out.y * n,
    out.y * c - out.x * n,
  );
};

const uvOf = (at: d.v2f) => {
  'use gpu';
  return at / d.vec2f(LENGTH, DEPTH) + 0.5;
};

export function createLand(
  root: TgpuRoot,
  { water, time, noise }: { water: Water; time: TgpuUniform<d.F32>; noise: { inject(): Inject } },
) {
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const level = water.textures.level.createView();
  const slope = water.textures.slope.createView();
  const flow = water.textures.flow.createView();
  const chart = water.chart.createView();
  const cells = water.cells.buffer.as('readonly');
  const blocked = water.blocked.buffer.as('readonly');

  const across = GRID.x / STRIDE;
  const down = GRID.z / STRIDE;
  const indices = new Uint32Array(across * down * 6);
  for (let row = 0, k = 0; row < down; row++) {
    for (let column = 0; column < across; column++) {
      const a = row * (across + 1) + column;
      for (const v of [a, a + across + 1, a + 1, a + 1, a + across + 1, a + across + 2]) {
        indices[k++] = v;
      }
    }
  }
  const mesh = root.createBuffer(d.arrayOf(d.u32, indices.length), indices).$usage('index');

  const cellOf = (at: d.v2f) => {
    'use gpu';
    const c = std.clamp(
      uvOf(at) * d.vec2f(GRID.x, GRID.z),
      d.vec2f(),
      d.vec2f(GRID.x - 1, GRID.z - 1),
    );
    const i = d.u32(c.y) * GRID.x + d.u32(c.x);
    const cell = cells.$[i];
    // Without the logs, unless water runs over them
    const under = std.select(blocked.$[i], 0, cell.y > 0.002);
    return d.vec4f(cell.x - under, cell.yzw);
  };

  /** The colour of dry ground, with how shiny it is in w. */
  const soilAt = (at: d.v2f, normal: d.v3f) => {
    'use gpu';
    const uv = uvOf(at);
    const here = std.textureSampleLevel(level.$, smooth.$, uv, 0);
    const moved = std.textureSampleLevel(flow.$, smooth.$, uv, 0);
    const drawn = std.textureSampleLevel(chart.$, smooth.$, uv, 0);
    const coarse = perlin2d.sample(at * 2.3);
    const middle = perlin2d.sample(at * 9);
    const fine = perlin2d.sample(at * 41);
    const grit = perlin2d.sample(at * 93);

    // Tufts of static grass over two greens
    let color = std.mix(GRASS[0], GRASS[1], std.saturate(0.5 + coarse * 0.7 + middle * 0.35));
    color = color * (1 + fine * 0.42 + grit * 0.35);

    // Fields in rows on the plain, each its own way round
    const plot = d.vec2f(at.x * 1.02 + at.y * 0.12 + 0.3, at.y * 1.35 - at.x * 0.1 + 0.42);
    const id = std.floor(plot);
    const inside = std.abs(std.fract(plot) - 0.5);
    const hedge = std.max(inside.x, inside.y * 1.02);
    const pick = d.u32(std.abs(id.x * 7 + id.y * 13 + 40)) % 5;
    const row = std.select(at.x, at.y, (pick & 1) === 0) * 88;
    const furrow = std.sin(row + middle * 1.2) * 0.5 + 0.5;
    const crop = CROPS.$[pick] * (0.62 + furrow * 0.62) * (1 + grit * 0.35);
    const plain =
      std.smoothstep(-1.4, -0.9, at.x) *
      std.smoothstep(0.34, 0.38, drawn.x + middle * 0.02) *
      std.smoothstep(-0.98, -0.88, at.y + coarse * 0.1) *
      std.smoothstep(0.75, 0.68, here.x) *
      std.smoothstep(0.485, 0.465, hedge);
    color = std.mix(color, crop, plain);

    // The bed: sand with pebbles in it
    const bank = std.smoothstep(0.27, 0.17, drawn.x + middle * 0.05);
    const pebble = std.smoothstep(0.22, 0.4, perlin2d.sample(at * 27 + 7));
    const sand = SAND * (0.85 + middle * 0.3 + grit * 0.3) + d.vec3f(0.16, 0.15, 0.14) * pebble;
    color = std.mix(color, sand, bank);

    // Rock where it is steep or bare
    const layered = std.sin(here.x * 74 + middle * 3.5 + coarse * 4) * 0.5 + 0.5;
    const rock = std.mix(ROCK[0], ROCK[1], layered * 0.75 + 0.12 + fine * 0.4) * (1 + grit * 0.5);
    const steep = std.smoothstep(0.78, 0.6, normal.y + middle * 0.1);
    // The basin's walls are laid in blocks
    const course = here.x / 0.088;
    const along = std.select(at.x, at.y, std.abs(normal.x) > std.abs(normal.z)) / 0.19;
    const block = d.vec2f(along + std.fract(std.floor(course) * 0.5), course);
    const joint = std.abs(std.fract(block) - 0.5);
    const mortar = std.smoothstep(0.4, 0.47, std.max(joint.x * 0.94 + 0.03, joint.y));
    const tone = std.fract(std.sin(std.dot(std.floor(block), d.vec2f(12.7, 78.2))) * 437.5);
    const laid =
      std.mix(ROCK[0], ROCK[1], 0.35 + tone * 0.9) * (1.25 + coarse * 0.2) * (1 - mortar * 0.6);
    const built = std.smoothstep(BASIN - 0.35, BASIN - 0.2, at.x) * drawn.y;
    color = std.mix(
      color,
      std.mix(rock, laid, built),
      std.max(steep, drawn.y * std.smoothstep(0.98, 0.86, normal.y + fine * 0.14)),
    );

    // Where it was dug, and what the river laid down
    const cut = std.smoothstep(0.012, 0.05, moved.w + fine * 0.01);
    color = std.mix(color, SOIL * (1.1 + grit * 0.7 + fine * 0.4), cut * (1 - bank * 0.6));
    const silt = std.smoothstep(0.004, 0.02, -moved.w);
    color = std.mix(color, SAND * 0.8, silt * 0.7 * (1 - bank));

    // Wet ground is dark, with a pale line where the water stood
    const wet = std.smoothstep(0, 0.6, here.z);
    const line = std.smoothstep(0.02, 0.12, here.z) * std.smoothstep(0.32, 0.14, here.z);
    color = color * std.mix(1, 0.5, wet) + SAND * (line * 0.12);
    return d.vec4f(std.max(color, d.vec3f(0.01)), std.mix(0.95, 0.42, wet));
  };

  const groundNormal = (at: d.v2f) => {
    'use gpu';
    const tilt = std.textureSampleLevel(slope.$, smooth.$, uvOf(at), 0).xy;
    const bump =
      perlin2d.sampleWithGradient(at * 34).yz * 0.16 +
      perlin2d.sampleWithGradient(at * 80).yz * 0.1;
    return std.normalize(d.vec3f(-tilt.x - bump.x, 1, -tilt.y - bump.y));
  };

  /** Ripples carried along by the current: two copies that take turns, so none stretches. */
  const ripplesAt = (at: d.v2f, velocity: d.v2f, scale: number) => {
    'use gpu';
    let sum = d.vec3f();
    for (const k of tgpu.unroll([0, 1])) {
      const phase = std.fract(time.$ * 1.1 + k * 0.5);
      const share = 1 - std.abs(phase * 2 - 1);
      const drift = velocity * ((phase - 0.5) * 0.9);
      sum += perlin2d.sampleWithGradient((at - drift) * scale + k * 17.3) * share;
    }
    return sum;
  };

  const waterAt = (world: d.v3f, uv: d.v2f, here: d.v4f, sunlit: number) => {
    'use gpu';
    const view = cameras.towards(cameras.current.$, world);
    const tilt = std.textureSampleLevel(slope.$, smooth.$, uv, 0).zw;
    const moved = std.textureSampleLevel(flow.$, smooth.$, uv, 0);
    const speed = std.length(moved.xy);
    const deep = here.y;

    const broad = ripplesAt(world.xz, moved.xy, d.f32(7));
    const small = ripplesAt(world.xz + 3.1, moved.xy, d.f32(24));
    const idle = perlin2d.sampleWithGradient(world.xz * 5 + d.vec2f(time.$ * 0.5, time.$ * 0.33));
    const rough = std.saturate(0.05 + speed * 0.44) * std.smoothstep(0.003, 0.05, deep);
    const wave = broad.yz * (rough * 0.24) + small.yz * (rough * 0.17) + idle.yz * 0.016;
    const normal = std.normalize(d.vec3f(-tilt.x * 0.8 - wave.x, 1, -tilt.y * 0.8 - wave.y));

    // Down through the bent ray to what lies on the bed
    const ray = std.refract(view * -1, normal, 1 / 1.33);
    const fall = std.max(-ray.y, 0.35);
    const under = world.xz + ray.xz * (deep / fall);
    const bed = std.textureSampleLevel(level.$, smooth.$, uvOf(under), 0);
    const depth = std.max(std.mix(deep, world.y - bed.x, 0.7), 0.001);
    const floor = groundNormal(under);
    const soil = soilAt(under, floor);
    const sun = shading.towardsSun();
    const env = shading.settings();
    const web = std.saturate(1 - std.abs(broad.x + small.x * 0.6) * 5.5);
    const focus = std.smoothstep(0.004, 0.04, depth) * std.exp(-depth * 5);
    const caustic = 0.75 + web * web * web * 2.6 * focus;
    const bright =
      env.sunColor *
        (env.sunIntensity * std.saturate(std.dot(floor, sun)) * sunlit * caustic * 0.318) +
      env.skyTop * (env.skyIntensity * 0.8);
    const path = depth / fall + depth * 1.2;
    const through = std.exp(LOSS * -path);
    const silt = std.saturate(moved.z * 9);
    const sunk = std.mix(BLUE, d.vec3f(0, 0.15, 0.62), std.smoothstep(0.18, 0.6, depth) * 0.6);
    const milk = std.mix(sunk, d.vec3f(0.24, 0.3, 0.28), silt * 0.5);
    let color = soil.xyz * bright * through + milk * (d.vec3f(1) - through) * (0.5 + 0.85 * sunlit);

    // White water where it is fast, thin or thrown about
    const churn =
      std.smoothstep(1.2, 3, speed) * 0.5 +
      std.smoothstep(0.4, 1.4, std.length(tilt)) * 0.75 +
      std.smoothstep(0.035, 0.004, deep) * std.smoothstep(0.15, 0.7, speed) * 0.55;
    const lace = broad.x * 0.62 + small.x * 0.75 + 0.42;
    const foam =
      std.smoothstep(0.02, 0.16, churn - (1 - lace) * 0.86) * std.smoothstep(0.002, 0.008, deep);
    color = std.mix(
      color,
      std.mix(FOAM * d.vec3f(0.5, 0.74, 0.9), FOAM, std.saturate(0.55 + small.x * 1.4)) *
        (0.34 + 0.66 * sunlit),
      // Quieter up in the hills, so the eye stays below
      foam * std.mix(0.5, 0.92, std.smoothstep(-2.6, -0.8, world.x)),
    );

    // The room and the sun on its skin
    const facing = std.saturate(std.dot(normal, view));
    const fresnel = 0.02 + 0.98 * std.pow(1 - facing, 5);
    const mirrored = roomIn(std.reflect(view * -1, normal));
    const half = std.normalize(view + sun);
    const glint = std.pow(std.saturate(std.dot(normal, half)), 900) * 26 * sunlit;
    color += (mirrored * (fresnel * 0.8) + d.vec3f(1, 0.94, 0.82) * glint) * (1 - foam);

    // A bright lip where the water meets the land
    const lip =
      std.smoothstep(0.007, 0.003, deep) * std.saturate(0.35 + broad.x * 1.6 + small.x * 0.5);
    return color + d.vec3f(0.1, 0.24, 0.32) * (lip * (0.3 + sunlit * 0.7));
  };

  const surface = passes
    .drawing({
      label: 'land',
      Vertex: Corner,
      at: (vertexIndex: number, _instanceIndex: number) => {
        'use gpu';
        const column = vertexIndex % (across + 1);
        const row = std.intdiv(vertexIndex, across + 1);
        const x = d.f32(column) * (STRIDE * CELL) - LENGTH / 2;
        const z = d.f32(row) * (STRIDE * CELL) - DEPTH / 2;
        const cell = cellOf(d.vec2f(x, z));
        // The water's skin runs on a little under the shore, so no vertex steps up out of it
        const beside = std.textureSampleLevel(level.$, smooth.$, uvOf(d.vec2f(x, z)), 0).y;
        const deep = std.select(std.clamp(beside, 0, 0.03), cell.y, cell.y > 0.002);
        const world = d.vec3f(x, cell.x + deep, z);
        return Corner({ position: cameras.toClip(world), world });
      },
      cutout: (corner) => {
        'use gpu';
        return outside(corner.world.x, corner.world.z) > 0;
      },
      pixelOf: (corner) => {
        'use gpu';
        if (passes.depthOnly.$) {
          return d.vec4f();
        }
        const world = corner.world;
        const uv = uvOf(world.xz);
        const here = std.textureSampleLevel(level.$, smooth.$, uv, 0);
        const edge = std.fwidth(here.y) * 0.7 + 1e-4;
        const covered = std.smoothstep(0.0035 - edge, 0.0035 + edge, here.y);

        const flat = shading.pointAt(world, d.vec3f(0, 1, 0));
        const sunlit = shading.sunShare(flat);
        let color = d.vec3f();
        if (covered < 1) {
          const normal = groundNormal(world.xz);
          const soil = soilAt(world.xz, normal);
          const env = shading.settings();
          const sun = shading.towardsSun();
          const lambert = std.saturate(std.dot(normal, sun));
          const half = std.normalize(flat.view + sun);
          const wet = 1 - soil.w;
          const shine = std.pow(std.saturate(std.dot(normal, half)), 60) * wet * 2.2;
          const sky = std.mix(env.skyBottom, env.skyTop, normal.y * 0.5 + 0.5) * env.skyIntensity;
          color =
            soil.xyz *
              (env.sunColor * (env.sunIntensity * lambert * sunlit * 0.318) +
                sky * std.max(here.w, 0.42)) +
            d.vec3f(1, 0.95, 0.88) * (shine * sunlit);
        }
        if (covered > 0) {
          color = std.mix(
            color,
            waterAt(world, uv, here, sunlit) * std.mix(1, here.w, 0.4),
            covered,
          );
        }
        return d.vec4f(color, 1);
      },
      indices: mesh,
      draw(pass) {
        pass.drawIndexed(indices.length);
      },
    })
    .pipe(noise.inject());

  /** The cut sides: layers of earth, and above them the water like cast resin. */
  const sides = passes
    .drawing({
      label: 'cut sides',
      Vertex: EdgeCorner,
      at: (vertexIndex: number, instanceIndex: number) => {
        'use gpu';
        const right = [0, 1, 0, 0, 1, 1][vertexIndex] as number;
        const top = [0, 0, 1, 1, 0, 1][vertexIndex] as number;
        const k = std.intdiv(instanceIndex, 2);
        const isWater = d.f32(instanceIndex % 2);
        const at = outlineAt((d.f32(k) + d.f32(right)) / EDGE, d.f32(0));
        const cell = cellOf(at.xy - at.zw * (CELL * 2));
        const wet = std.select(d.f32(0), cell.y, cell.y > 0.002);
        const low = std.mix(-0.1, cell.x, isWater);
        const high = std.mix(cell.x, cell.x + wet, isWater);
        const world = d.vec3f(at.x, std.mix(low, high, d.f32(top)), at.y);
        return EdgeCorner({
          position: cameras.toClip(world),
          world,
          normal: d.vec3f(at.z, 0, at.w),
          levels: d.vec3f(cell.x, cell.x + wet, isWater),
        });
      },
      pixelOf: (corner) => {
        'use gpu';
        if (passes.depthOnly.$) {
          return d.vec4f();
        }
        const world = corner.world;
        const point = shading.pointAt(world, corner.normal);
        const env = shading.settings();
        const lit =
          env.sunColor *
            (env.sunIntensity *
              std.saturate(std.dot(corner.normal, shading.towardsSun())) *
              shading.sunShare(point) *
              0.318) +
          std.mix(env.skyBottom, env.skyTop, 0.5) * env.skyIntensity;
        const along = d.vec2f(world.x + world.z, world.y);
        if (corner.levels.z > 0.5) {
          const under = corner.levels.y - world.y;
          const wave = perlin2d.sample(d.vec2f(along.x * 3 + time.$ * 0.7, along.y * 7)) * 0.5;
          const facing = std.saturate(std.dot(corner.normal, point.view));
          // Green where the sun still gets in, blue below, with shafts of it slanting down
          const shaft = perlin2d.sample(
            d.vec2f((along.x + under * 0.6) * 9 + time.$ * 0.5, time.$ * 0.25),
          );
          const dim = std.saturate(under * 2.6 + wave * 0.25);
          const body =
            std.mix(d.vec3f(0.03, 0.44, 0.62), d.vec3f(0, 0.13, 0.5), dim) *
            (1 + std.saturate(shaft * 1.6) * (1 - dim) * 0.7);
          const skin = std.smoothstep(0.016, 0.004, under);
          const mirror =
            roomIn(std.reflect(point.view * -1, corner.normal)) *
            (0.04 + 0.6 * std.pow(1 - facing, 4));
          return d.vec4f(body * (lit * 0.55 + 0.35) + mirror + d.vec3f(0.5, 0.75, 0.9) * skin, 1);
        }
        const under = corner.levels.x - world.y;
        const wander =
          perlin2d.sample(along * d.vec2f(1.6, 4)) * 0.035 + perlin2d.sample(along * 9) * 0.012;
        const deep = under + wander;
        const grit = perlin2d.sample(along * 60) * 0.35 + perlin2d.sample(along * 21) * 0.3;
        let color = std.mix(
          d.vec3f(0.17, 0.26, 0.05),
          SOIL * 0.9,
          std.smoothstep(0.012, 0.024, deep),
        );
        color = std.mix(color, d.vec3f(0.42, 0.23, 0.11), std.smoothstep(0.1, 0.12, deep));
        color = std.mix(color, d.vec3f(0.58, 0.41, 0.23), std.smoothstep(0.22, 0.235, deep));
        color = std.mix(color, d.vec3f(0.36, 0.19, 0.12), std.smoothstep(0.34, 0.35, deep));
        // Older layers, each a little different, all the way down
        const age = (deep + perlin2d.sample(along * d.vec2f(0.7, 2)) * 0.09 - 0.44) * 5.5;
        const older = std.mix(
          d.vec3f(0.3, 0.2, 0.15),
          d.vec3f(0.55, 0.4, 0.27),
          std.fract(std.floor(age) * 0.381) * 0.9,
        );
        const seam = std.smoothstep(0.1, 0, std.fract(age));
        color = std.mix(color, older * (1 - seam * 0.35), std.smoothstep(0.44, 0.45, deep));
        const stone = std.smoothstep(0.3, 0.42, perlin2d.sample(along * d.vec2f(11, 17) + 4));
        color = std.mix(
          color,
          d.vec3f(0.5, 0.44, 0.37),
          stone * std.smoothstep(0.06, 0.12, deep) * 0.6,
        );
        return d.vec4f(color * (1 + grit) * lit, 1);
      },
      draw(pass) {
        pass.draw(6, EDGE * 2);
      },
    })
    .pipe(noise.inject());

  return { surface, sides };
}
