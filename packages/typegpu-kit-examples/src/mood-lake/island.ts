import { cameras, passes } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { FACES, type Faces } from './relief.ts';
import { coated, ink, lightOn, PINK, sunAt } from './light.ts';
import { throughCloud, type Weatherman } from './sky.ts';
import { normalOf, waterOver, type Surfaces } from './surface.ts';
import { WITHIN, type Water } from './water.ts';

/** Quads across an island's top, and the rows of its side. */
const GRID = 176;
const ROWS = 6;
const TOP = (GRID + 1) ** 2;
const AROUND = GRID * 4;

const LAYERS = {
  turf: ink('#ffb51c'),
  cream: ink('#fff1d0'),
  clay: ink('#f27a2c'),
  deep: ink('#c9452b'),
};

const Corner = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  /** The place in the face's own units. */
  p: d.vec2f,
  /** Height above the table in the face's own units, and the top's height there. */
  rise: d.vec2f,
  tile: d.u32,
  side: d.f32,
  /** How much water falls down the side here, and the height it falls from. */
  over: d.vec2f,
});

/** The corner of a square grid, from -1 to 1, moved onto a disc without bunching up. */
const discOf = (at: d.v2f) => {
  'use gpu';
  const size = std.abs(at);
  const radius = std.max(size.x, size.y);
  if (radius < 1e-5) return d.vec2f();
  const turn = (std.min(size.x, size.y) / radius) * (Math.PI / 4);
  const near = d.vec2f(std.cos(turn), std.sin(turn));
  const q = std.select(near.yx, near, size.x > size.y);
  return q * radius * std.sign(at + 1e-9);
};

/** Draws every island: its top as a sheet over the water's surface, and its cut side. */
export function createIslands(
  root: TgpuRoot,
  options: {
    water: Water;
    faces: Faces;
    surface: Surfaces;
    clock: TgpuUniform<d.F32>;
    sky: TgpuUniform<typeof Weatherman>;
  },
) {
  const { water, faces, surface, clock, sky } = options;

  const list: number[] = [];
  for (let y = 0; y < GRID; y++) {
    for (let x = 0; x < GRID; x++) {
      const a = y * (GRID + 1) + x;
      const b = a + GRID + 1;
      list.push(a, b, a + 1, a + 1, b, b + 1);
    }
  }
  for (let row = 0; row < ROWS - 1; row++) {
    for (let k = 0; k < AROUND; k++) {
      const a = TOP + row * AROUND + k;
      const b = TOP + row * AROUND + ((k + 1) % AROUND);
      list.push(a, b, a + AROUND, b, b + AROUND, a + AROUND);
    }
  }
  const indices = root.createBuffer(d.arrayOf(d.u32, list.length), list).$usage('index');

  return passes.drawing({
    label: 'islands',
    Vertex: Corner,
    indices,
    at: (vertexIndex: number, instanceIndex: number) => {
      'use gpu';
      const own = faces.$[instanceIndex]!;
      let p = d.vec2f();
      let side = d.f32(0);
      let down = d.f32(0);
      if (vertexIndex < TOP) {
        const x = vertexIndex % (GRID + 1);
        const y = std.intdiv(vertexIndex, d.u32(GRID + 1));
        p = discOf((d.vec2f(d.f32(x), d.f32(y)) / GRID) * 2 - 1);
      } else {
        const k = vertexIndex - TOP;
        const turn = (d.f32(k % AROUND) / AROUND) * (Math.PI * 2);
        p = d.vec2f(std.cos(turn), std.sin(turn));
        side = 1;
        down = d.f32(std.intdiv(k, d.u32(AROUND))) / (ROWS - 1);
      }
      const radius = std.length(p);
      const inner = p * std.min(1, WITHIN / std.max(radius, 1e-4));
      const skin = water.skinAt(inner, instanceIndex);
      const top = skin.x + skin.y;
      const rise = top * (1 - down);
      // Water that falls down the side stands off from it
      let over = d.vec2f();
      if (side > 0) over = water.overRim(p, instanceIndex);
      const off = 1 + std.smoothstep(0.002, 0.016, over.x) * std.sqrt(down) * 0.06;
      const world = d.vec3f(
        own.place.x + p.x * off * own.size,
        rise * own.size + own.lift,
        own.place.y + p.y * off * own.size,
      );
      return Corner({
        position: cameras.toClip(world),
        world,
        p,
        rise: d.vec2f(rise, top),
        tile: instanceIndex,
        side,
        over,
      });
    },
    pixelOf: (corner) => {
      'use gpu';
      const view = std.normalize(cameras.current.$.position - corner.world);
      const radius = std.length(corner.p);
      const at = corner.p * std.min(1, WITHIN / std.max(radius, 1e-4));
      const outward = std.normalize(d.vec3f(corner.p.x, 0.12, corner.p.y));
      const wall = corner.side > 0.5;
      const sun =
        sunAt(corner.world, std.select(d.vec3f(0, 1, 0), outward, wall)) *
        throughCloud(sky.$.cloud, corner.world);
      const skin = water.skinAt(at, corner.tile);
      const change = std.fwidth(skin);
      const level = corner.rise.y - corner.rise.x;
      const soft = std.fwidth(level) + 0.001;
      if (!wall) {
        return d.vec4f(surface.topAt(at, corner.tile, corner.world, view, skin, change, sun), 1);
      }

      // The cut side: layers like a cake's
      const turn = std.atan2(corner.p.y, corner.p.x);
      const wave =
        perlin2d.sample(d.vec2f(turn * 5 + 9, 3)) * 0.02 +
        perlin2d.sample(d.vec2f(turn * 17 + 9, 8)) * 0.006;
      const cut = level + wave;
      let color = std.mix(LAYERS.turf, LAYERS.cream, std.smoothstep(0.07 - soft, 0.07 + soft, cut));
      color = std.mix(color, LAYERS.clay, std.smoothstep(0.105 - soft, 0.105 + soft, cut));
      const low = std.smoothstep(0.13 - soft, 0.13 + soft, corner.rise.x + wave);
      color = std.mix(LAYERS.deep, color, low);
      const grain = perlin2d.sample(d.vec2f(turn * 40, corner.rise.x * 60)) * 0.06;
      const open = 0.45 + 0.55 * std.smoothstep(0, 0.35, corner.rise.x);
      const rock = coated(color * (1 + grain), corner.world, outward, view, sun, open, d.f32(0.25));

      // Where water runs over the rim it falls down the side
      const strand = perlin2d.sample(d.vec2f(turn * 13, corner.rise.x * 2.6 + clock.$ * 4));
      const fine = perlin2d.sample(d.vec2f(turn * 34, corner.rise.x * 5 + clock.$ * 7));
      const brink = corner.over.y + 0.012 - corner.rise.x;
      const sheet =
        std.smoothstep(0.003, 0.0045, corner.over.x * (1 + strand * 1.3 + fine * 0.9)) *
        std.smoothstep(-0.006, 0.006, brink);
      // It goes on with the light and the foam of the water above, faster as it falls
      const way = std.normalize(corner.p);
      const fallen = std.max(brink, 0);
      const stream = water.driftAt(at, corner.tile).xy + way * (0.4 + fallen * 5);
      const patches = surface.patchesAt(corner.p * (1 + fallen * 0.8), stream);
      const lands = std.smoothstep(0.09, 0, corner.rise.x + strand * 0.05);
      const foam = std.saturate(std.smoothstep(0.02, 0.34, patches * 1.3 + 0.14) * 0.75 + lands);
      const tips = std.smoothstep(0, 0.16, fallen);
      const bulge = std.normalize(
        std.mix(d.vec3f(0, 1, 0), outward + d.vec3f(0, 0.55, 0), tips) +
          d.vec3f(strand * 0.35, 0, fine * 0.2),
      );
      const thick = d.f32(0.05);
      const lit = std.max(sun, 0.7);
      const falling = waterOver(
        corner.world,
        rock,
        bulge,
        view,
        thick,
        lit,
        d.f32(1),
        foam,
        d.f32(0),
      );
      return d.vec4f(std.mix(rock, falling, sheet), 1);
    },
    draw(pass) {
      pass.drawIndexed(list.length, FACES);
    },
  });
}

/** The slider's groove: its middle on the table, half its length, and where the knob is, -1 to 1. */
export const Groove = d.struct({ place: d.vec2f, half: d.f32, at: d.f32 });
const WIDTH = 0.075;
const CHANNEL = ink('#a83560');
const FILLED = ink('#2aa5f5');

/** The table: matte pink, darker where islands stand, with the puddles they shed. */
export function createTable(options: {
  water: Water;
  faces: Faces;
  surface: Surfaces;
  groove: TgpuUniform<typeof Groove>;
  sky: TgpuUniform<typeof Weatherman>;
  clock: TgpuUniform<d.F32>;
}) {
  const { water, faces, surface, groove, sky, clock } = options;
  const Spot = d.struct({ position: d.vec4f, world: d.vec3f });
  return passes.drawing({
    label: 'table',
    Vertex: Spot,
    at: (vertexIndex: number, _instanceIndex: number) => {
      'use gpu';
      const at = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1)) * 2 - 1;
      const world = d.vec3f(at.x * 30, 0, at.y * 30);
      return Spot({ position: cameras.toClip(world), world });
    },
    pixelOf: (spot) => {
      'use gpu';
      const world = d.vec3f(spot.world);
      const view = std.normalize(cameras.current.$.position - world);
      const up = d.vec3f(0, 1, 0);
      let open = d.f32(1);
      let depth = d.f32(0);
      let wet = d.f32(0);
      let slope = d.vec2f();
      let flow = d.vec2f();
      let foam = d.f32(0);
      let crash = d.f32(0);
      for (let i = d.u32(0); i < FACES; i++) {
        const own = faces.$[i]!;
        const p = (world.xz - own.place) / own.size;
        const gap = std.max(std.length(p) - 1, 0) + own.lift * 0.6;
        open *= 1 - 0.55 * std.exp(-gap * 9) - 0.18 * std.exp(-gap * 2.5);
        const shoreline = perlin2d.sample(p * d.vec2f(2.6, 1) + d.f32(i) * 5) * 0.16;
        // Tongues that stop short of the slider
        const tongue = 0.5 + 0.9 * perlin2d.sample(d.vec2f(p.x * 3.4 + 3, d.f32(i) * 5));
        const there = water.skinAt(p, i);
        // Fades out before the simulated square ends
        const far =
          std.smoothstep(1.3, 1.24, std.length(p * d.vec2f(0.74, 1)) + shoreline) *
          std.smoothstep(1.34, 1.2, std.abs(p.x)) *
          std.smoothstep(1.2, 1.17, p.y + tongue * 0.11) *
          std.smoothstep(0.02, 0, own.lift);
        const deep = there.y * far * std.step(1.0, std.length(p));
        // White where a fall lands, whether or not there is a puddle yet
        const from = std.length(p);
        if (from > 1 && from < 1.25) {
          const rough = perlin2d.sample(p * 15 - (p / from) * (clock.$ * 2.4));
          crash = std.max(
            crash,
            std.smoothstep(0.003, 0.012, water.overRim(p, i).x) *
              std.smoothstep(0.05, 0.3, (1.17 - from) * 5 + rough * 0.7),
          );
        }
        if (deep > depth) {
          depth = deep;
          wet = there.z;
          // It breaks up where it lands
          const landing =
            std.smoothstep(1.13, 1.0, std.length(p)) * std.smoothstep(0.1, 0.6, there.w);
          foam = std.smoothstep(
            0.1,
            0.4,
            landing + perlin2d.sample(p * 22 + d.vec2f(0, -clock.$ * 3)) * 0.7 - 0.3,
          );
          slope = water.slopesAt(p, i).zw;
          flow = water.driftAt(p, i).xy;
        }
      }
      const sun = sunAt(world, up) * throughCloud(sky.$.cloud, world);
      let base = PINK * lightOn(up, sun, open);

      // The slider's groove, with water up to the knob
      const bar = groove.$;
      const q = world.xz - bar.place;
      const nearest = d.vec2f(std.clamp(q.x, -bar.half, bar.half), 0);
      const rim = std.distance(q, nearest) - WIDTH;
      const pixel = std.fwidth(rim) + 1e-4;
      const inside = 1 - std.smoothstep(-pixel, pixel, rim);
      const shade = std.smoothstep(
        0.05,
        -0.05,
        std.distance(q - d.vec2f(0.022, 0.03), nearest) - WIDTH,
      );
      const filled = 1 - std.smoothstep(-pixel, pixel, q.x - bar.at * bar.half);
      const sunk = std.mix(CHANNEL, FILLED, filled) * lightOn(up, 0.25 + 0.75 * shade, open);
      const shine = std.smoothstep(0.012, 0.004, std.abs(q.y + 0.035)) * filled * 0.35;
      const lipped =
        std.smoothstep(0.02, 0.0, std.abs(rim - 0.008)) * std.smoothstep(-0.05, 0.08, q.y);
      base = std.mix(base * (1 + lipped * 0.18), sunk + d.vec3f(shine), inside);
      const soft = std.fwidth(depth) + 0.0012;
      // Waves leave no holes in a puddle
      const film = std.max(
        std.smoothstep(0.003 - soft, 0.003 + soft, depth),
        std.smoothstep(0.86, 0.97, wet) * std.smoothstep(0.0012, 0.0026, depth),
      );
      const cover = std.max(film, crash) * std.smoothstep(0.02, 0.09, rim);
      if (cover <= 0.001) return d.vec4f(base, 1);
      const ripple = surface.ripplesAt(world.xz, flow, depth);
      const normal = normalOf(std.clamp(slope, d.vec2f(-0.8), d.vec2f(0.8)) + ripple);
      const seam =
        std.smoothstep(0.95, 0.4, cover) * std.smoothstep(0.06, 0.2, std.length(slope)) * 0.7;
      const white = std.max(std.max(seam, foam), crash);
      const deep = depth + 0.012;
      const puddle = waterOver(world, base, normal, view, deep, sun, open, white, d.f32(0));
      return d.vec4f(std.mix(base, puddle, cover), 1);
    },
    draw(pass) {
      pass.draw(4);
    },
    primitive: { topology: 'triangle-strip' },
  });
}
