import { instances, materials, passes, shading, type MeshPool } from '@typegpu/kit';
import * as cameras from '@typegpu/kit/cameras';
import { meshes } from '@typegpu/kit/geometry';
import { srgbToLinear } from '@typegpu/color';
import { perlin2d } from '@typegpu/noise';
import { quat } from 'wgpu-matrix';
import { d, std, type TgpuRoot } from 'typegpu';
import { BED, FLOOR, WALL } from './layout.ts';
import { STROKE, type createNumerals } from './numerals.ts';
import { ROWS_OF_PAGE, type Page } from './page.ts';

const paint = (r: number, g: number, b: number) => srgbToLinear(d.vec3f(r, g, b));
const PLASTER = paint(0.95, 0.66, 0.54);
const STUFFED = paint(1, 0.95, 0.86);
const SHEET = paint(0.82, 0.83, 0.93);
const PILLOW = paint(0.97, 0.95, 0.94);
const OAK = paint(0.72, 0.47, 0.29);
const VELVET = paint(0.24, 0.43, 0.42);
const BOARDS = paint(0.62, 0.4, 0.27);
const RUG = paint(0.9, 0.78, 0.66);

/** The clock on the wall: its middle in world x and y, and metres per digit height. */
export const CLOCK = { x: 0, y: 1.34, size: 0.92 };
/** How far the numerals stand out from the wall. */
const PLUMP = 0.13;
/** The label under them: metres across and high, and its middle. */
const LABEL = { x: 0, y: 2.02, width: 1.5, height: 0.24 };

type Numerals = ReturnType<typeof createNumerals>;

/** The window the sun comes through, on the plane x = `x`: its middle, half size and bars. */
const WINDOW = { x: -3, z: 0.95, y: 2.25, halfZ: 1.25, halfY: 1.35, bar: 0.045 };

/** The share of sun the window lets through to `at`, softer the further it has come. */
export const throughWindow = (at: d.v3f) => {
  'use gpu';
  const sun = shading.towardsSun();
  const far = std.max((WINDOW.x - at.x) / std.min(sun.x, -0.05), 0);
  const hit = at + sun * far;
  const off = d.vec2f(hit.z - WINDOW.z, hit.y - WINDOW.y);
  const soft = 0.02 + far * 0.016;
  const inside = std.min(WINDOW.halfZ - std.abs(off.x), WINDOW.halfY - std.abs(off.y));
  const pane = d.vec2f((WINDOW.halfZ * 2) / 3, WINDOW.halfY);
  const grid = d.vec2f(off.x + WINDOW.halfZ, off.y + WINDOW.halfY) / pane;
  const bars = std.abs(std.fract(grid + 0.5) - 0.5) * pane;
  const clear = std.smoothstep(
    WINDOW.bar - soft,
    WINDOW.bar + soft,
    std.min(bars.x, bars.y),
  );
  return std.smoothstep(-soft, soft, inside) * std.mix(0.18, 1, clear);
};

const Cloth = instances.define('Bedding', {
  host: { wrinkle: d.f32 },
  material: (pixel, base) => {
    'use gpu';
    const p = pixel.point.position;
    const soft = perlin2d.sample(d.vec2f(p.x * 5 + p.y * 3, p.z * 4)) * 0.09;
    return materials.matte(base.color * (1 + soft * pixel.instance.wrinkle));
  },
});

const Wood = instances.define('Wood', {
  material: (pixel, base) => {
    'use gpu';
    const p = pixel.point.position;
    const grain = perlin2d.sample(d.vec2f(p.x * 2.2, p.y * 26 + p.z * 26));
    const board = std.floor(p.x / 0.24);
    const floor = std.step(p.y, FLOOR + 0.01);
    const tone = perlin2d.sample(d.vec2f(board * 3.7, 0.5)) * 0.5 * floor;
    const edge = std.abs(std.fract(p.x / 0.24) - 0.5);
    const gap = std.smoothstep(0.47, 0.495, edge) * floor;
    const color = base.color * (1 + grain * 0.14 + tone) * (1 - gap * 0.6);
    return materials.glossy(color, 0.55);
  },
});

/** A pillow: a cushion pinched at its corners. */
const cushion = meshes.parametric(
  {
    at: (u, v) => {
      'use gpu';
      const angle = u * Math.PI * 2;
      const turn = v * Math.PI;
      const round = d.vec2f(std.cos(angle), -std.sin(angle)) * std.sin(turn);
      const flat = std.sign(round) * std.pow(std.abs(round), d.vec2f(0.55));
      const plump = std.sign(-std.cos(turn)) * std.pow(std.abs(std.cos(turn)), 0.8);
      return d.vec3f(flat.x, plump * (1 - 0.35 * flat.x * flat.x * flat.y * flat.y), flat.y);
    },
  },
  { cols: 72, rows: 40 },
);

/** The bedroom: a bed, pillows, the floor, and a wall whose numerals tell the time. */
export function createRoom(root: TgpuRoot, pool: MeshPool, numerals: Numerals, page: Page['ink']) {
  const box = pool.add(meshes.box({ width: 1, height: 1, depth: 1 }));
  const mattress = pool.add(
    meshes.roundedBox({
      width: BED.half.x * 2,
      height: BED.half.y * 2,
      depth: BED.half.z * 2,
      radius: BED.rounding,
      segments: 8,
    }),
  );
  const tuft = pool.add(
    meshes.roundedBox({ width: 0.29, height: 0.86, depth: 0.16, radius: 0.075, segments: 8 }),
  );
  const pillow = pool.add(cushion);
  const post = pool.add(meshes.cylinder({ radius: 1, height: 1, radialSegments: 24 }));
  const disc = pool.add(meshes.cylinder({ radius: 1, height: 1, radialSegments: 72 }));

  const cloth = instances.create(root, pool, { kind: Cloth, capacity: 16 });
  const wood = instances.create(root, pool, { kind: Wood, capacity: 16 });

  const at = BED.middle;
  cloth.add(mattress, { position: at, color: SHEET, wrinkle: 1 });
  for (let k = 0; k < 7; k++) {
    cloth.add(tuft, { position: [(k - 3) * 0.315, 0.12, -1.32], color: VELVET, wrinkle: 0.5 });
  }
  cloth.add(pillow, {
    position: [0, 0.12, -0.93],
    rotation: quat.fromEuler(0.34, 0.03, 0, 'xyz'),
    scale: [0.52, 0.13, 0.27],
    color: PILLOW,
    wrinkle: 1,
  });
  cloth.add(disc, {
    position: [0.2, FLOOR + 0.006, 1.7],
    scale: [1.9, 0.012, 1.1],
    color: RUG,
    wrinkle: 2,
  });
  wood.add(box, { position: [0, FLOOR - 0.05, 2], scale: [14, 0.1, 8], color: BOARDS });
  wood.add(box, {
    position: [0, FLOOR + 0.17, 0],
    scale: [BED.half.x * 2 + 0.08, 0.1, BED.half.z * 2 + 0.06],
    color: OAK,
  });
  for (const x of [-1, 1]) {
    for (const z of [-1, 1]) {
      wood.add(post, {
        position: [x * 0.96, FLOOR + 0.08, z * 1.12],
        scale: [0.045, 0.18, 0.045],
        color: OAK,
      });
    }
  }

  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  /** Height of the stuffing at `distance` inside the numerals, from 0 to 1. */
  const plump = (distance: number) => {
    'use gpu';
    const deep = std.saturate(-distance / STROKE);
    return std.sqrt(std.max(1 - (1 - deep) * (1 - deep), 0));
  };

  const Plaster = d.struct({ position: d.vec4f, world: d.vec3f });
  const wall = passes.drawing({
    label: 'wall',
    Vertex: Plaster,
    draw: (pass) => pass.draw(6),
    at: (vertexIndex) => {
      'use gpu';
      const x = d.f32(vertexIndex === 1 || vertexIndex === 2 || vertexIndex === 4);
      const y = d.f32(vertexIndex === 2 || vertexIndex === 4 || vertexIndex === 5);
      const world = d.vec3f(x * 16 - 8, FLOOR + y * 7, WALL);
      return Plaster({ position: cameras.toClip(world), world });
    },
    pixelOf: (vertex) => {
      'use gpu';
      const world = vertex.world;
      const p = (world.xy - d.vec2f(CLOCK.x, CLOCK.y)) / CLOCK.size;
      const near = numerals.distance(p);
      const soft = std.length(std.fwidth(p)) * 0.7;
      const step = d.f32(0.006);
      const slope =
        d.vec2f(
          numerals.distance(p + d.vec2f(step, 0)) - numerals.distance(p - d.vec2f(step, 0)),
          numerals.distance(p + d.vec2f(0, step)) - numerals.distance(p - d.vec2f(0, step)),
        ) /
        (2 * step);
      const cover = std.smoothstep(soft, -soft, near);
      const deep = std.saturate(-near / STROKE);
      const high = plump(near);
      const sun = shading.towardsSun();

      // The numerals' soft shadow on the wall and on each other
      let shade = d.f32(1);
      for (const k of std.range(1, 9)) {
        const lift = (d.f32(k) / 8) * (PLUMP / CLOCK.size);
        const way = p + (sun.xy / std.max(sun.z, 0.12)) * lift;
        const over = plump(numerals.distance(way)) * (PLUMP / CLOCK.size) - lift;
        const own = high * cover * (PLUMP / CLOCK.size);
        shade = std.min(shade, 1 - std.smoothstep(-0.02, 0.03, over - own));
      }
      const plaster = perlin2d.sample(world.xy * 2.2) * 0.05 + perlin2d.sample(world.xy * 11) * 0.02;
      const tilt = perlin2d.sample(world.xy * 30 + 7) * 0.035;
      let normal = std.normalize(d.vec3f(tilt, tilt * 0.7, 1));
      let color = PLASTER * (1 + plaster);
      let occlusion = 1 - 0.55 * std.exp(-std.max(near, 0) * 16);

      const label =
        (world.xy - d.vec2f(LABEL.x, LABEL.y)) * d.vec2f(1 / LABEL.width, -1 / LABEL.height) + 0.5;
      const within = std.all(std.gt(label, d.vec2f())) && std.all(std.lt(label, d.vec2f(1)));
      const inked = std.textureSampleLevel(
        page.$,
        smooth.$,
        d.vec2f(label.x, std.mix(ROWS_OF_PAGE.label[0], ROWS_OF_PAGE.label[1], label.y)),
        0,
      ).x;
      color = std.mix(color, STUFFED, inked * std.select(d.f32(0), 0.92, within));

      const bulge = std.normalize(
        d.vec3f(slope * ((1 - deep) / std.max(high, 0.25)) * 1.15, 1),
      );
      const crinkle = perlin2d.sample(p * 26) * 0.06 * (1 - deep);
      normal = std.normalize(std.mix(normal, bulge + d.vec3f(crinkle), cover));
      color = std.mix(color, STUFFED, cover);
      occlusion = std.mix(occlusion, 0.55 + 0.45 * high, cover);

      const point = shading.pointAt(
        d.vec3f(world.xy, world.z + high * cover * PLUMP),
        normal,
      );
      point.view = std.normalize(cameras.current.$.position - point.position);
      const material = shading.Material();
      material.color = d.vec3f(color);
      material.roughness = 0.85;
      material.occlusion = occlusion;
      const env = shading.settings();
      if (shading.occlusion.$ !== null) material.occlusion *= shading.occlusion.$(world);
      const ambient = shading.ambient.$(material, point);
      const direct = shading.direct(material, point) * shade;
      const glow = STUFFED * env.sunColor * (cover * 0.05 * env.sunIntensity);
      return d.vec4f(ambient + direct + glow, 1);
    },
  });

  return { drawings: [cloth.renderer(), wood.renderer(), wall], casters: [cloth.renderer(), wood.renderer()] };
}
