// The icons, the phone and its plinth as they look: glazed ceramic, gold, and black glass that
// mirrors what stands on it

import {
  cameras,
  environment,
  materials,
  passes,
  shading,
  targets,
  type Surface,
} from '@typegpu/kit';
import { d, std, tgpu, type TgpuMutable, type TgpuRoot } from 'typegpu';
import { CELLS, cells, GLAZES, type Faces } from './faces.ts';
import { GLASS, GLASS_HALF, type ScreenUi } from './screen.ts';
import { createShells, PHONE_ROW } from './shells.ts';
import {
  COIN,
  COUNT,
  DOCK,
  type Kind,
  roundRect,
  shapes,
  THINGS,
  turned,
  type Bodies,
} from './stage.ts';

const { cream, gold, ink, lilac, mint, sky, tomato } = GLAZES;
/** The clay under each face's glaze, which its sides and back show. */
const CLAYS: Readonly<Record<Kind, d.v3f>> = {
  clock: ink,
  weather: d.vec3f(0.16, 0.45, 0.9),
  camera: cream,
  maps: mint,
  photos: d.vec3f(0.97, 0.42, 0.3),
  folder: d.vec3f(0.46, 0.6, 0.72),
  notes: cream,
  coin: gold,
  music: tomato,
  games: d.vec3f(0.72, 0.5, 0.46),
  dock: d.vec3f(0.86, 0.83, 0.78),
  phone: mint,
  browser: sky,
  chat: lilac,
  mail: d.vec3f(0.035, 0.036, 0.086),
};

const Skin = d.struct({
  /** Its cell in the atlas and how many it spans, none for a plain thing. */
  cell: d.vec4f,
  clay: d.vec3f,
  metal: d.f32,
  half: d.vec3f,
  rough: d.f32,
});

const Point = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  rim: d.f32,
  normal: d.vec3f,
  thing: d.f32,
  /** In the shape's own axes. */
  local: d.vec3f,
  own: d.vec3f,
});

export interface IconsOptions {
  readonly surface: Surface;
  readonly bodies: TgpuMutable<typeof Bodies>;
  readonly faces: Faces;
  readonly screen: ScreenUi;
}

export function createIcons(root: TgpuRoot, options: IconsOptions) {
  const { surface, faces, screen } = options;
  const shells = createShells(root);
  const bodies = options.bodies.buffer.as('readonly');
  const skins = root.createReadonly(
    d.arrayOf(Skin, COUNT),
    THINGS.map(({ kind }, k) => ({
      cell: cells[k],
      clay: CLAYS[kind],
      metal: k === COIN ? 1 : 0,
      half: shapes[k].half,
      rough: k === COIN ? 0.32 : k === DOCK ? 0.28 : 0.2,
    })),
  );
  const smooth = root.createSampler({
    minFilter: 'linear',
    magFilter: 'linear',
    mipmapFilter: 'linear',
    maxAnisotropy: 4,
  });
  /** What the glass mirrors, drawn from under it at half the resolution. */
  const mirror = targets.create(root, surface, {
    drawn: { format: 'rgba16float', scale: 0.5, samples: 4 },
    depth: { format: 'depth24plus', scale: 0.5, samples: 4 },
    color: { format: 'rgba16float', scale: 0.5, sampled: true },
  });

  const place = (vertexIndex: number, flip: number) => {
    'use gpu';
    const vertex = shells.vertices.$[vertexIndex];
    const thing = d.u32(vertex.thing);
    let world = d.vec3f(vertex.position);
    let normal = d.vec3f(vertex.normal);
    if (thing < COUNT) {
      const body = bodies.$[thing];
      world = body.position + turned(body.turn, world);
      normal = turned(body.turn, normal);
    }
    return Point({
      position: cameras.toClip(world * d.vec3f(1, flip, 1)),
      world,
      rim: vertex.rim,
      normal,
      thing: vertex.thing,
      local: vertex.position,
      own: vertex.normal,
    });
  };

  /** A thing's glaze, bent by how far its face stands out, lit from `eye`'s side. */
  const glazed = (at: d.InferGPU<typeof Point>, eye: d.v3f) => {
    'use gpu';
    const thing = std.min(d.u32(at.thing + 0.5), COUNT - 1);
    const skin = Skin(skins.$[thing]);
    // Each has its face on both sides
    const turnedSide = std.select(d.f32(1), -1, at.own.z < 0);
    const p = (at.local.xy * d.vec2f(turnedSide, 1)) / skin.half.xy;
    const reach = d.vec2f(skin.cell.z, 1);
    const uv = (skin.cell.xy + (p * d.vec2f(0.5, -0.5) + 0.5) * reach) / CELLS;
    const across = std.dpdx(uv);
    const down = std.dpdy(uv);
    let color = d.vec3f(skin.clay);
    let normal = std.normalize(at.normal);
    let rough = d.f32(skin.rough);
    if (skin.cell.w > 0 && std.abs(at.own.z) > 0.3) {
      const face = std.textureSampleGrad(faces.sheet.$, smooth.$, uv, across, down);
      const step = 0.0035;
      const right = std.textureSampleGrad(
        faces.sheet.$,
        smooth.$,
        uv + d.vec2f(step, 0),
        across,
        down,
      ).w;
      const above = std.textureSampleGrad(
        faces.sheet.$,
        smooth.$,
        uv - d.vec2f(0, step),
        across,
        down,
      ).w;
      const body = bodies.$[thing];
      const slope = d.vec2f(face.w - right, face.w - above) * 0.75;
      const flat = std.smoothstep(0.3, 0.9, std.abs(at.own.z));
      normal = std.normalize(
        normal + turned(body.turn, d.vec3f(slope * d.vec2f(turnedSide, 1) * flat, 0)),
      );
      color = std.mix(color, face.xyz, flat);
      if (skin.metal > 0) rough = std.mix(0.3, 0.16, face.w);
    }
    const point = shading.pointAt(at.world, normal);
    point.view = std.normalize(eye - at.world);
    const glaze = materials.glossy(color, rough);
    glaze.metallic = skin.metal;
    let lit = shading.shade(glaze, point);
    // A little light runs under the glaze, so the clay never looks flat
    // and gold keeps some of the room where it would mirror only black glass
    lit += color * std.mix(0.05, 0.09, skin.metal);
    // Gold that mirrors the sun would drown the picture in glow
    return std.min(lit, d.vec3f(2.6));
  };

  const drawing = passes.drawing({
    label: 'icons',
    Vertex: Point,
    indices: shells.indices,
    at: (vertexIndex) => {
      'use gpu';
      return place(vertexIndex, 1);
    },
    pixelOf: (at) => {
      'use gpu';
      const eye = cameras.current.$.position;
      const lit = glazed(at, eye);
      if (at.thing < COUNT - 0.5) return d.vec4f(lit, 1);

      const point = shading.pointAt(at.world, at.normal);
      if (at.thing > PHONE_ROW + 0.5) {
        const stone = materials.matte(d.vec3f(0.55, 0.3, 0.2));
        return d.vec4f(shading.shade(stone, point), 1);
      }
      // Metal round the edge, then glass
      const spot = at.world.xz;
      const inset = roundRect(spot, GLASS_HALF, GLASS.corner);
      const lens =
        std.length(std.max(std.abs(spot - d.vec2f(0, -0.79)) - d.vec2f(0.045, 0), d.vec2f())) -
        0.026;
      const frame = materials.metal(d.vec3f(0.72, 0.62, 0.52), 0.3);
      const steel = shading.shade(frame, point);
      // Four taps round off the steps of its lower resolution
      let mirrored = d.vec4f();
      for (const x of tgpu.unroll([-1, 1])) {
        for (const y of tgpu.unroll([-1, 1])) {
          const spread = (at.position.xy + d.vec2f(x, y)) / passes.viewport.$.size;
          mirrored += std.textureSampleLevel(mirror.color.$, smooth.$, spread, 0) * 0.25;
        }
      }
      const facing = std.saturate(std.dot(point.normal, point.view));
      const fresnel = 0.06 + 0.94 * std.pow(1 - facing, 5);
      let around = environment.reflection(std.reflect(point.view * -1, point.normal), 0.04);
      around = around * (0.45 * (1 - mirrored.w)) + mirrored.xyz;
      let open = d.f32(1);
      if (shading.occlusion.$ !== null) open = shading.occlusion.$(at.world);
      const lamp = screen.lightAt(spot) * std.smoothstep(-0.001, 0.001, lens);
      const glass = lamp * std.mix(0.4, 1, open) + around * (fresnel * 1.9);
      const inside = std.smoothstep(0.001, -0.001, inset) * d.f32(at.own.y > 0.5);
      return d.vec4f(std.mix(steel, glass, inside), 1);
    },
    draw: (pass) => pass.drawIndexed(shells.count),
  });

  /** The same things upside down under the glass. */
  const mirrored = passes.drawing({
    label: 'mirror',
    Vertex: Point,
    indices: shells.indices,
    at: (vertexIndex) => {
      'use gpu';
      return place(vertexIndex, -1);
    },
    cutout: (at) => {
      'use gpu';
      return at.world.y < 0 || at.thing > COUNT - 0.5;
    },
    pixelOf: (at) => {
      'use gpu';
      const eye = cameras.current.$.position * d.vec3f(1, -1, 1);
      // It fades with height, as a polished screen's reflection does
      const facing = std.dot(std.normalize(at.normal), std.normalize(eye - at.world));
      const seen = std.exp(-at.world.y * 2.2);
      const rim = std.smoothstep(0.1, 0.45, facing);
      return d.vec4f(std.min(glazed(at, eye), d.vec3f(1.6)) * (seen * rim), seen);
    },
    draw: (pass) => pass.drawIndexed(shells.parts[PHONE_ROW].first),
  });

  return { drawing, mirrored, mirror };
}

export type Icons = ReturnType<typeof createIcons>;
