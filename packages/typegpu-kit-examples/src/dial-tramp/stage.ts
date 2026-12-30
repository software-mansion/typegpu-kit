// The studio around the toy: camera, light, shadows, focus and the final picture

import {
  ao,
  bloom,
  cameras,
  dof,
  environment,
  finish,
  lighting,
  passes,
  shading,
  targets,
  tone,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d, std, tgpu } from 'typegpu';
import { HEIGHT } from './layout.ts';
import { PAINT } from './palette.ts';

const SAMPLES = 4;
const HDR = 'rgba16float';
const SUN = [-0.55, 1, 0.42] as const;
/** The vertical field of view: a long lens, as for a small thing close by. */
export const FOV = 0.5;
/** The share of the picture's height that a point far out of focus blurs across. */
const LENS = { aperture: 0.22, limit: 0.012 };

/** Softboxes over a warm room, for gloss to reflect: where each hangs, its size and its light. */
const BOXES = [
  { towards: d.vec3f(-0.75, 0.75, 0.6), size: d.vec2f(0.42, 0.3), light: d.vec3f(5.2, 5, 4.8) },
  { towards: d.vec3f(0.9, 0.55, -0.35), size: d.vec2f(0.16, 0.7), light: d.vec3f(3, 3.2, 3.6) },
  { towards: d.vec3f(0.1, 0.16, -1), size: d.vec2f(0.9, 0.09), light: d.vec3f(2.6, 2.4, 2) },
].map(({ towards, ...box }) => {
  const front = std.normalize(towards);
  const right = std.normalize(std.cross(d.vec3f(0, 1, 0), front));
  return { ...box, front, right, up: std.cross(front, right) };
});

const room = (direction: d.v3f) => {
  'use gpu';
  const high = std.smoothstep(-0.25, 0.7, direction.y);
  let light = std.mix(PAINT.backdrop * 0.5, d.vec3f(0.34, 0.36, 0.42), high);
  for (const box of tgpu.unroll(BOXES)) {
    const ahead = std.dot(direction, box.front);
    const at =
      d.vec2f(std.dot(direction, box.right), std.dot(direction, box.up)) / std.max(ahead, 1e-3);
    const inside = std.smoothstep(d.vec2f(), d.vec2f(0.05), box.size - std.abs(at));
    if (ahead > 0) {
      light += box.light * (inside.x * inside.y);
    }
  }
  return light;
};

const Table = d.struct({ position: d.vec4f, world: d.vec3f });

/** A table without an end in the backdrop's colour, showing only what falls on it. */
const tableUnder = (occlusion: ao.Ao) =>
  passes.drawing({
    label: 'table',
    Vertex: Table,
    at: (vertexIndex) => {
      'use gpu';
      const corner = d.vec2f(
        std.select(-1, 1, vertexIndex === 1 || vertexIndex === 2 || vertexIndex === 4),
        std.select(-1, 1, vertexIndex === 2 || vertexIndex === 4 || vertexIndex === 5),
      );
      const world = d.vec3f(corner.x * 120, HEIGHT.table, corner.y * 120);
      return Table({ position: cameras.toClip(world), world });
    },
    pixelOf: (vertex) => {
      'use gpu';
      const point = shading.pointAt(vertex.world, d.vec3f(0, 1, 0));
      const sun = shading.sunShare(point);
      const open = occlusion.at(vertex.world);
      const shade = std.mix(d.vec3f(0.6, 0.4, 0.42), d.vec3f(1), sun * 0.85 + 0.15);
      return d.vec4f(PAINT.backdrop * shade * (std.mix(0.55, 1, open) * 1.12), 1);
    },
    draw(pass) {
      pass.draw(6);
    },
  });

export function createStage(root: Scope, surface: Surface) {
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 0, 0],
    distance: 24,
    pitch: 0.85,
    fov: FOV,
    near: 0.5,
    far: 160,
    pitchRange: [0.25, 1.45],
    distanceRange: [2, 120],
    damping: 9,
  });
  const screen = targets.create(root, surface, {
    colour: { format: HDR, samples: SAMPLES },
    depth: { format: 'depth24plus', samples: SAMPLES },
    hdr: { format: HDR, sampled: true },
  });
  const early = targets.create(root, surface, {
    depth: { format: 'depth32float', scale: 0.5, sampled: true },
  });
  const prepass = passes.create(root, { depth: early.depth, camera: view, label: 'prepass' });
  const occlusion = ao.create(root, {
    camera: view,
    depth: early.depth,
    settings: { radius: 0.75, power: 1.7 },
  });
  const table = tableUnder(occlusion);
  const sky = environment.create(root, { size: 128, settings: { intensity: 0.62 } });
  const light = lighting.create(root, {
    settings: { sunDirection: SUN, sunIntensity: 2.1, sunColor: [1, 0.93, 0.82] },
    shading: { ambient: sky.ambient, sunShadow: shading.softSun(0.07) },
    shadow: { extent: 24, size: 2048, format: 'depth32float' },
  });
  const around = sky.add(room);
  const scene = passes
    .create(root, {
      color: screen.colour,
      resolve: screen.hdr,
      depth: screen.depth,
      camera: view,
      clearColor: [PAINT.backdrop.x, PAINT.backdrop.y, PAINT.backdrop.z, 1],
      shared: [occlusion],
    })
    .pipe(light.inject())
    .pipe(sky.inject());
  const lens = dof.create(root, {
    camera: view,
    source: screen.hdr,
    depth: early.depth,
    rings: 3,
    settings: LENS,
  });
  const glow = bloom.create(root, { source: lens, settings: { threshold: 1.1 } });
  const final = finish.create(root, {
    format: surface.format,
    source: lens,
    glow,
    tone: tone.neutral,
    grade: (colour) => {
      'use gpu';
      const grey = std.dot(colour, d.vec3f(0.2126, 0.7152, 0.0722));
      return std.saturate(std.mix(d.vec3f(grey), colour, 1.13));
    },
    settings: { exposure: 1.08, vignette: 0.14, glowIntensity: 0.05 },
  });
  let lit = false;

  return {
    view,
    /** Shows drawings that also cast shadows. */
    add(...drawings: Parameters<typeof scene.add>) {
      scene.add(...drawings);
      prepass.add(...drawings);
      light.shadow.add(...drawings);
    },
    /** Shows drawings that cast none, such as the display's face. */
    addFlat(...drawings: Parameters<typeof scene.add>) {
      scene.add(...drawings);
    },
    addTable() {
      scene.add(table);
      prepass.add(table);
    },
    /** Sets the distance in focus, and how much of the full aperture is open, from 0 to 1. */
    focus(distance: number, open: number) {
      lens.settings.patch({ focus: distance, aperture: LENS.aperture * open });
    },
    record(frame: Frame) {
      if (!lit) sky.bake(frame, around);
      lit = true;
      light.shadow.record(frame);
      prepass.record(frame);
      occlusion.record(frame);
      scene.record(frame);
      lens.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
