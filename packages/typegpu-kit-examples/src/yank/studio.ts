// The studio: a seamless backdrop, its softboxes, and the light every surface here shares

import {
  cameras,
  environment,
  lighting,
  passes,
  shading,
  type Frame,
  type Inject,
} from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { FLOOR } from './stage.ts';
import type { Verdict } from './verdict.ts';
import { SETS, WALLPAPERS } from './wallpapers.ts';

/** The key light: a big softbox behind the phone, to the left, its size as an angle across. */
export const KEY = {
  direction: [-0.62, 0.74, -0.32] as [number, number, number],
  color: [1, 0.93, 0.84] as [number, number, number],
  intensity: 1.6,
  angle: 0.1,
};

/** The softboxes: which way each hangs, half its width and height there, and its light. */
const PANELS = [
  { towards: d.vec3f(-0.62, 0.74, -0.42), size: d.vec2f(0.42, 0.28), light: d.vec3f(5, 4.6, 4.1) },
  { towards: d.vec3f(0.9, 0.42, 0.25), size: d.vec2f(0.14, 0.75), light: d.vec3f(2.6, 2.9, 3.5) },
  { towards: d.vec3f(-0.75, 0.3, 0.75), size: d.vec2f(0.1, 0.5), light: d.vec3f(2.4, 2, 1.7) },
  { towards: d.vec3f(0.12, 0.62, 0.9), size: d.vec2f(0.75, 0.24), light: d.vec3f(1.9, 1.75, 1.55) },
  // A card low in front, which the coin's upright face mirrors
  { towards: d.vec3f(0.1, -0.6, 0.8), size: d.vec2f(0.7, 0.34), light: d.vec3f(1.5, 1.3, 1.05) },
].map(({ towards, ...panel }) => {
  const front = std.normalize(towards);
  const right = std.normalize(std.cross(d.vec3f(0, 1, 0), front));
  return { ...panel, front, right, up: std.cross(front, right) };
});

/** What the backdrop passes through between two colours. */
const PALE = d.vec3f(1.05, 0.95, 0.84);

const room = (direction: d.v3f) => {
  'use gpu';
  let light = std.mix(
    d.vec3f(0.2, 0.13, 0.1),
    d.vec3f(0.34, 0.33, 0.35),
    std.smoothstep(-0.5, 0.7, direction.y),
  );
  for (const panel of tgpu.unroll(PANELS)) {
    const ahead = std.dot(direction, panel.front);
    const at = d.vec2f(std.dot(direction, panel.right), std.dot(direction, panel.up));
    const inside = std.smoothstep(
      d.vec2f(),
      d.vec2f(0.09),
      panel.size - std.abs(at / std.max(ahead, 1e-3)),
    );
    if (ahead > 0) light += panel.light * (inside.x * inside.y);
  }
  return light;
};

/** What the wallpaper sets for the whole picture, eased from one to the next. */
export const Set = d.struct({
  low: d.vec3f,
  /** The wallpaper on the cloth, an index in `WALLPAPERS`. */
  wallpaper: d.f32,
  high: d.vec3f,
  /** How rough the cloth is, and how strong its sheen. */
  rough: d.f32,
  print: d.vec3f,
  sheen: d.f32,
  reverse: d.vec3f,
  /** The size of the weave's threads, over a satin's. */
  weave: d.f32,
  /** The verdict's letters on the backdrop. */
  letters: d.vec3f,
});

export function createStudio(root: TgpuRoot, verdict: Verdict) {
  const sky = environment.create(root, { size: 128, settings: { intensity: 0.56 } });
  const light = lighting.create(root, {
    shadow: { extent: 3.4, size: 2048, reach: 3, center: [0, -0.15, 0], format: 'depth32float' },
    shading: { ambient: sky.ambient, sunShadow: shading.softSun(KEY.angle, 16) },
    settings: {
      sunDirection: KEY.direction,
      sunColor: KEY.color,
      sunIntensity: KEY.intensity,
    },
  });
  const source = sky.add(room);
  const { low, high, print, reverse, letters } = SETS[WALLPAPERS[0]];
  const set = root.createUniform(Set, {
    low,
    high,
    print,
    reverse,
    letters,
    wallpaper: 0,
    rough: 0.5,
    sheen: 1,
    weave: 1,
  });

  /** The backdrop's light at a pixel: a pool of light behind the phone, falling off upwards. */
  const backdropAt = (pixel: d.v2f) => {
    'use gpu';
    const uv = pixel / passes.viewport.$.size;
    const off = (uv - d.vec2f(0.46, 0.66)) * d.vec2f(1.1, 1.35);
    const pool = std.exp(-std.dot(off, off) * 2.6);
    const glow = std.mix(set.$.high, set.$.low, pool) * std.mix(0.62, 1.05, pool);
    return verdict.over(glow, pixel, set.$.letters);
  };

  const backdrop = passes.drawing({
    ...passes.fullScreen,
    at: (vertexIndex) => {
      'use gpu';
      const corner = passes.fullScreen.at(vertexIndex, 0);
      corner.position.z = cameras.farDepth();
      return corner;
    },
    label: 'backdrop',
    only: 'color',
    depthStencil: { depthCompare: 'less-equal', depthWriteEnabled: false },
    pixelOf: (corner) => {
      'use gpu';
      return d.vec4f(backdropAt(corner.position.xy), 1);
    },
  });

  const Ground = d.struct({ position: d.vec4f, world: d.vec3f });
  /** The floor, only as the shade that falls on the backdrop. */
  const floor = passes.drawing({
    label: 'floor',
    Vertex: Ground,
    at: (vertexIndex) => {
      'use gpu';
      const corner = d.vec2f(d.f32(vertexIndex & 1), d.f32((vertexIndex >>> 1) & 1)) * 2 - 1;
      const world = d.vec3f(corner.x * 9, FLOOR, corner.y * 9);
      return Ground({ position: cameras.toClip(world), world });
    },
    primitive: { topology: 'triangle-strip' },
    pixelOf: (ground) => {
      'use gpu';
      const point = shading.pointAt(ground.world, d.vec3f(0, 1, 0));
      let open = d.f32(1);
      if (shading.occlusion.$ !== null) open = shading.occlusion.$(ground.world);
      const lit = std.mix(0.42, 1, shading.sunShare(point));
      const shade = std.pow(d.vec3f(lit * std.mix(0.35, 1, open)), d.vec3f(0.85, 1.05, 1.15));
      return d.vec4f(backdropAt(ground.position.xy) * shade, 1);
    },
    draw: (pass) => pass.draw(4),
  });

  const fill: Inject = (cfg) => cfg.pipe(light.inject()).pipe(sky.inject());
  let baked = false;
  /** The wallpaper the backdrop is easing to, from the one before, and how far it has come. */
  let to = 0;
  let from = 0;
  let come = 1;

  return {
    light,
    set,
    fill,
    backdrop,
    floor,
    /** Dresses the picture for wallpaper `which`, its cloth as rough, glossy and coarse as given. */
    dress(which: number, look: { rough: number; sheen: number; weave: number }) {
      if (which !== to) {
        from = to;
        to = which;
        come = 0;
      }
      const { print: ink, reverse: back, letters: lettering } = SETS[WALLPAPERS[which]!];
      set.patch({ print: ink, reverse: back, letters: lettering, wallpaper: which, ...look });
    },
    /** Eases the backdrop on by `dt` seconds, through a paler light than either end. */
    ease(dt: number) {
      if (come === 1) return;
      come = Math.min(come + dt / 1.1, 1);
      const t = come * come * (3 - 2 * come);
      const pale = 0.8 * Math.sin(t * Math.PI);
      const a = SETS[WALLPAPERS[from]!];
      const b = SETS[WALLPAPERS[to]!];
      const between = (x: d.v3f, y: d.v3f) => std.mix(std.mix(x, y, t), PALE, pale);
      set.patch({ low: between(a.low, b.low), high: between(a.high, b.high) });
    },
    /** Bakes the softboxes into reflections in the first frame. */
    bake(frame: Frame) {
      if (baked) return;
      baked = true;
      sky.bake(frame, source);
    },
  };
}

export type Studio = ReturnType<typeof createStudio>;
