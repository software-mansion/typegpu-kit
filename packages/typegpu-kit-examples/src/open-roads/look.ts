import {
  ao,
  bloom,
  finish,
  lighting,
  passes,
  pipelines,
  shading,
  taa,
  targets,
  type cameras,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import type { Inject } from '@typegpu/kit/inject';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import { time } from './palette.ts';
import { AIR, NIGHT_AIR } from './sky.ts';

/** How much of the air's colour each unit of distance adds. */
const HAZE = 0.0013;
/** The sun and the sky by day, and the moon's at night. */
const DAY = {
  sunColor: [1, 0.86, 0.66],
  sunIntensity: 2,
  skyTop: [0.42, 0.55, 0.78],
  skyBottom: [0.2, 0.18, 0.15],
  skyIntensity: 0.7,
  fogColor: AIR,
} as const;
const NIGHT = {
  sunColor: [0.62, 0.74, 1],
  sunIntensity: 0.55,
  skyTop: [0.2, 0.26, 0.4],
  skyBottom: [0.085, 0.085, 0.11],
  skyIntensity: 0.72,
  fogColor: NIGHT_AIR,
} as const;
const GLOW = { day: 0.12, night: 0.34 };

/** The gaps the occlusion darkens, in tiles. */
const CREASE = 0.5;

const occludedSky = (material: shading.Material, point: shading.Point) => {
  'use gpu';
  const open = shading.Material(material);
  open.occlusion *= ao.at(point.position);
  return shading.hemisphere(open, point);
};

/** Clouds nobody sees, whose shadows drift over the land: how wide, how fast and how dark. */
const CLOUDS = { scale: 0.021, drift: d.vec2f(0.012, 0.007), shade: 0.5 };

/** Keeps some of the sun in its shadows, as the pale ground around would. */
const softened = (point: shading.Point) => {
  'use gpu';
  const cover = perlin2d.sample(point.position.xz * CLOUDS.scale + CLOUDS.drift * time.$);
  const sun = 1 - std.smoothstep(0.06, 0.24, cover) * CLOUDS.shade;
  return std.mix(0.12, 1, shading.sunShadowed(point)) * sun;
};

/** The lighting and every pass from the prepass to the canvas, seen through `view`. */
export function createLook(
  root: TgpuRoot,
  surface: Surface,
  view: cameras.OrbitCamera,
  fills: Inject,
) {
  const early = targets.create(root, surface, {
    depth: { format: 'depth32float', scale: 0.5, sampled: true },
  });
  const prepass = passes
    .create(root, { depth: early.depth, camera: view, label: 'prepass' })
    .pipe(fills);
  const occlusion = ao.create(root, {
    camera: view,
    depth: early.depth,
    settings: { radius: CREASE, power: 2 },
  });
  const light = lighting.create(root, {
    settings: {
      sunDirection: [-0.8, 0.5, 0.45],
      ...DAY,
      fogDensity: HAZE,
    },
    shading: { ambient: occludedSky, sunShadow: softened },
    shadow: { extent: 128, size: 4096, filter: 9 },
  });

  const screen = targets.create(root, surface, {
    hdr: { format: 'rgba16float', sampled: true },
    motion: { format: 'rg16float', sampled: true },
    depth: { format: 'depth24plus', sampled: true },
  });
  const aa = taa.create(root, {
    source: screen.hdr,
    motion: screen.motion,
    depth: screen.depth,
    camera: view,
  });
  const scene = passes
    .create(root, {
      color: screen.hdr,
      depth: screen.depth,
      camera: view,
      outputs: { motion: { target: screen.motion, write: taa.motion } },
      jitter: aa.jitter,
      shared: [occlusion],
      clearColor: [AIR.x, AIR.y, AIR.z, 1],
    })
    .pipe(fills)
    .beneath(light.inject());
  const glow = bloom.create(root, { source: aa });
  const final = finish.create(root, {
    format: surface.format,
    source: aa,
    glow,
    settings: { glowIntensity: GLOW.day },
  });

  const shapes: passes.Drawn[] = [];
  const casters: passes.Drawn[] = [];
  const drawn: passes.Drawn[] = [];

  return {
    light,

    prepass,
    scene,
    /** What each frame draws: every shape in the prepass, the scene and the shadow. */
    shapes,
    drawn,
    casters,

    initAsync: () => pipelines.compile([prepass, occlusion, light, scene, aa, glow, final]),

    /** Turns day into night, at `dark` from 0 to 1. */
    darken(dark: number) {
      const between = (day: number, night: number) => day + (night - day) * dark;
      const blend = (day: readonly number[], night: readonly number[]) =>
        [0, 1, 2].map((i) => between(day[i], night[i])) as [number, number, number];
      light.settings.patch({
        sunColor: blend(DAY.sunColor, NIGHT.sunColor),
        sunIntensity: between(DAY.sunIntensity, NIGHT.sunIntensity),
        skyTop: blend(DAY.skyTop, NIGHT.skyTop),
        skyBottom: blend(DAY.skyBottom, NIGHT.skyBottom),
        skyIntensity: between(DAY.skyIntensity, NIGHT.skyIntensity),
        fogColor: blend(DAY.fogColor, NIGHT.fogColor),
      });
      final.settings.patch({ glowIntensity: between(GLOW.day, GLOW.night) });
    },

    /** Draws the frame. The shadows hold unless something `stirred`. */
    record(frame: Frame, stirred: boolean) {
      early.fit();
      screen.fit();
      light.shadow.record(frame, casters, { redraw: () => stirred });
      prepass.record(frame, shapes);
      occlusion.record(frame);
      scene.record(frame, drawn);
      aa.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },

    destroy() {
      for (const made of [scene, prepass, light, glow, aa, occlusion, screen, early]) {
        made.destroy();
      }
    },
  };
}
