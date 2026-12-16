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
import { std, type d, type TgpuRoot } from 'typegpu';

type Vertex = passes.Drawing['Vertex'];
interface Lit {
  readonly color: d.v4f;
}

/** The table's surroundings, linear. */
const BACKDROP = [0.028, 0.036, 0.055, 1] as const;
/** The gaps the occlusion darkens, in tiles. */
const CREASE = 0.5;

const occludedSky = (material: shading.Material, point: shading.Point) => {
  'use gpu';
  return shading.hemisphere(material, point) * ao.at(point.position);
};

/** Keeps some of the sun in its shadows, as the pale ground around would. */
const softened = (point: shading.Point) => {
  'use gpu';
  return std.mix(0.12, 1, shading.sunShadowed(point));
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
    .create(root, early, { depth: passes.depth }, { label: 'prepass' })
    .pipe(view.inject())
    .pipe(fills);
  const occlusion = ao.create(root, view, {
    depth: () => early.textures.depth,
    temporal: true,
    settings: { radius: CREASE, power: 2 },
  });
  const light = lighting.create(root, {
    settings: {
      sunDirection: [-0.75, 0.62, 0.5],
      sunColor: [1, 0.9, 0.74],
      sunIntensity: 1.7,
      skyTop: [0.42, 0.55, 0.78],
      skyBottom: [0.2, 0.18, 0.15],
      skyIntensity: 0.7,
    },
    shading: { ambient: occludedSky, sunShadow: softened },
    shadow: { extent: 128, size: 4096, filter: 9 },
  });

  const screen = targets.create(root, surface, {
    hdr: { format: 'rgba16float', sampled: true },
    depth: { format: 'depth24plus', sampled: true },
  });
  const aa = taa.create(root, {
    source: () => screen.textures.hdr,
    depth: () => screen.textures.depth,
    camera: view,
  });
  const scene = passes
    .create(
      root,
      screen,
      { hdr: passes.color, depth: passes.depth },
      { jitter: aa.jitter, shared: { ao: occlusion.part }, clear: [...BACKDROP] },
    )
    .pipe(view.inject())
    .pipe(fills)
    .beneath(light.inject());
  const glow = bloom.create(root, { source: aa });
  const final = finish.create(root, {
    format: surface.format,
    source: aa,
    glow,
    settings: { glowIntensity: 0.12 },
  });

  const shapes: passes.Drawn[] = [];
  const casters: passes.Drawn[] = [];
  const drawn: passes.Drawn[] = [];

  return {
    light,

    /** Draws `drawing` in the prepass and the scene. */
    add<V extends Vertex, P extends Lit>(drawing: passes.Drawing<V, P>) {
      shapes.push(prepass.add(drawing));
      drawn.push(scene.add(drawing));
    },
    cast<V extends Vertex, P extends Lit>(drawing: passes.Drawing<V, P>) {
      casters.push(light.shadow.add(drawing));
    },

    initAsync: () => pipelines.compile([prepass, occlusion, light, scene, aa, glow, final]),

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
