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
  tone,
  type cameras,
  type Frame,
  type instances,
  type Surface,
} from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';

/** The stages of the look. Each turns off without rebuilding anything. */
export interface Stages {
  shadows: boolean;
  occlusion: boolean;
  taa: boolean;
  bloom: boolean;
}

export interface LookOptions {
  /** How far the sun's shadow reaches, a little past the farthest prop the view shows. */
  readonly far: number;
  /** The size of the gaps the occlusion darkens, in world units. */
  readonly crease: number;
  readonly light: Partial<d.InferInput<typeof lighting.Settings>>;
  /** The stages that run, read every frame. */
  readonly stages: Stages;
}

/** Cools the shadows and warms the lights after the tone curve. */
const dusk = (color: d.v3f, _uv: d.v2f) => {
  'use gpu';
  const light = std.saturate(tone.luminance(color) * 2);
  return color * std.mix(d.vec3f(0.84, 0.93, 1.14), d.vec3f(1.02, 1, 0.96), light);
};

/** The lighting and every pass from the prepass to the canvas, seen through `view`. */
export function createLook(
  root: TgpuRoot,
  surface: Surface,
  view: cameras.OrbitCamera,
  options: LookOptions,
) {
  const { stages } = options;
  // Half-resolution depth of the solid props, drawn first for the occlusion to read
  const early = targets.create(root, surface, {
    depth: { format: 'depth32float', scale: 0.5, sampled: true },
  });
  const prepass = passes.create(root, { depth: early.depth, camera: view });
  const occlusion = ao.create(root, {
    camera: view,
    depth: early.depth,
    settings: { radius: options.crease, power: 3 },
    enabled: () => stages.occlusion,
  });
  const light = lighting.create(root, {
    shadow: {
      eye: view,
      cascades: 2,
      far: options.far,
      filter: 9,
      enabled: () => stages.shadows,
    },
  });
  light.settings.patch(options.light);

  const screen = targets.create(root, surface, {
    hdr: { format: 'rgba16float', sampled: true },
    depth: { format: 'depth24plus', sampled: true },
  });
  const aa = taa.create(root, {
    source: screen.hdr,
    depth: screen.depth,
    camera: view,
    enabled: () => stages.taa,
  });
  const scene = passes
    .create(root, {
      color: screen.hdr,
      depth: screen.depth,
      camera: view,
      jitter: aa.jitter,
      shared: [occlusion],
    })
    .beneath(light.inject());
  const glow = bloom.create(root, { source: aa, enabled: () => stages.bloom });
  const final = finish.create(root, {
    format: surface.format,
    source: aa,
    glow,
    grade: dusk,
    settings: { glowIntensity: 0.2 },
  });

  const shapes: passes.Drawn[] = [];
  const casters: passes.Drawn[] = [];
  const drawn: passes.Drawn[] = [];

  return {
    light,

    /** Draws `renderer` in the prepass, the sun's shadow and the scene. */
    add(renderer: instances.Renderer) {
      shapes.push(prepass.add(renderer));
      casters.push(light.shadow.add(renderer));
      drawn.push(scene.add(renderer));
    },

    initAsync: () => pipelines.compile([prepass, occlusion, light, scene, aa, glow, final]),

    record(frame: Frame) {
      early.fit();
      screen.fit();
      light.shadow.record(frame, casters); // a depth pass per cascade
      if (stages.occlusion) prepass.record(frame, shapes);
      occlusion.record(frame); // reads the prepass
      scene.record(frame, drawn); // reads the shadow and the occlusion
      aa.record(frame);
      glow.record(frame); // reads TAA's picture
      final.record(frame, surface.view(frame));
    },

    destroy() {
      scene.destroy();
      prepass.destroy();
      light.destroy();
      glow.destroy();
      aa.destroy();
      occlusion.destroy();
      screen.destroy();
      early.destroy();
    },
  };
}
