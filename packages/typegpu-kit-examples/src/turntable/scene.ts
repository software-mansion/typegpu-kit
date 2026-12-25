import {
  cameras,
  environment,
  finish,
  instances,
  lighting,
  materials,
  meshPool,
  owner,
  passes,
  pipelines,
  shading,
  targets,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import * as splats from '@typegpu/kit/splats';
import { srgbToLinear } from '@typegpu/color';
import { d, std, type TgpuRoot } from 'typegpu';
import { quatn, vec3n } from 'wgpu-matrix';
import type { Loaded } from '../assets.ts';
import type { Settings } from '../settings.ts';
import type { PickedFile } from '../ui.ts';
import type { assets } from './assets.ts';
import captureMeta from './capture/meta.json';

export interface TurntableOptions extends Loaded<typeof assets> {
  readonly count?: number;
}

type V3 = [number, number, number];
type UpAxis = keyof typeof UPS;

const UPS = {
  '+Y': [0, 1, 0],
  '-Y': [0, -1, 0],
  '+Z': [0, 0, 1],
  '-Z': [0, 0, -1],
  '+X': [1, 0, 0],
  '-X': [-1, 0, 0],
} satisfies Record<string, V3>;
const AXES = Object.keys(UPS) as UpAxis[];

/** The tallest and widest a scan stands on the turntable, in world units. */
const STAND = { tall: 0.92, wide: 1.12 };

const paint = (r: number, g: number, b: number) => srgbToLinear(d.vec3f(r, g, b));
const SLATE = materials.glossy(paint(0.22, 0.226, 0.236), 0.56);
const PEDESTAL = materials.glossy(paint(0.085, 0.09, 0.1), 0.58);
const COLLAR = materials.metal(paint(0.42, 0.43, 0.46), 0.38);

const StudioUniform = d.struct({
  foot: d.vec3f,
  height: d.f32,
  up: d.vec3f,
  shown: d.f32,
  relight: d.f32,
});

/** A quiet charcoal gradient, so ivory, chrome and painted scans hold the eye. */
const studioSky = (dir: d.v3f) => {
  'use gpu';
  const y = std.clamp(dir.y, -1, 1);
  const above = std.mix(
    d.vec3f(0.068, 0.072, 0.082),
    d.vec3f(0.026, 0.03, 0.038),
    std.smoothstep(-0.04, 0.65, y),
  );
  return std.mix(d.vec3f(0.022, 0.024, 0.028), above, std.smoothstep(-0.35, 0.06, y));
};

/** Toward the key light, 0.72 rad up, at an azimuth in degrees. */
const sunAt = (degrees: number): V3 => {
  const rad = (degrees * Math.PI) / 180;
  return [Math.sin(rad) * Math.cos(0.72), Math.sin(0.72), Math.cos(rad) * Math.cos(0.72)];
};

/** Stands a scan upright on the plinth (`y = 0`), sized by its `coreBounds`. */
function fitTo({ min, max }: splats.Bounds, axis: UpAxis) {
  const up = UPS[axis];
  const middle = min.map((low, i) => (low + max[i]) / 2);
  const half = min.map((low, i) => Math.max((max[i] - low) / 2, 1e-4));
  const tall = Math.abs(vec3n.dot(half, up));
  const wide = Math.max(...half.map((side, i) => (up[i] ? 0 : side)));
  const size = Math.min(STAND.tall / (2 * tall), STAND.wide / (2 * wide));
  const rotation = axis === '-Y' ? [1, 0, 0, 0] : quatn.rotationTo(up, [0, 1, 0]);
  const foot = vec3n.addScaled(middle, up, -tall) as V3;
  const position = vec3n.scale(vec3n.transformQuat(foot, rotation), -size) as V3;
  return {
    up,
    foot,
    height: 2 * tall,
    worldHeight: 2 * tall * size,
    settings: {
      size,
      rotation: d.vec4f(...(rotation as [number, number, number, number])),
      position: d.vec3f(...position),
    },
  };
}

/**
 * A 47.8k-Gaussian SH3 cash register, or any dropped `.ply`, `.spz`, `.splat` or `.sog`, on a
 * slate plinth it casts its shadow onto, relit by `shade` and swept in by `edit`.
 */
export async function createScene(root: TgpuRoot, surface: Surface, options: TurntableOptions) {
  const own = owner();
  const screen = own(
    targets.create(root, surface, {
      scene: { format: 'rgba16float', samples: 4 },
      resolved: { format: 'rgba16float', sampled: true },
      depth: { format: 'depth24plus', samples: 4 },
    }),
  );

  const values = {
    lightAngle: 58,
    relight: 0.45,
    splatScale: 1,
    orientation: '-Z' as UpAxis,
  };

  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 0.44, 0.02],
    distance: 2.65 * Math.max(1, (0.78 * surface.height) / surface.width),
    yaw: 0.52,
    pitch: 0.3,
    fov: 0.46,
    near: 0.05,
    far: 40,
    pitchRange: [0.06, 1.38],
    distanceRange: [0.95, 5.2],
  });

  const light = own(
    lighting.create(root, {
      shadow: { extent: 2.2, reach: 3.2, size: 1024, filter: 9 },
      settings: {
        sunDirection: sunAt(values.lightAngle),
        sunColor: [1, 0.94, 0.86],
        sunIntensity: 2.35,
        skyTop: [0.34, 0.38, 0.46],
        skyBottom: [0.09, 0.09, 0.1],
        skyIntensity: 0.9,
      },
    }),
  );

  const scenePass = own(
    passes
      .create(root, {
        label: 'turntable',
        camera: view,
        color: screen.scene,
        resolve: screen.resolved,
        depth: screen.depth,
      })
      .pipe(light.inject()),
  );

  // A slate plinth that takes the splats' shadow: top, rim and base
  const pool = own(meshPool.create(root, { capacity: 16 }));
  const plinth = own(instances.create(root, pool, { capacity: 4 }));
  const parts = [
    [0.96, 0.08, -0.04, SLATE],
    [0.82, 0.36, -0.26, PEDESTAL],
    [0.966, 0.012, -0.012, COLLAR],
  ] as const;
  const shapes = parts.map(([radius, height]) =>
    pool.add(meshes.cylinder({ radius, height, radialSegments: 64 })),
  );
  for (const i of [0, 2, 1]) {
    const [, , y, material] = parts[i]!;
    plinth.add(shapes[i]!, { position: [0, y, 0], ...material });
  }
  plinth.flush();

  const plinthRenderer = plinth.renderer();
  const backdrop = environment.background(studioSky);

  const final = finish.create(root, {
    format: surface.format,
    source: screen.resolved,
    tone: null,
    settings: { vignette: 0.18 },
  });

  const studioUni = root.createUniform(StudioUniform);

  const bundledData = () => {
    const { meansL, meansU, quats, scales, sh0, centroids, labels } = options.capture;
    const count = Math.min(captureMeta.count, meansL.width * meansL.height);
    const hasSh = centroids.width > 1;
    return splats.readSog(
      { ...captureMeta, count },
      { meansL, meansU, quats, scales, sh0, ...(hasSh && { shN: { centroids, labels } }) },
      {
        ...(options.count !== undefined && { maxCount: options.count }),
        ...(!hasSh && { degree: 0 }),
      },
    );
  };

  const stand = async (capture: splats.Data, axis: UpAxis, isBundled: boolean) => {
    const its = owner();
    let ok = false;
    try {
      const fit = fitTo(capture.bounds, axis);
      const cloud = its(
        splats.create(root, capture, {
          label: isBundled ? 'register' : 'custom-scan',
          settings: { ...fit.settings, splatScale: values.splatScale },
          edit: (splat) => {
            'use gpu';
            const u = studioUni.$;
            const out = splats.Splat(splat);
            if (u.shown < 0.999) {
              const share = std.saturate(std.dot(splat.position - u.foot, u.up) / u.height);
              const grown = std.smoothstep(share * 0.72, share * 0.72 + 0.28, u.shown);
              out.scale = splat.scale * (0.1 + 0.9 * grown);
              out.opacity = splat.opacity * std.smoothstep(0, 0.25, grown);
            }
            return out;
          },
          shade: (splat, point) => {
            'use gpu';
            const u = studioUni.$;
            const key = std.saturate(std.dot(point.normal, shading.towardsSun()) * 0.65 + 0.35);
            const studio = d.vec3f(0.66, 0.69, 0.76) + d.vec3f(0.42, 0.37, 0.3) * key;
            return splat.color * std.mix(d.vec3f(1), studio, u.relight);
          },
        }),
      );
      const casters = { drawings: [plinthRenderer, cloud.drawing] };
      const drawn = { drawings: [plinthRenderer, backdrop, cloud.drawing] };
      light.shadow.add(...casters.drawings);
      scenePass.add(...drawn.drawings);
      its(() => light.shadow.remove(cloud.drawing));
      its(() => scenePass.remove(cloud.drawing));
      await Promise.all([pipelines.compile(its), pipelines.compile([light, scenePass])]);
      ok = true;
      const { bounds } = capture;
      return { cloud, casters, drawn, fit, bounds, isBundled, destroy: its.destroy };
    } finally {
      if (!ok) its.destroy();
    }
  };

  let [standing] = await Promise.all([
    stand(bundledData(), values.orientation, true),
    pipelines.compile(own),
    pipelines.compile([final]),
  ]);

  let shown = 1;
  let swaps = 0;

  const swap = async (
    load: () => Promise<splats.Data> | splats.Data,
    axis: UpAxis,
    isBundled: boolean,
  ) => {
    const turn = ++swaps;
    const capture = await load();
    let next: Awaited<ReturnType<typeof stand>>;
    try {
      if (own.destroyed || turn !== swaps) return;
      next = await stand(capture, axis, isBundled);
    } finally {
      // The register's pictures are the page's, and stand it again
      if (!isBundled) splats.close(capture);
    }
    if (own.destroyed || turn !== swaps) return next.destroy();
    standing.destroy();
    standing = next;
    values.orientation = axis;
    shown = 0.04;
    view.goal.target = [0, next.fit.worldHeight * 0.45, 0];
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      lightAngle: { label: 'light angle', min: 0, max: 360, step: 1, live: true },
      relight: { label: 'relight', min: 0, max: 1, step: 0.02, live: true },
      splatScale: { label: 'ellipsoid scale', min: 0.18, max: 1.15, step: 0.02, live: true },
      orientation: { label: 'up axis', options: AXES, live: true },
    },
    write(key) {
      if (key === 'lightAngle') light.settings.patch({ sunDirection: sunAt(values.lightAngle) });
      if (key === 'splatScale') standing.cloud.settings.patch({ splatScale: values.splatScale });
      if (key === 'orientation') {
        standing.fit = fitTo(standing.bounds, values.orientation);
        standing.cloud.settings.patch(standing.fit.settings);
      }
    },
    actions: {
      materialize: () => void (shown = 0),
      'restore register': () => {
        if (!standing.isBundled) void swap(bundledData, '-Z', true);
      },
    },
    readouts: { splats: () => standing.cloud.capacity },
  };

  return {
    view,
    settings,
    ui: {
      async splat({ bytes }: PickedFile) {
        await swap(() => splats.read(bytes, { maxCount: 500_000 }), '+Y', false);
      },
    },

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 0.05);
      shown = Math.min(1, shown + dt * 0.9);
      view.update(dt);

      const { foot, height, up } = standing.fit;
      studioUni.write({
        foot: d.vec3f(...foot),
        height,
        up: d.vec3f(...up),
        shown,
        relight: values.relight,
      });

      const compute = frame.encoder.beginComputePass({ label: 'sort splats' });
      standing.cloud.sort(compute);
      compute.end();

      light.shadow.record(frame, standing.casters);
      scenePass.record(frame, standing.drawn);
      final.record(frame, surface.view(frame));
    },

    destroy() {
      ++swaps;
      standing.destroy();
      own.destroy();
    },
  };
}
