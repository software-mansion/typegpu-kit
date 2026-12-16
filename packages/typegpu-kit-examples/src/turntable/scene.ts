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
  pad0: d.f32,
  pad1: d.f32,
  pad2: d.f32,
});

/** Quiet charcoal studio gradient so crisp ivory, chrome and painted scans hold the eye. */
const studioSky = (dir: d.v3f) => {
  'use gpu';
  const y = std.clamp(dir.y, -1, 1);
  const low = d.vec3f(0.022, 0.024, 0.028);
  const horizon = d.vec3f(0.068, 0.072, 0.082);
  const zenith = d.vec3f(0.026, 0.03, 0.038);
  return std.mix(
    low,
    std.mix(horizon, zenith, std.smoothstep(-0.04, 0.65, y)),
    std.smoothstep(-0.35, 0.06, y),
  );
};

/** Unit vector toward the studio key light from an azimuth angle in degrees. */
const sunAt = (degrees: number): V3 => {
  const rad = (degrees * Math.PI) / 180;
  const elev = 0.72;
  const ring = Math.cos(elev);
  return [Math.sin(rad) * ring, Math.sin(elev), Math.cos(rad) * ring];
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
 * Focused `@typegpu/kit/splats` studio turntable: loads a crisp 47.8k-Gaussian SH3 cash register
 * (or any dropped `.ply`/`.spz`/`.splat`/`.sog`), casts its shadow onto a lit PBR slate plinth,
 * relights it via `shade` (`point.normal`) and sweeps it in via `edit`.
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
      .beneath(light.inject()),
  );

  // Matte slate turntable plinth that receives the splat's real shadow map
  const pool = own(meshPool.create(root, { capacity: 16 }));
  const topMesh = pool.add(meshes.cylinder({ radius: 0.96, height: 0.08, radialSegments: 64 }));
  const baseMesh = pool.add(meshes.cylinder({ radius: 0.82, height: 0.36, radialSegments: 64 }));
  const rimMesh = pool.add(meshes.cylinder({ radius: 0.966, height: 0.012, radialSegments: 64 }));

  const plinth = own(instances.create(root, pool, { capacity: 4 }));
  plinth.add(topMesh, { position: [0, -0.04, 0], ...SLATE });
  plinth.add(rimMesh, { position: [0, -0.012, 0], ...COLLAR });
  plinth.add(baseMesh, { position: [0, -0.26, 0], ...PEDESTAL });
  plinth.flush();

  const plinthRenderer = plinth.renderer();
  const staticDraws = [
    own(scenePass.add(plinthRenderer)),
    own(scenePass.add(environment.background(studioSky))),
  ];
  const staticCasters = [own(light.shadow.add(plinthRenderer))];

  const final = finish.create(root, {
    format: surface.format,
    source: screen.resolved,
    tone: null,
    settings: { vignette: 0.18 },
  });

  const studioUni = root.createUniform(StudioUniform);

  const bundledData = () => {
    const texels = options.capture.meansL.width * options.capture.meansL.height;
    const meta = texels < captureMeta.count ? { ...captureMeta, count: texels } : captureMeta;
    return splats.readSog(
      meta,
      {
        meansL: options.capture.meansL,
        meansU: options.capture.meansU,
        quats: options.capture.quats,
        scales: options.capture.scales,
        sh0: options.capture.sh0,
        ...(options.capture.centroids.width > 1
          ? { shN: { centroids: options.capture.centroids, labels: options.capture.labels } }
          : {}),
      },
      {
        ...(options.count !== undefined && { maxCount: options.count }),
        ...(options.capture.centroids.width === 1 && { degree: 0 }),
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
      const drawn = its(scenePass.add(cloud.drawing));
      const cast = its(light.shadow.add(cloud.drawing));
      await pipelines.compile(its);
      ok = true;
      return { cloud, drawn, cast, fit, bounds: capture.bounds, isBundled, destroy: its.destroy };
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
    if (own.destroyed || turn !== swaps) return;
    const next = await stand(capture, axis, isBundled);
    if (own.destroyed || turn !== swaps) {
      next.destroy();
      return;
    }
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
      if (key === 'lightAngle') {
        light.settings.patch({ sunDirection: sunAt(values.lightAngle) });
      }
      if (key === 'splatScale') {
        standing.cloud.settings.patch({ splatScale: values.splatScale });
      }
      if (key === 'orientation') {
        const fit = fitTo(standing.bounds, values.orientation);
        standing.fit = fit;
        standing.cloud.settings.patch(fit.settings);
      }
    },
    actions: {
      materialize: () => {
        shown = 0;
      },
      'restore register': () => {
        if (!standing.isBundled) void swap(() => bundledData(), '-Z', true);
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
      screen.fit();

      const { foot, height, up } = standing.fit;
      studioUni.write({
        foot: d.vec3f(...foot),
        height,
        up: d.vec3f(...up),
        shown,
        relight: values.relight,
        pad0: 0,
        pad1: 0,
        pad2: 0,
      });

      const compute = frame.encoder.beginComputePass({ label: 'sort splats' });
      standing.cloud.sort(compute);
      compute.end();

      light.shadow.record(frame, [...staticCasters, standing.cast]);
      scenePass.record(frame, [...staticDraws, standing.drawn]);
      final.record(frame, surface.view(frame));
    },

    destroy() {
      ++swaps;
      standing.destroy();
      own.destroy();
    },
  };
}
