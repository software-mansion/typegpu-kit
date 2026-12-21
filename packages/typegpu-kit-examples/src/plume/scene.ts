import {
  cameras,
  clock,
  owner,
  passes,
  pipelines,
  targets,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import * as splats from '@typegpu/kit/splats';
import { d, std, type TgpuRoot } from 'typegpu';
import { quatn, vec3n } from 'wgpu-matrix';
import type { Loaded } from '../assets.ts';
import type { Settings } from '../settings.ts';
import type { PickedFile } from '../ui.ts';
import type { assets } from './assets.ts';
import captureMeta from './capture/meta.json';
import { createPlumeFluid } from './fluid.ts';
import { LightRig, shadeLampOnSplat, sharedRimGain, sharedSpotGain, SpotLamp } from './lights.ts';
import { createPlumeMarch } from './march.ts';
import { createTurbulence } from './turbulence.ts';
import { createVoxelizer, type PreparedVoxel } from './voxelize.ts';

type V3 = [number, number, number];
type Vec3 = readonly [number, number, number];

export interface PlumeOptions extends Loaded<typeof assets> {
  /** Caps the bundled capture's Gaussian count, for faster GPU tests. */
  readonly count?: number;
  /** Coarse fluid grid dimensions, divisible by 8. Default `[128, 64, 64]`. */
  readonly cells?: Vec3;
  /** Initial simulation steps baked on the first frame so smoke fills the wake at once. Default 64. */
  readonly preroll?: number;
}

const DEFAULT_CELLS: Vec3 = [128, 64, 64];
const BOX_LENGTH = 2.816;
const STEP = 1 / 60;
const KEY_DIST = 1.65;
const RIM_DIST = 1.95;
const KEY_SPREAD = Math.tan((17 * Math.PI) / 180) * 0.78;
const ORBIT = 3;
const AMBIENT = 0.68;

const PALETTES = {
  'Gold / Sapphire': { key: [1, 0.72, 0.38] as V3, rim: [0.18, 0.52, 1] as V3 },
  'Ice / Amber': { key: [0.27, 0.6, 1] as V3, rim: [1, 0.48, 0.14] as V3 },
  'Studio White': { key: [0.89, 0.92, 1] as V3, rim: [0.42, 0.56, 0.76] as V3 },
  'Cyan / Magenta': { key: [0.1, 0.77, 1] as V3, rim: [1, 0.18, 0.56] as V3 },
} as const;
type PaletteName = keyof typeof PALETTES;
const PALETTE_NAMES = Object.keys(PALETTES) as PaletteName[];

const wrapAngle = (deg: number) => ((((deg + 180) % 360) + 360) % 360) - 180;

const axisAngleQuat = (axis: V3, angle: number): [number, number, number, number] => {
  const s = Math.sin(angle * 0.5);
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(angle * 0.5)];
};

const APPLE_BASE = quatn.mul(axisAngleQuat([1, 0, 0], 1.71), axisAngleQuat([0, 0, 1], -0.24));

const sphericalDir = (azDeg: number, elDeg: number): V3 => {
  const az = (azDeg * Math.PI) / 180;
  const el = (elDeg * Math.PI) / 180;
  return [Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)];
};

function fitCentered(
  bounds: splats.Bounds,
  diameter: number,
  mode: 'apple' | 'upright',
  userYawDeg = 0,
  userPitchDeg = 0,
) {
  const center: V3 = [
    (bounds.min[0] + bounds.max[0]) / 2,
    (bounds.min[1] + bounds.max[1]) / 2,
    (bounds.min[2] + bounds.max[2]) / 2,
  ];
  const span = Math.max(
    bounds.max[0] - bounds.min[0],
    bounds.max[1] - bounds.min[1],
    bounds.max[2] - bounds.min[2],
    1e-4,
  );
  const size = diameter / span;
  const userQ = quatn.mul(
    axisAngleQuat([0, 1, 0], (userYawDeg * Math.PI) / 180),
    axisAngleQuat([1, 0, 0], (userPitchDeg * Math.PI) / 180),
  );
  const finalQ = mode === 'apple' ? quatn.mul(userQ, APPLE_BASE) : userQ;
  const rotation: [number, number, number, number] = [
    finalQ[0]!,
    finalQ[1]!,
    finalQ[2]!,
    finalQ[3]!,
  ];
  const shifted = vec3n.transformQuat(center, rotation);
  const stemVec = vec3n.transformQuat([0, 0, -1], rotation);
  return {
    settings: {
      size,
      rotation: d.vec4f(...rotation),
      position: d.vec3f(-shifted[0]! * size, -shifted[1]! * size, -shifted[2]! * size),
    },
    stemDir: [stemVec[0]!, stemVec[1]!, stemVec[2]!] as V3,
  };
}

/**
 * A 36.3k-Gaussian SH3 red apple, or any dropped `.ply`, `.spz`, `.splat` or `.sog`, suspended in
 * a dark void while 3D GPU smoke flows around its voxelized silhouette under a shared spotlight.
 */
export async function createScene(root: TgpuRoot, surface: Surface, options: PlumeOptions) {
  const cells = options.cells ?? DEFAULT_CELLS;
  const cell = BOX_LENGTH / cells[0];
  const origin: Vec3 = [(-cells[0] * cell) / 2, (-cells[1] * cell) / 2, (-cells[2] * cell) / 2];
  const preroll = options.preroll ?? 64;

  const own = owner();
  const screen = own(
    targets.create(root, surface, {
      hdr: { format: 'rgba16float', sampled: true },
      depth: { format: 'depth24plus', sampled: true },
    }),
  );

  const view = cameras.orbit(root, {
    size: surface,
    target: [0.14, 0, 0],
    distance: 1.98 * Math.max(1, (0.72 * surface.height) / Math.max(surface.width, 1)),
    yaw: 0.04,
    pitch: 0.1,
    fov: 0.56,
    near: 0.05,
    far: 40,
    pitchRange: [-1.15, 1.25],
    distanceRange: [0.85, 5.2],
  });

  const values = {
    palette: 'Gold / Sapphire' as PaletteName,
    lightAngle: -40,
    lightElevation: 44,
    relight: 0.94,
    smoke: 1.15,
    turbulence: 0.9,
    objectYaw: 0,
    objectPitch: 0,
    spinScan: false,
    splatScale: 1,
  };

  const rig = root.createUniform(LightRig);
  own({ destroy: () => rig.buffer.destroy() });

  const turbulence = own(createTurbulence(root));
  const voxelizer = own(createVoxelizer(root, cells, origin, cell));
  const fluid = own(
    createPlumeFluid(root, voxelizer, turbulence, {
      cells,
      origin,
      cell,
      params: {
        dt: STEP,
        windSpeed: 1.08,
        emission: values.smoke,
        vorticity: 4 + values.turbulence * 5,
        pulse: 0,
        smokeDecay: 0.045,
        drag: 0.016,
        time: 0,
      },
    }),
  );
  const air = own(
    createPlumeMarch(root, fluid, voxelizer, turbulence, rig, {
      view,
      surface,
      picture: screen.hdr,
      depth: screen.depth,
    }),
  );

  const depthPass = own(
    passes.create(root, { label: 'plume-splat-depth', camera: view, depth: screen.depth }),
  );
  const scenePass = own(
    passes.create(root, {
      label: 'plume-splat-color',
      camera: view,
      color: screen.hdr,
      clearColor: [0, 0, 0, 0],
    }),
  );

  let needsBake = true;
  let needsClear = true;
  let needsPreroll = true;
  let lightDirty = true;
  let paused = false;
  let activeIsApple = true;
  let activeStemDir: V3 = [0, 1, 0];
  let keyPos: V3 = [0, 1, 1];
  let swaps = 0;

  const syncRig = () => {
    const keyDir = sphericalDir(values.lightAngle, values.lightElevation);
    keyPos = [keyDir[0] * KEY_DIST, keyDir[1] * KEY_DIST, keyDir[2] * KEY_DIST];
    const rimDir = sphericalDir(values.lightAngle + 158, -10);
    const colors = PALETTES[values.palette];

    rig.write({
      key: SpotLamp({
        position: d.vec3f(...keyPos),
        intensity: 2.75,
        color: d.vec3f(...colors.key),
        radius: 0.18,
        direction: d.vec3f(-keyDir[0], -keyDir[1], -keyDir[2]),
        spread: KEY_SPREAD,
        reference: KEY_DIST,
      }),
      rim: SpotLamp({
        position: d.vec3f(rimDir[0] * RIM_DIST, rimDir[1] * RIM_DIST, rimDir[2] * RIM_DIST),
        intensity: 0.62,
        color: d.vec3f(...colors.rim),
        radius: 0.4,
        direction: d.vec3f(-rimDir[0], -rimDir[1], -rimDir[2]),
        spread: 0.68,
        reference: RIM_DIST,
      }),
      stemDir: d.vec3f(...activeStemDir),
      isApple: activeIsApple ? 1 : 0,
      relight: values.relight,
    });
    lightDirty = true;
  };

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

  const stand = async (
    capture: splats.Data,
    label: string,
    diameter: number,
    mode: 'apple' | 'upright',
    isBundled: boolean,
  ) => {
    const its = owner();
    let ok = false;
    try {
      const fitted = fitCentered(
        capture.bounds,
        diameter,
        mode,
        values.objectYaw,
        values.objectPitch,
      );
      activeIsApple = mode === 'apple';
      activeStemDir = fitted.stemDir;

      const cloud = its(
        splats.create(root, capture, {
          label,
          settings: { ...fitted.settings, splatScale: values.splatScale },
          shade: (splat, point) => {
            'use gpu';
            const r = rig.$;
            if (r.relight <= 0.001) return d.vec3f(splat.color);

            const viewDir = std.normalize(cameras.current.$.position - point.position);
            const hullSample = voxelizer.hullNormalAt(point.position);
            const hull = hullSample.xyz;
            const c = splat.color;

            let macroN = d.vec3f(hull);
            let n = d.vec3f(hull);
            let pigment = d.vec3f(c);
            let ao = d.f32(1);

            if (r.isApple > 0.5) {
              const radial = std.normalize(
                point.position + r.stemDir * (0.32 * std.dot(point.position, r.stemDir)),
              );
              const trust = std.smoothstep(0.05, 0.88, std.dot(point.normal, radial));
              macroN = d.vec3f(radial);
              n = std.normalize(std.mix(radial, point.normal, 0.28 * trust));
              const neutral = std.min(c.x, std.min(c.y, c.z));
              const rawPigment = c - d.vec3f(0.84 * neutral * std.smoothstep(0.015, 0.15, neutral));
              const luma = std.dot(rawPigment, d.vec3f(0.2126, 0.7152, 0.0722));
              pigment = std.mix(rawPigment, d.vec3f(luma), 0.075);
              const stemTop = std.smoothstep(0.55, 0.96, std.dot(radial, r.stemDir));
              ao = 1 - 0.42 * std.smoothstep(0.3, 0.21, std.length(point.position)) * stemTop;
            } else {
              const trust = std.smoothstep(0, 0.78, std.dot(point.normal, hull));
              macroN = d.vec3f(hull);
              n = std.normalize(std.mix(hull, point.normal, 0.42 * trust));
              const luma = std.dot(c, d.vec3f(0.2126, 0.7152, 0.0722));
              pigment = c / (1 + std.max(0, luma - 0.65) * 0.55);
              ao = 1 - 0.34 * std.smoothstep(0.45, 0.95, hullSample.w);
            }

            const glossN = std.normalize(std.mix(macroN, n, 0.42));
            const vis = air.shadowAt(point.position, macroN);
            const keySelf = voxelizer.shadowRay(point.position, macroN, r.key.position);
            const rimSelf = voxelizer.shadowRay(point.position, macroN, r.rim.position);
            const keyLit = shadeLampOnSplat(
              r.key,
              sharedSpotGain(r.key, point.position),
              point.position,
              n,
              glossN,
              viewDir,
              pigment,
              vis.x * keySelf,
            );
            const rimLit = shadeLampOnSplat(
              r.rim,
              sharedRimGain(r.rim, point.position),
              point.position,
              n,
              glossN,
              viewDir,
              pigment,
              vis.y * rimSelf,
            );
            const fresnel = std.pow(1 - std.saturate(std.dot(viewDir, glossN)), 2.8);
            const smokeBounce =
              (r.key.color * (vis.z * 0.22) + r.rim.color * (vis.w * 0.3)) *
              (pigment * 0.5 + d.vec3f(0.22 * fresnel));
            const ambient = pigment * (d.vec3f(0.036, 0.044, 0.062) * (AMBIENT * ao));

            return std.mix(c, ambient + keyLit + rimLit + smokeBounce, r.relight);
          },
        }),
      );
      const voxel: PreparedVoxel = voxelizer.prepare(cloud);
      const depthDraw = its(depthPass.add(cloud.drawing));
      const colorDraw = its(scenePass.add(cloud.drawing));
      await Promise.all([pipelines.compile(its), pipelines.compile([voxel])]);
      ok = true;
      needsBake = true;
      needsClear = true;
      needsPreroll = true;
      return {
        cloud,
        voxel,
        depthDraw,
        colorDraw,
        bounds: capture.bounds,
        diameter,
        mode,
        isBundled,
        destroy: its.destroy,
      };
    } finally {
      if (!ok) its.destroy();
    }
  };

  let [standing] = await Promise.all([
    stand(bundledData(), 'apple', 0.62, 'apple', true),
    pipelines.compile(own),
  ]);
  syncRig();

  const syncObjectTransform = () => {
    const fitted = fitCentered(
      standing.bounds,
      standing.diameter,
      standing.mode,
      values.objectYaw,
      values.objectPitch,
    );
    standing.cloud.settings.patch({ ...fitted.settings, splatScale: values.splatScale });
    activeIsApple = standing.mode === 'apple';
    activeStemDir = fitted.stemDir;
    needsBake = true;
    syncRig();
  };

  const swap = async (
    load: () => Promise<splats.Data> | splats.Data,
    label: string,
    diameter: number,
    mode: 'apple' | 'upright',
    isBundled: boolean,
  ) => {
    const turn = ++swaps;
    const capture = await load();
    if (own.destroyed || turn !== swaps) return;
    values.objectYaw = 0;
    values.objectPitch = 0;
    const next = await stand(capture, label, diameter, mode, isBundled);
    if (own.destroyed || turn !== swaps) return next.destroy();
    standing.destroy();
    standing = next;
    syncRig();
  };

  let time = 0;
  let pulse = 0;
  let halfParity = false;
  const sim = clock.fixedStep({ step: STEP / 2, maxSteps: 2, steady: true });

  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
  let dragTarget: 'none' | 'scan' | 'lamp' | 'camera' = 'none';
  const last = [0, 0];

  const rayHitDist = (tx: number, ty: number, tz: number) => {
    const rx = tx - ray.origin[0]!;
    const ry = ty - ray.origin[1]!;
    const rz = tz - ray.origin[2]!;
    const along = rx * ray.direction[0]! + ry * ray.direction[1]! + rz * ray.direction[2]!;
    if (along <= 0) return Infinity;
    return Math.hypot(
      rx - ray.direction[0]! * along,
      ry - ray.direction[1]! * along,
      rz - ray.direction[2]! * along,
    );
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      palette: { label: 'palette', options: PALETTE_NAMES },
      lightAngle: { label: 'light angle', min: -180, max: 180, step: 1, live: true },
      lightElevation: { label: 'light elevation', min: -25, max: 78, step: 1, live: true },
      relight: { label: 'relight', min: 0, max: 1, step: 0.02 },
      smoke: { label: 'smoke', min: 0, max: 1.8, step: 0.04 },
      turbulence: { label: 'turbulence', min: 0, max: 1.8, step: 0.05 },
      objectYaw: { label: 'scan yaw', min: -180, max: 180, step: 1, live: true },
      objectPitch: { label: 'scan pitch', min: -90, max: 90, step: 1, live: true },
      spinScan: { label: 'spin scan' },
      splatScale: { label: 'ellipsoid scale', min: 0.25, max: 1.15, step: 0.02 },
    },
    write(key) {
      if (key === 'objectYaw' || key === 'objectPitch' || !key) syncObjectTransform();
      else if (key === 'splatScale')
        standing.cloud.settings.patch({ splatScale: values.splatScale });
      else if (key === 'smoke') lightDirty = true;
      else syncRig();
    },
    actions: {
      'pulse smoke': () => {
        pulse = 1;
      },
      'freeze flow': () => {
        paused = !paused;
      },
      'reset scan': () => {
        values.objectYaw = 0;
        values.objectPitch = 0;
        values.spinScan = false;
        syncObjectTransform();
      },
      'restore apple': () => {
        if (!standing.isBundled) void swap(bundledData, 'apple', 0.62, 'apple', true);
      },
    },
    readouts: { splats: () => standing.cloud.capacity },
  };

  return {
    view,
    settings,
    pointing: {
      press() {
        pulse = 1;
      },
      drag(x: number, y: number, start: boolean) {
        if (start) {
          view.rayAt(x, y, ray);
          if (rayHitDist(keyPos[0], keyPos[1], keyPos[2]) < 0.24) dragTarget = 'lamp';
          else if (rayHitDist(0, 0, 0) <= standing.diameter * 0.56) dragTarget = 'scan';
          else dragTarget = 'camera';
        } else {
          const dx = x - last[0]!;
          const dy = y - last[1]!;
          if (dragTarget === 'scan') {
            values.spinScan = false;
            values.objectYaw = wrapAngle(values.objectYaw + dx * 280);
            values.objectPitch = Math.max(-90, Math.min(90, values.objectPitch + dy * 220));
            syncObjectTransform();
          } else if (dragTarget === 'lamp') {
            values.lightAngle = wrapAngle(values.lightAngle + dx * 240);
            values.lightElevation = Math.max(-25, Math.min(78, values.lightElevation - dy * 160));
            syncRig();
          } else if (dragTarget === 'camera') {
            cameras.turn(view.goal, dx, dy, { sensitivity: ORBIT });
          }
        }
        last[0] = x;
        last[1] = y;
      },
      end() {
        dragTarget = 'none';
      },
    },
    ui: {
      async splat({ bytes }: PickedFile) {
        await swap(
          () => splats.read(bytes, { maxCount: 500_000 }),
          'custom-scan',
          0.72,
          'upright',
          false,
        );
      },
    },

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 0.05);
      if (values.spinScan) {
        values.objectYaw = wrapAngle(values.objectYaw + dt * 24);
        syncObjectTransform();
      }
      if (!paused) {
        time += dt;
        pulse = Math.max(0, pulse - dt * 1.4);
      }

      view.update(dt);
      screen.fit();

      fluid.params.patch({
        windSpeed: 1.08,
        emission: values.smoke,
        vorticity: 4 + values.turbulence * 5,
        pulse,
        time,
      });
      air.params.patch({
        density: values.smoke,
        haze: values.smoke > 0.01 ? 0.044 : 0.024,
        turbulence: values.turbulence,
        windSpeed: 1.08,
        time,
      });

      if (needsBake) voxelizer.writeCount(standing.voxel.count);

      const compute = frame.encoder.beginComputePass({ label: 'plume fluid, light & splat sort' });
      let matterChanged = false;
      if (needsBake) {
        voxelizer.bake(compute, standing.voxel);
        fluid.updateMasks(compute);
        needsBake = false;
        lightDirty = true;
      }
      turbulence.ensure(compute);
      if (needsClear) {
        fluid.clear(compute);
        needsClear = false;
        matterChanged = true;
      }
      if (needsPreroll && !paused && values.smoke > 0.01) {
        for (let i = 0; i < preroll; i++) fluid.step(compute);
        needsPreroll = false;
        matterChanged = true;
      } else if (!paused) {
        const halves = sim.update(dt);
        for (let i = 0; i < halves; i++) {
          if (halfParity) {
            fluid.stepMatter(compute);
            matterChanged = true;
          } else {
            fluid.stepVelocity(compute);
          }
          halfParity = !halfParity;
        }
      }
      if (matterChanged || lightDirty) {
        air.updateLight(compute);
        lightDirty = false;
      }
      standing.cloud.sort(compute);
      compute.end();

      depthPass.record(frame, [standing.depthDraw]);
      scenePass.record(frame, [standing.colorDraw]);
      air.record(frame);
    },

    destroy() {
      ++swaps;
      standing.destroy();
      own.destroy();
    },
  };
}
