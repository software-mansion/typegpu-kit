import {
  cameras,
  clock,
  passes,
  scope,
  targets,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import * as splats from '@typegpu/kit/splats';
import { d, std, type TgpuComputePass } from 'typegpu';
import { quatn, vec3n } from 'wgpu-matrix';
import type { Loaded } from '../assets.ts';
import type { Settings } from '../settings.ts';
import type { PickedFile } from '../ui.ts';
import type { assets } from './assets.ts';
import captureMeta from './capture/meta.json';
import { createBox, type Vec3 } from './cells.ts';
import { createPlumeFluid, STEP } from './fluid.ts';
import { LightRig, shadeLamp } from './lights.ts';
import { createPlumeMarch } from './march.ts';
import { createTurbulence } from './turbulence.ts';
import { createVoxelizer } from './voxelize.ts';

export interface PlumeOptions extends Loaded<typeof assets> {
  /** Caps the bundled capture's Gaussian count, for faster GPU tests. */
  readonly count?: number;
  /** Cells of air along x, y and z, multiples of 8, 4 and 2. Default `[128, 64, 64]`. */
  readonly cells?: Vec3;
  /** Steps taken in the first frame, so it opens on a full wake. Default 64. */
  readonly preroll?: number;
}

const BOX_LENGTH = 2.816;
/** Steps a submit of the opening takes. Some phones drop a device that is busy for seconds. */
const PREROLL_CHUNK = 4;
const KEY_DISTANCE = 1.65;
const RIM_DISTANCE = 1.95;
const ORBIT = 3;
/** Degrees a second. */
const SPIN = 24;
/** The fastest spin the air follows about each axis, in radians a second. */
const MOST_SPIN = 14;

const PALETTES = {
  'Gold / Sapphire': { key: d.vec3f(1, 0.72, 0.38), rim: d.vec3f(0.18, 0.52, 1) },
  'Ice / Amber': { key: d.vec3f(0.27, 0.6, 1), rim: d.vec3f(1, 0.48, 0.14) },
  'Studio White': { key: d.vec3f(0.89, 0.92, 1), rim: d.vec3f(0.42, 0.56, 0.76) },
  'Cyan / Magenta': { key: d.vec3f(0.1, 0.77, 1), rim: d.vec3f(1, 0.18, 0.56) },
};
type Palette = keyof typeof PALETTES;

const radians = (degrees: number) => (degrees * Math.PI) / 180;
const wrapped = (degrees: number) => ((((degrees + 180) % 360) + 360) % 360) - 180;
const clamped = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));

/** The point `distance` away at `azimuth` around y from +z and `elevation`, in degrees. */
const polar = (azimuth: number, elevation: number, distance: number) => {
  const [az, el] = [radians(azimuth), radians(elevation)];
  const flat = distance * Math.cos(el);
  return d.vec3f(Math.sin(az) * flat, distance * Math.sin(el), Math.cos(az) * flat);
};

/** A capture and how it hangs in the smoke. */
interface Scan {
  readonly label: string;
  readonly data: splats.Data;
  /** Its longest side in metres. */
  readonly diameter: number;
  /** The rotation that stands it upright. */
  readonly upright: readonly number[];
  /** How much of the grey glare baked into its colours to take out before relighting. */
  readonly glare: number;
  /** How far its shading follows a ball's normals over its voxels', from 0 to 1. */
  readonly round: number;
}

const APPLE = {
  label: 'apple',
  diameter: 0.62,
  upright: quatn.mul(quatn.fromAxisAngle([1, 0, 0], 1.71), quatn.fromAxisAngle([0, 0, 1], -0.24)),
  glare: 0.84,
  round: 1,
};
const DROPPED = {
  label: 'dropped scan',
  diameter: 0.72,
  upright: quatn.identity(),
  glare: 0,
  round: 0,
};

/** The settings that centre a scan at the origin, turned by `yaw` and `pitch` degrees. */
function placed({ data: { bounds }, diameter, upright }: Scan, yaw: number, pitch: number) {
  const [min, max] = [bounds.min, bounds.max];
  const size = diameter / Math.max(max[0] - min[0], max[1] - min[1], max[2] - min[2], 1e-4);
  const turn = quatn.mul(
    quatn.fromAxisAngle([0, 1, 0], radians(yaw)),
    quatn.fromAxisAngle([1, 0, 0], radians(pitch)),
  );
  const rotation = quatn.mul(turn, upright) as [number, number, number, number];
  const center = vec3n.transformQuat(vec3n.lerp(min, max, 0.5), rotation);
  return {
    size,
    rotation,
    position: d.vec3f(-center[0]! * size, -center[1]! * size, -center[2]! * size),
  };
}

/**
 * A red apple of 36.3k Gaussians, or any dropped `.ply`, `.spz`, `.splat` or `.sog` capture, hangs
 * in a dark void. A 3D fluid carries smoke around its voxelized shape, and one spotlight lights both.
 */
export async function createScene(root: Scope, surface: Surface, options: PlumeOptions) {
  const { cells = [128, 64, 64], preroll = 64 } = options;
  const box = createBox(cells, BOX_LENGTH);

  const screen = targets.create(root, surface, {
    hdr: { format: 'rgba16float', sampled: true },
    depth: { format: 'depth24plus', sampled: true },
  });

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
    palette: 'Gold / Sapphire' as Palette,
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

  const turbulence = createTurbulence(root);
  const voxelizer = createVoxelizer(root, box);
  const fluid = createPlumeFluid(root, voxelizer, turbulence, box);
  const air = createPlumeMarch(root, box, fluid, voxelizer, turbulence, rig, {
    view,
    surface,
    picture: screen.hdr,
    depth: screen.depth,
  });

  const depthPass = passes.create(root, {
    label: 'plume-splat-depth',
    camera: view,
    depth: screen.depth,
  });
  const scenePass = passes.create(root, {
    label: 'plume-splat-color',
    camera: view,
    color: screen.hdr,
    clearColor: [0, 0, 0, 0],
  });

  const apple = (): Scan => {
    const { meansL, meansU, quats, scales, sh0, centroids, labels } = options.capture;
    // Tests decode each image as one white pixel
    const count = Math.min(captureMeta.count, meansL.width * meansL.height);
    const hasSh = centroids.width > 1;
    const data = splats.readSog(
      { ...captureMeta, count },
      { meansL, meansU, quats, scales, sh0, ...(hasSh && { shN: { centroids, labels } }) },
      {
        ...(options.count !== undefined && { maxCount: options.count }),
        ...(!hasSh && { degree: 0 }),
      },
    );
    return { ...APPLE, data };
  };

  const stand = async (scan: Scan) => {
    const { glare, round } = scan;
    const its = scope(root);
    try {
      const cloud = splats.create(its, scan.data, {
        label: scan.label,
        settings: { splatScale: values.splatScale },
        shade: (splat, point) => {
          'use gpu';
          const key = rig.$.key;
          const rim = rig.$.rim;
          const at = point.position;
          const viewDir = std.normalize(cameras.current.$.position - at);
          const hull = voxelizer.facingAt(at, viewDir);
          const broad = std.normalize(std.mix(hull, std.normalize(at), round));
          const trust = std.smoothstep(0, 0.78, std.dot(point.normal, broad));
          const normal = std.normalize(std.mix(broad, point.normal, 0.42 * trust));
          const gloss = std.normalize(std.mix(broad, normal, 0.42));

          const baked = splat.color;
          const luma = std.dot(baked, d.vec3f(0.2126, 0.7152, 0.0722));
          const grey = std.min(baked.x, std.min(baked.y, baked.z));
          const pigment =
            (baked - d.vec3f(glare * grey * std.smoothstep(0.015, 0.15, grey))) /
            (1 + std.max(0, luma - 0.65) * 0.55);

          const smoke = air.shadowAt(at, broad);
          const keySeen = smoke.x * voxelizer.shadowRay(at, broad, key.position);
          const rimSeen = smoke.y * voxelizer.shadowRay(at, broad, rim.position);
          const direct =
            shadeLamp(key, at, normal, gloss, viewDir, pigment, keySeen) +
            shadeLamp(rim, at, normal, gloss, viewDir, pigment, rimSeen);
          const fresnel = std.pow(1 - std.saturate(std.dot(viewDir, gloss)), 2.8);
          const bounced =
            (key.color * (smoke.z * 0.22) + rim.color * (smoke.w * 0.3)) *
            (pigment * 0.5 + d.vec3f(0.22 * fresnel));
          const ambient = pigment * d.vec3f(0.0245, 0.03, 0.0422);
          return std.mix(baked, ambient + direct + bounced, rig.$.relight);
        },
      });
      const voxel = voxelizer.prepare(cloud);
      for (const pass of [depthPass, scenePass]) {
        pass.add(cloud.drawing);
        its.add(() => pass.remove(cloud.drawing));
      }
      await root.compile();
      return { scan, cloud, voxel, drawings: [cloud.drawing], destroy: its.destroy };
    } catch (error) {
      its.destroy();
      throw error;
    }
  };

  let standing = await stand(apple());
  let swaps = 0;
  let fresh = true;
  let turned = true;
  let relit = true;

  /** Replaces the scan with what the latest call loads, leaving the smoke to flow around it. */
  const swap = async (load: () => Scan | Promise<Scan>) => {
    const turn = ++swaps;
    const stale = () => root.destroyed || turn !== swaps;
    const scan = await load();
    if (stale()) return;
    const next = await stand(scan);
    if (stale()) return next.destroy();
    standing.destroy();
    standing = next;
    facing = undefined;
    values.objectYaw = 0;
    values.objectPitch = 0;
    turned = true;
  };

  let time = 0;
  let pulse = 0;
  let spin = [0, 0, 0];
  /** The scan's rotation last frame, unless it has just appeared. */
  let facing: number[] | undefined;
  /** Turns the scan to its angles and eases `spin` towards how fast that turned it. */
  const rotate = (dt: number) => {
    const { rotation, ...rest } = placed(standing.scan, values.objectYaw, values.objectPitch);
    const [x, y, z, w] = quatn.mul(rotation, quatn.inverse(facing ?? rotation));
    facing = rotation;
    const rate = (2 * Math.sign(w!)) / Math.max(dt, 1e-3);
    const speed = vec3n.clamp([x! * rate, y! * rate, z! * rate], -MOST_SPIN, MOST_SPIN);
    spin = vec3n.lerp(spin, speed, 1 - Math.exp(-dt * 18));
    if (!turned) return;
    const { splatScale } = values;
    standing.cloud.settings.patch({ ...rest, rotation: d.vec4f(...rotation), splatScale });
  };
  let paused = false;
  const sim = clock.fixedStep({ step: STEP / 2, maxSteps: 2, steady: true });

  let lampAt = d.vec3f();
  const light = () => {
    const { key, rim } = PALETTES[values.palette];
    const { lightAngle, lightElevation } = values;
    lampAt = polar(lightAngle, lightElevation, KEY_DISTANCE);
    rig.write({
      key: {
        position: lampAt,
        intensity: 2.75,
        color: key,
        radius: 0.18,
        direction: polar(lightAngle, lightElevation, -1),
        spread: 0.2385,
        mouth: 0.0684,
        fade: 1.32,
        edge: 1.95,
        reference: KEY_DISTANCE,
      },
      rim: {
        position: polar(lightAngle + 158, -10, RIM_DISTANCE),
        intensity: 0.62,
        color: rim,
        radius: 0.4,
        direction: polar(lightAngle + 158, -10, -1),
        spread: 0.68,
        mouth: 0.26,
        fade: 0.65,
        edge: 1000,
        reference: RIM_DISTANCE,
      },
      relight: values.relight,
    });
    relit = true;
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      palette: { label: 'palette', options: Object.keys(PALETTES) as Palette[] },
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
      if (!key || key === 'objectYaw' || key === 'objectPitch') turned = true;
      standing.cloud.settings.patch({ splatScale: values.splatScale });
      fluid.params.patch({ emission: values.smoke, vorticity: 4 + values.turbulence * 5 });
      air.params.patch({
        density: values.smoke,
        haze: values.smoke > 0.01 ? 0.044 : 0.024,
        turbulence: values.turbulence,
      });
      light();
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
        turned = true;
      },
      'restore apple': () => {
        if (standing.scan.label !== APPLE.label) void swap(apple);
      },
    },
    readouts: { splats: () => standing.cloud.capacity },
  };

  /** Voxelizes the scan as it is turned now, for the air to flow around. */
  const stamp = (pass: TgpuComputePass) => {
    voxelizer.bake(pass, standing.voxel);
    fluid.updateMasks(pass);
    turned = false;
    relit = true;
  };

  /** Fills the wake in submits of its own, which run before the frame that calls it. */
  const open = () => {
    for (let taken = 0; taken === 0 || taken < preroll; taken += PREROLL_CHUNK) {
      const opening = root.createCommandEncoder();
      const pass = opening.beginComputePass();
      if (taken === 0) {
        stamp(pass);
        turbulence.bake(pass);
        fluid.start(pass);
      }
      for (let i = 0; i < Math.min(PREROLL_CHUNK, preroll - taken) * 2; i++) fluid.halfStep(pass);
      pass.end();
      opening.submit();
    }
    fresh = false;
  };

  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
  let held: 'scan' | 'lamp' | 'camera' = 'camera';
  let last: readonly [number, number] = [0, 0];
  /** How far along the pointer's ray it passes within `radius` of a point, or `Infinity`. */
  const reach = (at: readonly number[], radius: number) => {
    const to = vec3n.subtract(at as number[], ray.origin);
    const along = vec3n.dot(to, ray.direction);
    const near = along > 0 && vec3n.lenSq(to) - along * along < radius * radius;
    return near ? along : Infinity;
  };

  return {
    view,
    settings,
    pointing: {
      press() {
        pulse = 1;
      },
      drag(x: number, y: number, start: boolean) {
        const [dx, dy] = [x - last[0], y - last[1]];
        last = [x, y];
        if (start) {
          view.rayAt(x, y, ray);
          const scan = reach([0, 0, 0], standing.scan.diameter * 0.56);
          const lamp = reach([lampAt.x, lampAt.y, lampAt.z], 0.24);
          held = lamp < scan ? 'lamp' : scan < Infinity ? 'scan' : 'camera';
        } else if (held === 'scan') {
          values.spinScan = false;
          values.objectYaw = wrapped(values.objectYaw + dx * 280);
          values.objectPitch = clamped(values.objectPitch + dy * 220, -90, 90);
          turned = true;
        } else if (held === 'lamp') {
          values.lightAngle = wrapped(values.lightAngle + dx * 240);
          values.lightElevation = clamped(values.lightElevation - dy * 160, -25, 78);
          light();
        } else {
          cameras.turn(view.goal, dx, dy, { sensitivity: ORBIT });
        }
      },
    },
    ui: {
      splat: ({ bytes }: PickedFile) =>
        swap(async () => ({
          ...DROPPED,
          data: await splats.read(bytes, { maxCount: 500_000 }),
        })),
    },

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 0.05);
      if (values.spinScan) {
        values.objectYaw = wrapped(values.objectYaw + dt * SPIN);
        turned = true;
      }
      if (!paused) {
        time += dt;
        pulse = Math.max(0, pulse - dt * 1.4);
      }

      view.update(dt);
      rotate(dt);
      fluid.params.patch({ pulse, time, spin: d.vec3f(spin[0]!, spin[1]!, spin[2]!) });
      air.params.patch({ time });
      if (fresh) open();

      const compute = frame.encoder.beginComputePass({ label: 'plume fluid, light & splat sort' });
      if (turned) stamp(compute);
      const halves = paused ? 0 : sim.update(dt);
      for (let i = 0; i < halves; i++) relit = fluid.halfStep(compute) || relit;
      if (relit) air.updateLight(compute);
      relit = false;
      standing.cloud.sort(compute);
      compute.end();

      depthPass.record(frame, standing);
      scenePass.record(frame, standing);
      air.record(frame);
    },
  };
}
