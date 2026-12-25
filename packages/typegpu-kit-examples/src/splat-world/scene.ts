import {
  cameras,
  clock,
  environment,
  finish,
  owner,
  passes,
  pipelines,
  targets,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import * as splats from '@typegpu/kit/splats';
import { perlin3d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { mat4 } from 'wgpu-matrix';
import type { Loaded } from '../assets.ts';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import type { Bound } from '../ui.ts';
import type { assets } from './assets.ts';
import {
  createCollider,
  createField,
  type CollisionField,
  type SplatCollider,
} from './collider.ts';
import type { ui } from './ui.ts';

export interface SplatWorldOptions extends Loaded<typeof assets> {
  /** Caps the streaming splat pool capacity, for fast smoke checks. */
  readonly capacity?: number;
  /** Receives compilation progress as a fraction after each part finishes. */
  readonly onProgress?: (fraction: number) => void;
}

const EFFECTS = ['none', 'lod tiers', 'collision', 'scan wave', 'clip slice', 'dissolve'] as const;
type Effect = (typeof EFFECTS)[number];

interface Preset {
  readonly name: string;
  readonly eye: readonly [number, number, number];
  readonly yaw: number;
  readonly pitch: number;
}

/** Viewpoints inside the Residence penthouse. */
const PRESETS: readonly Preset[] = [
  { name: 'living room', eye: [5.97, 1.8, -6.14], yaw: -0.533, pitch: -0.206 },
  { name: 'sofa & skyline', eye: [3.75, 1.45, -4.75], yaw: -0.35, pitch: -0.14 },
  { name: 'coffee table', eye: [4.95, 1.35, -5.15], yaw: -0.62, pitch: -0.22 },
  { name: 'lounge corner', eye: [2.45, 1.55, -5.35], yaw: 0.58, pitch: -0.14 },
];

const FOV = 1.05;
const WALK_SPEED = 2.4;
const RUN_SPEED = 4.4;
const VERTICAL_SPEED = 1.35;
const clampOffset = (offset: number) => Math.max(1.0, Math.min(2.45, offset));

const EffectParams = d.struct({
  mode: d.u32,
  time: d.f32,
  sliceY: d.f32,
  dissolve: d.f32,
  waveOrigin: d.vec3f,
  waveRadius: d.f32,
  waveStrength: d.f32,
  cloudSize: d.f32,
  cloudPos: d.vec3f,
  eye: d.vec3f,
});

const effectUniform = tgpu.accessor(EffectParams);

/** Daylight above the horizon over the dark ground that captures are trained against. */
const daylightSky = (dir: d.v3f) => {
  'use gpu';
  const sky = std.mix(
    d.vec3f(0.42, 0.56, 0.74),
    d.vec3f(0.1, 0.24, 0.52),
    std.pow(std.saturate(dir.y), 0.55),
  );
  return std.mix(d.vec3f(0.012, 0.012, 0.014), sky, std.smoothstep(-0.02, 0.08, dir.y));
};

/** LOD tiers, the height slice, the Perlin dissolve and the scan wave; collision is per cloud. */
const editBase = (splat: splats.Splat, level: number) => {
  'use gpu';
  const u = effectUniform.$;
  const out = splats.Splat(splat);
  if (u.mode === 1) {
    let tint = d.vec3f(0.16, 0.88, 0.48);
    if (level === 1) tint = d.vec3f(0.96, 0.7, 0.16);
    else if (level === 2) tint = d.vec3f(0.28, 0.6, 0.98);
    else if (level >= 3) tint = d.vec3f(0.72, 0.34, 0.94);
    out.color = std.mix(out.color, tint, 0.62);
  }
  if (u.mode === 4) {
    const dist = out.position.y - u.sliceY;
    if (dist > 0.08) {
      out.opacity = 0;
      return out;
    }
    const rim = std.exp(-dist * dist * 420) * std.smoothstep(0.08, -0.02, dist);
    out.color = std.mix(out.color, d.vec3f(1.0, 0.84, 0.52), rim * 0.85);
    out.scale = out.scale * (1 - rim * 0.25);
  }
  if (u.mode === 5 && u.dissolve > 0.001) {
    const p = out.position * 0.28;
    const n1 = perlin3d.sample(p + d.vec3f(0, u.time * 0.18, 0));
    const n2 = perlin3d.sample(p + d.vec3f(11.3, 4.7, u.time * 0.18));
    const n3 = perlin3d.sample(p + d.vec3f(-6.1, u.time * 0.18, 8.9));
    const lift = u.dissolve * (0.5 + 0.5 * std.abs(n1));
    out.position = out.position + d.vec3f(n2, std.abs(n1) * 1.6 + 0.3, n3) * (lift * 2.8);
    out.scale = out.scale * std.max(0.22, 1 - lift * 0.65);
    out.opacity = out.opacity * std.max(0, 1 - lift * 0.75);
  }
  if (u.waveStrength > 0.001) {
    const band = std.length(out.position - u.waveOrigin) - u.waveRadius;
    const ring = std.exp(-band * band * 2.6) * u.waveStrength;
    if (ring > 0.005) {
      out.scale = out.scale * (1 - ring * 0.45);
      out.color = std.mix(out.color, d.vec3f(0.95, 0.98, 1.0), ring * 0.65);
    }
  }
  return out;
};

/** `editBase` with the collision view of one cloud's field. */
const editOver = (field: CollisionField) => (splat: splats.Splat, level: number) => {
  'use gpu';
  const out = editBase(splat, level);
  const u = effectUniform.$;
  if (u.mode === 2) {
    out.color = field.shade(out.color, out.position * u.cloudSize + u.cloudPos, u.eye);
  }
  return out;
};

/** Splats in every leaf's coarsest nonempty LOD. */
function countBaseline({ children, lods }: splats.LodNode): number {
  if (children?.length) return children.reduce((sum, child) => sum + countBaseline(child), 0);
  const levels = Object.entries(lods ?? {}).filter(([, range]) => range && range.count > 0);
  return levels.reduce(
    (best, [key, range]) => (Number(key) > best[0] ? [Number(key), range!.count] : best),
    [-1, 0],
  )[1];
}

/** Fits a dropped capture into a 6 m volume in front of the walker. */
function fitDropped({ min, max }: splats.Bounds) {
  const size = 6 / Math.max(max[0] - min[0], max[1] - min[1], max[2] - min[2], 1e-3);
  const position = [0, 1, 2].map(
    (i) => -((min[i]! + max[i]!) * 0.5) * size + (i === 1 ? 1.5 : 0),
  ) as [number, number, number];
  const place = (v: readonly number[]) =>
    v.map((x, i) => x * size + position[i]!) as [number, number, number];
  return { position, size, worldBounds: { min: place(min), max: place(max) } };
}

const fmt = (n: number) =>
  n >= 1_000_000
    ? `${(n / 1_000_000).toFixed(1)}M`
    : n >= 1000
      ? `${(n / 1000).toFixed(1)}k`
      : `${n}`;

type V3 = [number, number, number];

const input = (plus: boolean, minus: boolean) => (plus ? 1 : 0) - (minus ? 1 : 0);

/**
 * First-person walkthrough of a 5-million-Gaussian sunlit penthouse streamed across four
 * antialiased SOG v3 LOD tiers, with one-shot GPU collision baking and continuous swept sliding.
 */
export async function createScene(root: TgpuRoot, surface: Surface, options: SplatWorldOptions) {
  const own = owner();
  const maxBudget = options.capacity ?? 1_500_000;
  const values = {
    budget: Math.min(1_050_000, maxBudget),
    splatScale: 1.0,
    collision: true,
    effect: 'none' as Effect,
    slice: 2.2,
  };
  const screen = own(
    targets.create(root, surface, {
      hdr: { format: 'rgba16float', sampled: true },
      depth: { format: 'depth24plus' },
    }),
  );

  const first = PRESETS[0]!;
  const eye: V3 = [...first.eye];
  const vel: V3 = [0, 0, 0];
  let eyeOffset = first.eye[1];
  let yaw = first.yaw;
  let pitch = first.pitch;
  let goalYaw = yaw;
  let goalPitch = pitch;

  const view = cameras.custom(root);
  const viewMat = mat4.create();
  const projMat = mat4.create();
  const target = new Float32Array(3);
  const up = [0, 1, 0] as const;
  const syncCamera = () => {
    const cp = Math.cos(pitch);
    target.set([
      eye[0] + Math.sin(yaw) * cp,
      eye[1] + Math.sin(pitch),
      eye[2] + Math.cos(yaw) * cp,
    ]);
    mat4.lookAt(eye, target, up, viewMat);
    const aspect = Math.max(surface.width, 1) / Math.max(surface.height, 1);
    mat4.perspective(FOV, aspect, 0.05, 200, projMat);
    view.write(viewMat, projMat);
  };
  syncCamera();

  const fxUni = root.createUniform(EffectParams, {
    mode: 0,
    time: 0,
    sliceY: values.slice,
    dissolve: 0,
    waveOrigin: d.vec3f(3.4, 0.8, -1.8),
    waveRadius: -10,
    waveStrength: 0,
    cloudSize: 1,
    cloudPos: d.vec3f(0),
    eye: d.vec3f(...eye),
  });
  own({ destroy: () => fxUni.buffer.destroy() });

  const baselineCount = countBaseline(options.world.meta.tree);
  const decode = options.world.decode && { decode: options.world.decode };
  const lod = splats.readLod(options.world.meta, options.world.load, { degree: 2, ...decode });
  const worldField = own(createField(root, lod.bounds, 'residence-field'));
  const worldEdit = editOver(worldField);
  let worldBaked = false;
  let worldFailed = false;
  const world = own(
    splats.stream(root, lod, {
      camera: view,
      capacity: maxBudget,
      label: 'residence',
      onError: () => {
        if (worldBaked) return;
        worldFailed = true;
        world.setBudget(values.budget);
        settled?.();
      },
      edit: (s, chunk) => {
        'use gpu';
        return worldEdit(s, chunk.level);
      },
    }),
  );
  // The coarsest level alone while the collider bakes, then `values.budget`
  world.setBudget(1);
  const worldCollider = own(
    createCollider(root, world, worldField, {
      bounds: lod.bounds,
      initialEye: first.eye,
      label: 'residence-collider',
    }),
  );

  const scenePass = own(
    passes.create(root, {
      label: 'splat-world',
      camera: view,
      color: screen.hdr,
      depth: screen.depth,
      fills: [(cfg) => cfg.with(effectUniform, fxUni)],
    }),
  );
  const sky = environment.background(tgpu.fn([d.vec3f], d.vec3f)(daylightSky));
  scenePass.add(sky, world.drawing);
  const residence = { drawings: [sky, world.drawing] };
  // `splats` decodes display sRGB to linear and `finish` encodes it back, with no tone curve
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    tone: null,
    settings: { vignette: 0.14 },
  });
  await pipelines.compile([world, worldCollider, scenePass, final], options);

  // A dropped capture brings its own field and collider
  let custom:
    | {
        readonly cloud: splats.Splats;
        readonly collider: SplatCollider;
        readonly drawings: readonly passes.Drawing<splats.Corner>[];
        readonly position: V3;
        readonly size: number;
        readonly destroy: () => void;
        baked: boolean;
      }
    | undefined;
  let loadSerial = 0;
  const clearCustom = () => {
    custom?.destroy();
    custom = undefined;
  };
  const activeCollider = () => custom?.collider ?? worldCollider;

  let time = 0;
  let presetIndex = 0;
  let gliding = false;
  let glideGoal: V3 = [...first.eye];
  let dissolve = 0;
  let waveOrigin: V3 = [3.4, 0.8, -1.8];
  let waveAge = 99;
  let blockedFrames = 0;

  const held = {
    forward: false,
    back: false,
    left: false,
    right: false,
    up: false,
    down: false,
    fast: false,
  };
  const walk = Object.fromEntries(
    Object.keys(held).map((key) => [
      key,
      {
        press() {
          held[key as keyof typeof held] = true;
          gliding = false;
        },
        release() {
          held[key as keyof typeof held] = false;
        },
      },
    ]),
  ) as Bound<typeof ui>['walk'];

  let settled: (() => void) | undefined;
  const ready = new Promise<void>((resolve) => {
    settled = resolve;
  });

  const sendPulse = (origin: V3) => {
    waveOrigin = origin;
    waveAge = 0;
  };
  const pulseAhead = () =>
    sendPulse([eye[0] + Math.sin(yaw) * 2.6, eye[1] - 0.4, eye[2] + Math.cos(yaw) * 2.6]);
  const settleOffset = (active: SplatCollider, height = eye[1]) => {
    eyeOffset = clampOffset(height - active.ground(eye[0], eye[2]));
  };

  const applyPreset = (idx: number) => {
    presetIndex = idx % PRESETS.length;
    const preset = PRESETS[presetIndex]!;
    glideGoal = activeCollider().ready ? activeCollider().findClear(preset.eye) : [...preset.eye];
    gliding = true;
    vel.fill(0);
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      budget: {
        label: 'splat budget',
        min: Math.min(650_000, Math.floor(maxBudget * 0.5)),
        max: maxBudget,
        step: 50_000,
      },
      splatScale: { label: 'splat scale', min: 0.15, max: 1.2, step: 0.05 },
      collision: { label: 'gpu collision' },
      effect: { label: 'shader hook', options: EFFECTS },
      slice: { label: 'slice height', min: -0.5, max: 3.8, step: 0.05 },
    },
    write(key) {
      if ((key === undefined || key === 'budget') && worldBaked) world.setBudget(values.budget);
      if (key === undefined || key === 'splatScale') {
        world.settings.patch({ splatScale: values.splatScale });
        custom?.cloud.settings.patch({ splatScale: values.splatScale });
      }
      if (key === 'collision' && values.collision && activeCollider().ready)
        settleOffset(activeCollider());
      if (key === 'effect' && values.effect === 'scan wave') pulseAhead();
    },
    actions: {
      'next viewpoint': () => {
        if (!custom) return applyPreset(presetIndex + 1);
        loadSerial++;
        clearCustom();
        applyPreset(0);
      },
      'send scan wave': pulseAhead,
    },
    readouts: {
      drawn: () => fmt(custom ? custom.cloud.capacity : world.drawn),
      resident: () =>
        custom
          ? 'dropped scan'
          : world.loading > 0
            ? 'streaming…'
            : `${fmt(world.resident)} / ${fmt(lod.count)}`,
      tiers: () => (custom ? '—' : world.levels.map(fmt).join(' · ')),
      colliders: () => {
        if (!values.collision) return 'off';
        if (!activeCollider().ready) return 'baking…';
        return `${fmt(activeCollider().solidCount)} cells${blockedFrames > 0 ? ' · wall' : ''}`;
      },
    },
  };

  let lastX = 0;
  let lastY = 0;
  const ray: cameras.CpuRay = { origin: [0, 0, 0], direction: [0, 0, -1] };
  const pointing: Pointing = {
    drag(x, y, start) {
      if (!start) {
        goalYaw += (x - lastX) * 2.8;
        goalPitch = Math.max(-1.15, Math.min(1.15, goalPitch + (y - lastY) * 2.0));
      } else gliding = false;
      lastX = x;
      lastY = y;
    },
    zoom(by) {
      // Wheel and pinch push the walker, capped at RUN_SPEED to bound the sweep's work
      gliding = false;
      const step = -Math.log(Math.max(0.25, Math.min(4, by))) * 1.4;
      vel[0] += Math.sin(yaw) * step * 6;
      vel[2] += Math.cos(yaw) * step * 6;
      const speed = Math.hypot(vel[0], vel[2]);
      if (speed > RUN_SPEED) {
        vel[0] *= RUN_SPEED / speed;
        vel[2] *= RUN_SPEED / speed;
      }
    },
    press(x, y) {
      // Where the ray crosses 0.6 m, or 3 m along it
      view.rayAt(x, y, ray);
      const { origin: o, direction: r } = ray;
      const t = Math.abs(r[1]!) > 1e-3 ? (0.6 - o[1]!) / r[1]! : 0;
      if (t > 0.2 && t < 30) sendPulse([o[0]! + r[0]! * t, 0.6, o[2]! + r[2]! * t]);
      else sendPulse([o[0]! + r[0]! * 3, o[1]! + r[1]! * 3, o[2]! + r[2]! * 3]);
    },
  };

  const boundUi: Bound<typeof ui> = {
    walk,
    splat: async (picked) => {
      const serial = ++loadSerial;
      const data = await splats.read(new Uint8Array(picked.bytes), {
        degree: 3,
        maxCount: 1_500_000,
        ...decode,
      });
      if (serial !== loadSerial) return splats.close(data);
      const fit = fitDropped(data.bounds);
      const dropEye: V3 = [0, 1.6, -6.5];
      const slot = owner();
      let adopted = false;
      try {
        const field = slot(createField(root, fit.worldBounds, 'dropped-field'));
        const droppedEdit = editOver(field);
        const cloud = slot(
          splats.create(root, data, {
            label: 'dropped-splat',
            settings: { position: fit.position, size: fit.size, splatScale: values.splatScale },
            edit: (s) => {
              'use gpu';
              return droppedEdit(s, 0);
            },
          }),
        );
        const collider = slot(
          createCollider(root, cloud, field, {
            bounds: fit.worldBounds,
            initialEye: dropEye,
            label: 'dropped-collider',
          }),
        );
        scenePass.add(cloud.drawing);
        slot(() => scenePass.remove(cloud.drawing));
        await pipelines.compile([cloud, collider, scenePass]);
        if (serial !== loadSerial) return;
        clearCustom();
        const { position, size } = fit;
        const drawings = [sky, cloud.drawing];
        custom = { cloud, collider, drawings, position, size, destroy: slot.destroy, baked: false };
        adopted = true;
        eye.splice(0, 3, ...dropEye);
        eyeOffset = dropEye[1];
        vel.fill(0);
        yaw = goalYaw = 0;
        pitch = goalPitch = -0.05;
        gliding = false;
      } finally {
        splats.close(data);
        if (!adopted) slot.destroy();
      }
    },
  };

  const stepWalk = (dt: number, active: SplatCollider) => {
    if (dt <= 0) return;
    if (gliding) {
      const to = PRESETS[presetIndex]!;
      const a = clock.ease(dt, 3.6);
      for (let i = 0; i < 3; i++) eye[i] += (glideGoal[i]! - eye[i]!) * a;
      // The shorter way round
      let dyaw = ((to.yaw - yaw + Math.PI) % (Math.PI * 2)) - Math.PI;
      if (dyaw < -Math.PI) dyaw += Math.PI * 2;
      yaw += dyaw * a;
      pitch += (to.pitch - pitch) * a;
      goalYaw = yaw;
      goalPitch = pitch;
      if (active.ready) settleOffset(active);
      gliding =
        Math.hypot(glideGoal[0] - eye[0], glideGoal[1] - eye[1], glideGoal[2] - eye[2]) >= 0.02 ||
        Math.abs(dyaw) >= 0.005 ||
        Math.abs(to.pitch - pitch) >= 0.005;
      return;
    }

    const lookEase = clock.ease(dt, 18);
    yaw += (goalYaw - yaw) * lookEase;
    pitch += (goalPitch - pitch) * lookEase;
    const forward = input(held.forward, held.back);
    const right = input(held.right, held.left);
    const speed = held.fast ? RUN_SPEED : WALK_SPEED;
    // Strafe along forward × up = (-cos yaw, 0, sin yaw)
    let wantX = Math.sin(yaw) * forward - Math.cos(yaw) * right;
    let wantZ = Math.cos(yaw) * forward + Math.sin(yaw) * right;
    const len = Math.hypot(wantX, wantZ);
    if (len > 1) {
      wantX /= len;
      wantZ /= len;
    }
    const ease = clock.ease(dt, 11);
    vel[0] += (wantX * speed - vel[0]) * ease;
    vel[1] += (input(held.up, held.down) * VERTICAL_SPEED - vel[1]) * ease;
    vel[2] += (wantZ * speed - vel[2]) * ease;

    if (values.collision && (custom || !worldFailed)) {
      // Hold still while the field bakes
      if (!active.ready) return void vel.fill(0);
      if (active.move(eye, vel, dt)) blockedFrames = 8;
      else if (blockedFrames > 0) blockedFrames--;
      eyeOffset = clampOffset(eyeOffset + vel[1] * dt);
      eye[1] = active.ground(eye[0], eye[2]) + eyeOffset;
    } else {
      for (let i = 0; i < 3; i++) eye[i] += vel[i]! * dt;
      if (blockedFrames > 0) blockedFrames--;
    }
  };

  return {
    settings,
    pointing,
    ui: boundUi,
    ready,
    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 0.05);
      time += dt;
      stepWalk(dt, activeCollider());
      syncCamera();
      screen.fit();

      const mode = EFFECTS.indexOf(values.effect);
      dissolve += ((mode === 5 ? 1 : 0) - dissolve) * clock.ease(dt, 2.5);
      if (mode === 3 && waveAge > 3.8) waveAge = 0;
      waveAge += dt;
      fxUni.write({
        mode,
        time,
        sliceY: values.slice,
        dissolve,
        waveOrigin: d.vec3f(...waveOrigin),
        waveRadius: waveAge * 7.5,
        waveStrength:
          waveAge < 3.4
            ? Math.sin(Math.min(1, waveAge / 0.25) * Math.PI * 0.5) * Math.max(0, 1 - waveAge / 3.4)
            : 0,
        cloudSize: custom ? custom.size : 1,
        cloudPos: custom ? d.vec3f(...custom.position) : d.vec3f(0),
        eye: d.vec3f(...eye),
      });

      if (custom) {
        if (!custom.collider.ready) custom.collider.record(frame);
        if (custom.collider.ready && !custom.baked) {
          custom.baked = true;
          settleOffset(custom.collider);
        }
        const cp = frame.encoder.beginComputePass({ label: 'sort dropped splat' });
        custom.cloud.sort(cp);
        cp.end();
        scenePass.record(frame, custom);
      } else {
        const moved = world.update(frame);
        if (
          !worldBaked &&
          world.drawn >= Math.min(baselineCount, maxBudget) &&
          world.drawn > 0 &&
          world.loading === 0
        ) {
          worldCollider.record(frame);
        }
        let bakedThisFrame = false;
        if (worldCollider.ready && !worldBaked) {
          worldBaked = bakedThisFrame = true;
          world.setBudget(values.budget);
          // Starts on the clear ground nearest the first viewpoint, behind the loading screen
          const clear = worldCollider.findClear(first.eye);
          eye[0] = clear[0];
          eye[2] = clear[2];
          settleOffset(worldCollider, first.eye[1]);
          eye[1] = worldCollider.ground(eye[0], eye[2]) + eyeOffset;
          syncCamera();
        }
        const cp = frame.encoder.beginComputePass({ label: 'sort streamed splats' });
        world.sort(cp);
        cp.end();
        scenePass.record(frame, residence);
        if (worldBaked && !bakedThisFrame && !moved && world.drawn > 0 && world.loading === 0) {
          settled?.();
        }
      }
      final.record(frame, surface.view(frame));
    },
    destroy() {
      loadSerial++;
      clearCustom();
      own.destroy();
    },
  };
}
