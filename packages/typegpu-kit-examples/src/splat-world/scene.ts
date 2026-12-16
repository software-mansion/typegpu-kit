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

/** Curated first-person vantage points inside the Residence penthouse. */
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
const MIN_EYE_OFFSET = 1.0;
const MAX_EYE_OFFSET = 2.45;

const EffectParams = d.struct({
  mode: d.u32,
  time: d.f32,
  sliceY: d.f32,
  dissolve: d.f32,
  waveOrigin: d.vec3f,
  waveRadius: d.f32,
  waveStrength: d.f32,
  cloudSize: d.f32,
  pad0: d.f32,
  pad1: d.f32,
  cloudPos: d.vec3f,
  pad2: d.f32,
  eye: d.vec3f,
  pad3: d.f32,
});

const effectUniform = tgpu.accessor(EffectParams);

/**
 * Daytime sky above the horizon fading to a dark ground floor below, matching the black training
 * background that 3DGS captures rely on where surface shadows have partial opacity.
 */
const daylightSky = (dir: d.v3f) => {
  'use gpu';
  const y = std.saturate(dir.y);
  const horizon = d.vec3f(0.42, 0.56, 0.74);
  const zenith = d.vec3f(0.1, 0.24, 0.52);
  const sky = std.mix(horizon, zenith, std.pow(y, 0.55));
  const ground = d.vec3f(0.012, 0.012, 0.014);
  return std.mix(ground, sky, std.smoothstep(-0.02, 0.08, dir.y));
};

/**
 * Shared `'use gpu'` splat edit hook for LOD inspection, scan waves, height cross-section and
 * Perlin dissolve. Mode 2 (`collision`) is layered per-cloud over its own `CollisionField`.
 */
const editBase = (splat: splats.Splat, level: number) => {
  'use gpu';
  const u = effectUniform.$;
  const out = splats.Splat(splat);

  // Mode 1: live spatial LOD tier inspector (emerald -> gold -> sky -> violet)
  if (u.mode === 1) {
    let tint = d.vec3f(0.16, 0.88, 0.48);
    if (level === 1) tint = d.vec3f(0.96, 0.7, 0.16);
    else if (level === 2) tint = d.vec3f(0.28, 0.6, 0.98);
    else if (level >= 3) tint = d.vec3f(0.72, 0.34, 0.94);
    out.color = std.mix(out.color, tint, 0.62);
  }

  // Mode 4: architectural height cross-section with a luminous rim right on the cut plane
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

  // Mode 5: Perlin curl-like lift & dissolve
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

  // Active radial scan wave (triggered by tap, button, or continuous 'scan wave' mode)
  if (u.waveStrength > 0.001) {
    const dVec = out.position - u.waveOrigin;
    const dist = std.length(dVec);
    const band = dist - u.waveRadius;
    const ring = std.exp(-band * band * 2.6) * u.waveStrength;
    if (ring > 0.005) {
      out.scale = out.scale * (1 - ring * 0.45);
      out.color = std.mix(out.color, d.vec3f(0.95, 0.98, 1.0), ring * 0.65);
    }
  }

  return out;
};

/** Counts total splats across every manifest leaf's coarsest nonempty LOD range. */
function countBaseline(node: splats.LodNode): number {
  if (node.children && node.children.length > 0) {
    let total = 0;
    for (const child of node.children) total += countBaseline(child);
    return total;
  }
  if (!node.lods) return 0;
  let coarsest = -1;
  let count = 0;
  for (const [key, range] of Object.entries(node.lods)) {
    const lvl = Number(key);
    if (range && range.count > 0 && lvl > coarsest) {
      coarsest = lvl;
      count = range.count;
    }
  }
  return count;
}

/** Fits a user-dropped capture into a comfortable viewing volume in front of the walker. */
function fitDropped(bounds: splats.Bounds) {
  const cx = (bounds.min[0] + bounds.max[0]) * 0.5;
  const cy = (bounds.min[1] + bounds.max[1]) * 0.5;
  const cz = (bounds.min[2] + bounds.max[2]) * 0.5;
  const span = Math.max(
    bounds.max[0] - bounds.min[0],
    bounds.max[1] - bounds.min[1],
    bounds.max[2] - bounds.min[2],
    1e-3,
  );
  const size = 6 / span;
  const position: [number, number, number] = [-cx * size, -cy * size + 1.5, -cz * size];
  const worldBounds: splats.Bounds = {
    min: [
      bounds.min[0] * size + position[0],
      bounds.min[1] * size + position[1],
      bounds.min[2] * size + position[2],
    ],
    max: [
      bounds.max[0] * size + position[0],
      bounds.max[1] * size + position[1],
      bounds.max[2] * size + position[2],
    ],
  };
  return { position, size, worldBounds };
}

/** Formats a splat or cell count concisely (`448k`, `1.2M`). */
const fmt = (n: number) =>
  n >= 1_000_000
    ? `${(n / 1_000_000).toFixed(1)}M`
    : n >= 1000
      ? `${(n / 1000).toFixed(1)}k`
      : `${n}`;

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

  // First-person walk camera state
  const first = PRESETS[0]!;
  const eye: [number, number, number] = [first.eye[0], first.eye[1], first.eye[2]];
  const vel: [number, number, number] = [0, 0, 0];
  let eyeOffset = first.eye[1];
  let yaw = first.yaw;
  let pitch = first.pitch;
  let goalYaw = yaw;
  let goalPitch = pitch;

  const view = cameras.custom(root);
  const viewMat = mat4.create();
  const projMat = mat4.create();
  const lookAtTarget = new Float32Array(3);
  const upVec = [0, 1, 0] as const;

  const syncCamera = () => {
    const cp = Math.cos(pitch);
    const fx = Math.sin(yaw) * cp;
    const fy = Math.sin(pitch);
    const fz = Math.cos(yaw) * cp;
    lookAtTarget[0] = eye[0] + fx;
    lookAtTarget[1] = eye[1] + fy;
    lookAtTarget[2] = eye[2] + fz;
    mat4.lookAt(eye, lookAtTarget, upVec, viewMat);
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
    pad0: 0,
    pad1: 0,
    cloudPos: d.vec3f(0),
    pad2: 0,
    eye: d.vec3f(eye[0], eye[1], eye[2]),
    pad3: 0,
  });
  own({ destroy: () => fxUni.buffer.destroy() });

  const baselineCount = countBaseline(options.world.meta.tree);
  const lod = splats.readLod(options.world.meta, options.world.load, {
    degree: 2,
    ...(options.world.decode && { decode: options.world.decode }),
  });

  // Allocate the persistent GPU collision field first so `world`'s edit hook closes over it directly
  const worldField = own(createField(root, lod.bounds, 'residence-field'));

  const world = own(
    splats.stream(root, lod, {
      camera: view,
      capacity: maxBudget,
      label: 'residence',
      onError: () => {
        if (!worldBaked) {
          worldFailed = true;
          world.setBudget(values.budget);
          settled?.();
        }
      },
      edit: (s, chunk) => {
        'use gpu';
        const out = editBase(s, chunk.level);
        const u = effectUniform.$;
        if (u.mode === 2) {
          out.color = worldField.shade(out.color, out.position * u.cloudSize + u.cloudPos, u.eye);
        }
        return out;
      },
    }),
  );
  // Hold at baseline coarsest LOD during initial collision bake, then restore `values.budget`
  world.setBudget(1);
  let worldBaked = false;
  let worldFailed = false;

  const worldCollider = own(
    createCollider(root, world, worldField, {
      bounds: lod.bounds,
      initialEye: first.eye,
      label: 'residence-collider',
    }),
  );

  const scenePass = own(
    passes
      .create(root, {
        label: 'splat-world',
        camera: view,
        color: screen.hdr,
        depth: screen.depth,
      })
      .beneath((cfg) => cfg.with(effectUniform, fxUni)),
  );
  const skyDraw = scenePass.add(environment.background(tgpu.fn([d.vec3f], d.vec3f)(daylightSky)));
  const worldDraw = scenePass.add(world.drawing);

  // Pure photographic display: `splats` decodes display sRGB -> linear, `finish` encodes linear -> sRGB
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    tone: null,
    settings: { vignette: 0.14 },
  });

  await pipelines.compile([world, worldCollider, scenePass, final], options);

  // Optional user-dropped custom capture with its own independent collision field + baker
  interface CustomSlot {
    readonly cloud: splats.Splats;
    readonly field: CollisionField;
    readonly collider: SplatCollider;
    readonly drawn: passes.Drawn;
    readonly position: readonly [number, number, number];
    readonly size: number;
    readonly destroy: () => void;
    baked: boolean;
  }
  let custom: CustomSlot | undefined;
  let loadSerial = 0;

  const clearCustom = () => {
    custom?.destroy();
    custom = undefined;
  };

  let time = 0;
  let presetIndex = 0;
  let gliding = false;
  let glideGoal: [number, number, number] = [first.eye[0], first.eye[1], first.eye[2]];
  let dissolve = 0;
  let waveOrigin: [number, number, number] = [3.4, 0.8, -1.8];
  let waveAge = 99;
  let blockedFrames = 0;

  // Held walk inputs from keyboard (WASD / Arrows / Q / E / Shift) and mobile pads
  const held = {
    forward: false,
    back: false,
    left: false,
    right: false,
    up: false,
    down: false,
    fast: false,
  };
  const bindHeld = (key: keyof typeof held) => ({
    press() {
      held[key] = true;
      gliding = false;
    },
    release() {
      held[key] = false;
    },
  });

  let settled: (() => void) | undefined;
  const ready = new Promise<void>((resolve) => {
    settled = resolve;
  });

  const sendPulse = (origin: [number, number, number]) => {
    waveOrigin = origin;
    waveAge = 0;
  };

  const applyPreset = (idx: number) => {
    presetIndex = idx % PRESETS.length;
    const preset = PRESETS[presetIndex]!;
    const active = custom?.collider ?? worldCollider;
    glideGoal = active.ready
      ? active.findClear(preset.eye)
      : [preset.eye[0], preset.eye[1], preset.eye[2]];
    gliding = true;
    vel[0] = vel[1] = vel[2] = 0;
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
      if ((key === undefined || key === 'budget') && worldBaked) {
        world.setBudget(values.budget);
      }
      if (key === undefined || key === 'splatScale') {
        world.settings.patch({ splatScale: values.splatScale });
        custom?.cloud.settings.patch({ splatScale: values.splatScale });
      }
      if (key === 'collision' && values.collision) {
        const active = custom?.collider ?? worldCollider;
        if (active.ready) {
          eyeOffset = Math.max(
            MIN_EYE_OFFSET,
            Math.min(MAX_EYE_OFFSET, eye[1] - active.ground(eye[0], eye[2])),
          );
        }
      }
      if (key === 'effect' && values.effect === 'scan wave') {
        const ahead = 2.6;
        sendPulse([eye[0] + Math.sin(yaw) * ahead, eye[1] - 0.4, eye[2] + Math.cos(yaw) * ahead]);
      }
    },
    actions: {
      'next viewpoint': () => {
        if (custom) {
          loadSerial++;
          clearCustom();
          applyPreset(0);
        } else {
          applyPreset(presetIndex + 1);
        }
      },
      'send scan wave': () => {
        const ahead = 2.6;
        sendPulse([eye[0] + Math.sin(yaw) * ahead, eye[1] - 0.4, eye[2] + Math.cos(yaw) * ahead]);
      },
    },
    readouts: {
      drawn: () => (custom ? fmt(custom.cloud.capacity) : fmt(world.drawn)),
      resident: () =>
        custom
          ? 'dropped scan'
          : world.loading > 0
            ? 'streaming…'
            : `${fmt(world.resident)} / ${fmt(lod.count)}`,
      tiers: () => (custom ? '—' : world.levels.map(fmt).join(' · ')),
      colliders: () => {
        if (!values.collision) return 'off';
        const active = custom?.collider ?? worldCollider;
        if (!active.ready) return 'baking…';
        const n = fmt(active.solidCount);
        return blockedFrames > 0 ? `${n} cells · wall` : `${n} cells`;
      },
    },
  };

  let lastDragX = 0;
  let lastDragY = 0;
  const ray: cameras.CpuRay = { origin: [0, 0, 0], direction: [0, 0, -1] };

  const pointing: Pointing = {
    drag(x, y, start) {
      if (start) {
        lastDragX = x;
        lastDragY = y;
        gliding = false;
        return;
      }
      const dx = x - lastDragX;
      const dy = y - lastDragY;
      lastDragX = x;
      lastDragY = y;
      goalYaw += dx * 2.8;
      goalPitch = Math.max(-1.15, Math.min(1.15, goalPitch + dy * 2.0));
    },
    zoom(by) {
      // Wheel / pinch steps smoothly forward/back, capped at RUN_SPEED to bound CPU sweep work
      gliding = false;
      const step = -Math.log(Math.max(0.25, Math.min(4, by))) * 1.4;
      vel[0] += Math.sin(yaw) * step * 6;
      vel[2] += Math.cos(yaw) * step * 6;
      const speed = Math.hypot(vel[0], vel[2]);
      if (speed > RUN_SPEED) {
        const scale = RUN_SPEED / speed;
        vel[0] *= scale;
        vel[2] *= scale;
      }
    },
    press(x, y) {
      view.rayAt(x, y, ray);
      const dy = ray.direction[1]!;
      if (Math.abs(dy) > 1e-3) {
        const t = (0.6 - ray.origin[1]!) / dy;
        if (t > 0.2 && t < 30) {
          sendPulse([
            ray.origin[0]! + ray.direction[0]! * t,
            0.6,
            ray.origin[2]! + ray.direction[2]! * t,
          ]);
          return;
        }
      }
      sendPulse([
        ray.origin[0]! + ray.direction[0]! * 3,
        ray.origin[1]! + ray.direction[1]! * 3,
        ray.origin[2]! + ray.direction[2]! * 3,
      ]);
    },
  };

  const boundUi: Bound<typeof ui> = {
    walk: {
      forward: bindHeld('forward'),
      back: bindHeld('back'),
      left: bindHeld('left'),
      right: bindHeld('right'),
      up: bindHeld('up'),
      down: bindHeld('down'),
      fast: bindHeld('fast'),
    },
    splat: async (picked) => {
      const serial = ++loadSerial;
      const bytes = new Uint8Array(picked.bytes);
      const data = await splats.read(bytes, {
        degree: 3,
        maxCount: 1_500_000,
        ...(options.world.decode && { decode: options.world.decode }),
      });
      if (serial !== loadSerial) return;
      const fit = fitDropped(data.bounds);
      const dropEye: [number, number, number] = [0, 1.6, -6.5];
      const slot = owner();
      let adopted = false;
      try {
        const field = slot(createField(root, fit.worldBounds, 'dropped-field'));
        const cloud = slot(
          splats.create(root, data, {
            label: 'dropped-splat',
            settings: { position: fit.position, size: fit.size, splatScale: values.splatScale },
            edit: (s) => {
              'use gpu';
              const out = editBase(s, 0);
              const u = effectUniform.$;
              if (u.mode === 2) {
                out.color = field.shade(out.color, out.position * u.cloudSize + u.cloudPos, u.eye);
              }
              return out;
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
        const drawn = slot(scenePass.add(cloud.drawing));
        await pipelines.compile([cloud, collider, drawn]);
        if (serial !== loadSerial) return;
        clearCustom();
        custom = {
          cloud,
          field,
          collider,
          drawn,
          position: fit.position,
          size: fit.size,
          destroy: slot.destroy,
          baked: false,
        };
        adopted = true;
        eye[0] = dropEye[0];
        eye[1] = dropEye[1];
        eye[2] = dropEye[2];
        eyeOffset = dropEye[1];
        vel[0] = vel[1] = vel[2] = 0;
        yaw = goalYaw = 0;
        pitch = goalPitch = -0.05;
        gliding = false;
      } finally {
        if (!adopted) slot.destroy();
      }
    },
  };

  const stepWalk = (dt: number, activeCollider: SplatCollider) => {
    if (dt <= 0) return;

    if (gliding) {
      const to = PRESETS[presetIndex]!;
      const a = clock.ease(dt, 3.6);
      eye[0] += (glideGoal[0] - eye[0]) * a;
      eye[1] += (glideGoal[1] - eye[1]) * a;
      eye[2] += (glideGoal[2] - eye[2]) * a;
      // Shortest angular path for yaw
      let dyaw = ((to.yaw - yaw + Math.PI) % (Math.PI * 2)) - Math.PI;
      if (dyaw < -Math.PI) dyaw += Math.PI * 2;
      yaw += dyaw * a;
      pitch += (to.pitch - pitch) * a;
      goalYaw = yaw;
      goalPitch = pitch;
      if (activeCollider.ready) {
        eyeOffset = Math.max(
          MIN_EYE_OFFSET,
          Math.min(MAX_EYE_OFFSET, eye[1] - activeCollider.ground(eye[0], eye[2])),
        );
      }
      if (
        Math.hypot(glideGoal[0] - eye[0], glideGoal[1] - eye[1], glideGoal[2] - eye[2]) < 0.02 &&
        Math.abs(dyaw) < 0.005 &&
        Math.abs(to.pitch - pitch) < 0.005
      ) {
        gliding = false;
      }
      return;
    }

    const lookEase = clock.ease(dt, 18);
    yaw += (goalYaw - yaw) * lookEase;
    pitch += (goalPitch - pitch) * lookEase;

    const fInput = (held.forward ? 1 : 0) - (held.back ? 1 : 0);
    const rInput = (held.right ? 1 : 0) - (held.left ? 1 : 0);
    const uInput = (held.up ? 1 : 0) - (held.down ? 1 : 0);

    const speed = held.fast ? RUN_SPEED : WALK_SPEED;
    const fx = Math.sin(yaw);
    const fz = Math.cos(yaw);
    // Right-handed horizontal strafe vector: forward × up = (-cos(yaw), 0, sin(yaw))
    const rx = -fz;
    const rz = fx;

    let wantX = fx * fInput + rx * rInput;
    let wantZ = fz * fInput + rz * rInput;
    const horizLen = Math.hypot(wantX, wantZ);
    if (horizLen > 1) {
      wantX /= horizLen;
      wantZ /= horizLen;
    }

    const moveEase = clock.ease(dt, 11);
    vel[0] += (wantX * speed - vel[0]) * moveEase;
    vel[1] += (uInput * VERTICAL_SPEED - vel[1]) * moveEase;
    vel[2] += (wantZ * speed - vel[2]) * moveEase;

    if (values.collision && (custom || !worldFailed)) {
      if (!activeCollider.ready) {
        // Hold horizontal position while the one-shot collision field is baking
        vel[0] = vel[1] = vel[2] = 0;
        return;
      }
      const hit = activeCollider.move(eye, vel, dt);
      if (hit) blockedFrames = 8;
      else if (blockedFrames > 0) blockedFrames--;

      eyeOffset = Math.max(MIN_EYE_OFFSET, Math.min(MAX_EYE_OFFSET, eyeOffset + vel[1] * dt));
      eye[1] = activeCollider.ground(eye[0], eye[2]) + eyeOffset;
    } else {
      eye[0] += vel[0] * dt;
      eye[1] += vel[1] * dt;
      eye[2] += vel[2] * dt;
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

      const activeCollider = custom?.collider ?? worldCollider;
      stepWalk(dt, activeCollider);
      syncCamera();
      screen.fit();

      const mode = EFFECTS.indexOf(values.effect);
      dissolve += ((mode === 5 ? 1 : 0) - dissolve) * clock.ease(dt, 2.5);

      if (mode === 3 && waveAge > 3.8) {
        waveAge = 0;
      }
      waveAge += dt;
      const waveRadius = waveAge * 7.5;
      const waveStrength =
        waveAge < 3.4
          ? Math.sin(Math.min(1, waveAge / 0.25) * Math.PI * 0.5) * Math.max(0, 1 - waveAge / 3.4)
          : 0;

      fxUni.write({
        mode,
        time,
        sliceY: values.slice,
        dissolve,
        waveOrigin: d.vec3f(waveOrigin[0], waveOrigin[1], waveOrigin[2]),
        waveRadius,
        waveStrength,
        cloudSize: custom ? custom.size : 1,
        pad0: 0,
        pad1: 0,
        cloudPos: custom
          ? d.vec3f(custom.position[0], custom.position[1], custom.position[2])
          : d.vec3f(0),
        pad2: 0,
        eye: d.vec3f(eye[0], eye[1], eye[2]),
        pad3: 0,
      });

      if (custom) {
        if (!custom.collider.ready) {
          custom.collider.record(frame);
        }
        if (custom.collider.ready && !custom.baked) {
          custom.baked = true;
          eyeOffset = Math.max(
            MIN_EYE_OFFSET,
            Math.min(MAX_EYE_OFFSET, eye[1] - custom.collider.ground(eye[0], eye[2])),
          );
        }
        const cp = frame.encoder.beginComputePass({ label: 'sort dropped splat' });
        custom.cloud.sort(cp);
        cp.end();
        scenePass.record(frame, [skyDraw, custom.drawn]);
      } else {
        const moved = world.update(frame);
        const bakeTarget = Math.min(baselineCount, maxBudget);
        if (!worldBaked && world.drawn >= bakeTarget && world.drawn > 0 && world.loading === 0) {
          worldCollider.record(frame);
        }
        let bakedThisFrame = false;
        if (worldCollider.ready && !worldBaked) {
          worldBaked = true;
          bakedThisFrame = true;
          world.setBudget(values.budget);
          // Snap starting pose to nearest clear ground-supported cell behind loading screen
          const clear = worldCollider.findClear(PRESETS[0]!.eye);
          eye[0] = clear[0];
          eye[2] = clear[2];
          eyeOffset = Math.max(
            MIN_EYE_OFFSET,
            Math.min(MAX_EYE_OFFSET, PRESETS[0]!.eye[1] - worldCollider.ground(eye[0], eye[2])),
          );
          eye[1] = worldCollider.ground(eye[0], eye[2]) + eyeOffset;
          syncCamera();
        }
        const cp = frame.encoder.beginComputePass({ label: 'sort streamed splats' });
        world.sort(cp);
        cp.end();
        scenePass.record(frame, [skyDraw, worldDraw]);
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
