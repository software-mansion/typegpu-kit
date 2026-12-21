import { linearToSrgb } from '@typegpu/color';
import { cameras, passes, pipelines, targets, tone, type Frame, type Surface } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import {
  common,
  d,
  std,
  tgpu,
  type TgpuComputePass,
  type TgpuRoot,
  type TgpuUniform,
} from 'typegpu';
import { dispatch, groups, kernel, volume } from './cells.ts';
import type { PlumeFluid } from './fluid.ts';
import {
  exposeShoulder,
  renderLampGlyph,
  sharedRimGain,
  sharedSpotGain,
  type LightRig,
} from './lights.ts';
import type { Turbulence } from './turbulence.ts';
import type { Voxelizer } from './voxelize.ts';

const MARCH_SCALE = 0.5;
const LIGHT_STEPS = 28;
const MAX_RAY_STEPS = 160;
const AMBIENT = 0.68;
const EXPOSURE = 1.12;

export const MarchParams = d.struct({
  density: d.f32,
  haze: d.f32,
  turbulence: d.f32,
  windSpeed: d.f32,
  time: d.f32,
});

const phaseHG = (cosine: number, g: number) => {
  'use gpu';
  const q = 1 + g * g - 2 * g * cosine;
  return (1 - g * g) / (q * std.sqrt(q));
};

const smokePhase = (cosine: number) => {
  'use gpu';
  return 0.77 * phaseHG(cosine, 0.27) + 0.23 * phaseHG(cosine, 0.7);
};

const extinctionOf = (mass: number, density: number) => {
  'use gpu';
  const x = std.max(0, mass - 0.0008) * 18.5;
  return density * 9 * (1 - std.exp(-0.44 * x * std.sqrt(std.max(x, 0.0001))));
};

/**
 * Half-resolution two-layer volumetric smoke and spotlight marcher with a pre-shaded 3D light
 * field (pre-multiplied spot/rim radiance + multiple scattering), opaque-core early exit, and
 * depth-aware bilateral presentation.
 */
export function createPlumeMarch(
  root: TgpuRoot,
  fluid: PlumeFluid,
  voxelizer: Voxelizer,
  turbulence: Turbulence,
  rig: TgpuUniform<typeof LightRig>,
  options: {
    readonly view: cameras.View;
    readonly surface: Surface;
    readonly picture: targets.Target<typeof targets.HDR>;
    readonly depth: targets.Target<typeof targets.DEPTH>;
  },
) {
  const { view, surface, picture, depth } = options;
  const [nx, ny, nz] = fluid.cells;
  const { cell } = fluid;
  const low = d.vec3f(...fluid.low);
  const high = d.vec3f(...fluid.high);
  const invExtent = d.vec3f(1 / (nx * cell), 1 / (ny * cell), 1 / (nz * cell));

  const reduced = targets.create(root, surface, {
    front: { format: 'rgba16float', sampled: true, scale: MARCH_SCALE },
    behind: { format: 'rgba16float', sampled: true, scale: MARCH_SCALE },
    nearest: { format: 'r32float', sampled: true, scale: MARCH_SCALE },
  });
  const smooth = root.createSampler({ minFilter: 'linear', magFilter: 'linear' });

  const pair = root.device.features.has('texture-formats-tier1') ? 'rg16float' : 'rgba16float';
  const medium = volume(root, fluid.cells, pair, 'plume smoke medium');
  // Stores (keySplatTrans, rimSplatTrans, keyAirRadiance, rimAirRadiance)
  const lightField = volume(root, fluid.cells, 'rgba16float', 'plume light field');
  const solidVol = voxelizer.volume;
  const turbTex = turbulence.texture;
  const turbRep = turbulence.repeat;

  const params = root.createUniform(MarchParams, {
    density: 1.15,
    haze: 0.044,
    turbulence: 0.9,
    windSpeed: 1.08,
    time: 0,
  });

  const slabFade = (world: d.v3f) => {
    'use gpu';
    const dMin = world - low;
    const dMax = high - world;
    const fx = std.smoothstep(0, 0.2, dMin.x) * std.smoothstep(0, 0.48, dMax.x);
    const fy = std.smoothstep(0, 0.18, dMin.y) * std.smoothstep(0, 0.18, dMax.y);
    const fz = std.smoothstep(0, 0.18, dMin.z) * std.smoothstep(0, 0.18, dMax.z);
    return fx * fy * fz;
  };

  const reduceKernel = kernel(({ id }) => {
    'use gpu';
    if (id.x >= nx || id.y >= ny || id.z >= nz) return;
    const cellIdx = d.vec3i(id);
    const mass = std.textureLoad(fluid.averaged.$, cellIdx, 0).x;
    const sv = std.textureLoad(solidVol.$, cellIdx, 0);
    const world = low + (d.vec3f(id) + 0.5) * cell;
    std.textureStore(
      medium.write.$,
      id,
      d.vec4f(extinctionOf(mass, params.$.density) * slabFade(world), sv.x, 0, 0),
    );
  });

  const traceToLamp = (origin: d.v3f, lampPos: d.v3f, originSolid: number) => {
    'use gpu';
    const delta = lampPos - origin;
    const dist = std.max(0.001, std.length(delta));
    const dir = delta / dist;
    const origUvw = (origin - low) * invExtent;
    const dirUvw = dir * invExtent;
    const solidStart = std.mix(0.01, 0.065, std.smoothstep(0.05, 0.35, originSolid));
    let smokeTau = d.f32(0);
    let solidTau = d.f32(0);
    let travel = d.f32(0);
    for (let k = d.i32(0); k < LIGHT_STEPS; k++) {
      const step = std.min(dist - travel, std.min(0.064, 0.022 + d.f32(k) * 0.0022));
      if (step <= 0.0005) break;
      const mid = travel + step * 0.5;
      const uvw = origUvw + dirUvw * mid;
      if (std.any(std.lt(uvw, d.vec3f())) || std.any(std.gt(uvw, d.vec3f(1)))) break;
      const sample = std.textureSampleLevel(medium.read.$, smooth.$, uvw, 0);
      smokeTau += sample.x * step * std.mix(0.65, 1, std.smoothstep(0.015, 0.075, mid));
      solidTau +=
        std.max(0, sample.y - 0.18) *
        step *
        30 *
        std.smoothstep(solidStart, solidStart + 0.045, mid);
      travel += step;
      if (solidTau > 6 || smokeTau > 6.5) break;
    }
    const splatTrans = std.exp(-smokeTau * 1.15);
    const ms = 0.78 * std.exp(-smokeTau * 2.1) + 0.22 * std.exp(-smokeTau * 0.34);
    return d.vec2f(splatTrans, ms * std.exp(-solidTau));
  };

  const illuminateKernel = kernel(({ id }) => {
    'use gpu';
    if (id.x >= nx || id.y >= ny || id.z >= nz) return;
    const med = std.textureLoad(medium.read.$, d.vec3i(id), 0);
    const world = low + (d.vec3f(id) + 0.5) * cell;
    const r = rig.$;
    const nearSurface = med.y > 0.001;

    const keyGain = sharedSpotGain(r.key, world);
    let keyTrans = d.f32(1);
    let keyRad = d.f32(0);
    if (nearSurface || keyGain > 0.0004) {
      const kp = traceToLamp(world, r.key.position, med.y);
      keyTrans = kp.x;
      keyRad = keyGain * kp.y * 0.6;
    }

    let rimTrans = d.f32(1);
    let rimRad = d.f32(0);
    if (med.x > 0.0001 || nearSurface) {
      const rimGain = sharedRimGain(r.rim, world);
      if (nearSurface || rimGain > 0.0004) {
        const rp = traceToLamp(world, r.rim.position, med.y);
        rimTrans = rp.x;
        rimRad = rimGain * rp.y * 0.58;
      }
    }
    std.textureStore(lightField.write.$, id, d.vec4f(keyTrans, rimTrans, keyRad, rimRad));
  });

  const probeSurface = (uv: d.v2f) => {
    'use gpu';
    const dims = d.vec2i(std.textureDimensions(depth.$));
    const center = std.clamp(d.vec2i(uv * d.vec2f(dims)), d.vec2i(), dims - 1);
    const last = dims - 1;
    const cam = cameras.current.$;
    let nearest = d.f32(3.4e38);
    for (const dy of tgpu.unroll([-1, 0, 1])) {
      for (const dx of tgpu.unroll([-1, 0, 1])) {
        const p = std.clamp(center + d.vec2i(dx, dy), d.vec2i(), last);
        nearest = std.min(nearest, cameras.distanceOf(cam, std.textureLoad(depth.$, p, 0)));
      }
    }
    const centerAlpha = std.textureLoad(picture.$, center, 0).w;
    let minAlpha = centerAlpha;
    if (nearest < 25) {
      for (const dy of tgpu.unroll([-1, 0, 1])) {
        for (const dx of tgpu.unroll([-1, 0, 1])) {
          const p = std.clamp(center + d.vec2i(dx, dy), d.vec2i(), last);
          minAlpha = std.min(minAlpha, std.textureLoad(picture.$, p, 0).w);
        }
      }
    }
    return d.vec3f(nearest, minAlpha, centerAlpha);
  };

  const marching = passes.create(root, {
    label: 'plume-march',
    camera: view,
    color: reduced.front,
    outputs: {
      behind: { target: reduced.behind },
      nearest: { target: reduced.nearest },
    },
    shared: [picture, depth],
  });

  const marchFrag = tgpu.fragmentFn({
    in: { uv: d.vec2f, position: d.builtin.position },
    out: marching.out,
  })(({ uv, position }) => {
    'use gpu';
    const camera = cameras.current.$;
    const ray = cameras.rayOf(camera, uv * d.vec2f(2, -2) + d.vec2f(-1, 1));
    const surf = probeSurface(uv);
    let nearest = surf.x;
    const cosFwd = std.max(0.1, std.dot(ray.direction, cameras.forwardOf(camera)));
    const surfDist = nearest / cosFwd;

    const inverse = d.vec3f(1) / ray.direction;
    const near = (low - ray.origin) * inverse;
    const far = (high - ray.origin) * inverse;
    const enter = std.max(
      std.max(std.min(near.x, far.x), std.min(near.y, far.y)),
      std.max(std.min(near.z, far.z), 0),
    );
    const boxExit = std.min(
      std.min(std.max(near.x, far.x), std.max(near.y, far.y)),
      std.max(near.z, far.z),
    );
    if (boxExit <= enter) {
      return {
        color: d.vec4f(0, 0, 0, 1),
        behind: d.vec4f(0, 0, 0, 1),
        nearest: d.vec4f(nearest, 0, 0, 0),
      };
    }

    const mp = params.$;
    const r = rig.$;
    const hasHit = nearest < 25 && surfDist < boxExit;
    const opaqueCore = hasHit && surf.y > 0.985;
    const hasSplat = !hasHit && surf.z > 0.12;
    const needBehind = (hasHit && !opaqueCore) || hasSplat;
    const rayEnd = std.select(boxExit, std.max(enter, surfDist), opaqueCore);
    const splitT = std.select(rayEnd + 1, std.max(enter, surfDist), hasHit && !opaqueCore);

    const origUvw = (ray.origin - low) * invExtent;
    const dirUvw = ray.direction * invExtent;
    const shift = mp.time * mp.windSpeed * 0.18;
    const turbOrig =
      d.vec3f(
        ray.origin.x * 0.85 - ray.origin.y * 0.52,
        ray.origin.x * 0.52 + ray.origin.y * 0.85,
        ray.origin.z,
      ) *
        d.vec3f(0.68, 1.05, 1.05) -
      d.vec3f(shift * 0.8, shift * 0.2, 0);
    const turbDir =
      d.vec3f(
        ray.direction.x * 0.85 - ray.direction.y * 0.52,
        ray.direction.x * 0.52 + ray.direction.y * 0.85,
        ray.direction.z,
      ) * d.vec3f(0.68, 1.05, 1.05);

    randf.seed2(position.xy);
    let t = enter + randf.sample() * (cell * 0.45);
    let gathered = d.vec3f();
    let through = d.f32(1);
    let frontRgb = d.vec3f();
    let frontT = d.f32(1);
    let passedSplit = false;

    for (let i = d.i32(0); i < MAX_RAY_STEPS; i++) {
      if (!passedSplit && t >= splitT - 1e-5) {
        frontRgb = d.vec3f(gathered);
        frontT = through;
        gathered = d.vec3f();
        through = 1;
        passedSplit = true;
        t = splitT;
      }
      if (t >= rayEnd) break;
      if (through < 0.012) {
        if (!needBehind || passedSplit) break;
        if (splitT < rayEnd) {
          t = splitT;
          continue;
        }
      }

      const med = std.textureSampleLevel(medium.read.$, smooth.$, origUvw + dirUvw * t, 0);
      if (!passedSplit && hasSplat && med.y > 0.34) {
        frontRgb = d.vec3f(gathered);
        frontT = through;
        gathered = d.vec3f();
        through = 1;
        passedSplit = true;
        nearest = std.min(nearest, t * cosFwd);
      }

      const coarseSigma = med.x;
      const segLimit = std.select(rayEnd, splitT, !passedSplit && splitT < rayEnd);
      const baseStep = std.mix(cell * 2.1, cell * 0.52, std.smoothstep(0.0005, 0.09, coarseSigma));
      const dtStep = std.min(baseStep, std.max(0.0005, segLimit - t));
      const tMid = t + dtStep * 0.5;
      const field = std.textureSampleLevel(lightField.read.$, smooth.$, origUvw + dirUvw * tMid, 0);

      if (coarseSigma <= 0.0002 && field.z <= 0.0004) {
        t += std.min(cell * 3, std.max(0.0005, segLimit - t));
        continue;
      }

      const world = ray.origin + ray.direction * tMid;
      const edge = slabFade(world);
      let sigma = d.f32(0);
      if (coarseSigma > 0.0002) {
        let samplePos = d.vec3f(world);
        if (mp.turbulence > 0.001) {
          const dispFade = std.smoothstep(0.0004, 0.04, coarseSigma);
          const wake = 0.35 + 0.65 * std.smoothstep(-0.35, 0.45, world.x);
          const turb = std.textureSampleLevel(turbTex.$, turbRep.$, turbOrig + turbDir * tMid, 0);
          samplePos =
            world + (turb.xyz - 0.5) * (cell * (0.68 + 0.36 * wake) * mp.turbulence * dispFade);
        }
        sigma = extinctionOf(fluid.smokeAt(samplePos), mp.density) * edge;
      }

      const totalSigma = sigma + mp.haze * edge;
      if (totalSigma > 1e-4) {
        const smokeShare = sigma / std.max(totalSigma, 1e-5);
        const keyPhase = smokePhase(std.dot(ray.direction, std.normalize(r.key.position - world)));
        const keyLight = r.key.color * (field.z * keyPhase);

        let rimLight = d.vec3f();
        if (smokeShare > 0.002 && field.w > 0.0004) {
          const rimPhase = smokePhase(
            std.dot(ray.direction, std.normalize(r.rim.position - world)),
          );
          rimLight = r.rim.color * (field.w * rimPhase * smokeShare);
        }

        const ambient = d.vec3f(0.014, 0.02, 0.032) * (AMBIENT * smokeShare);
        const opacity = 1 - std.exp(-totalSigma * dtStep);
        gathered += (keyLight + rimLight + ambient) * (through * opacity);
        through *= 1 - opacity;
      }
      t += dtStep;
    }

    if (!passedSplit) {
      return {
        color: d.vec4f(gathered, through),
        behind: d.vec4f(0, 0, 0, 1),
        nearest: d.vec4f(nearest, 0, 0, 0),
      };
    }
    return {
      color: d.vec4f(frontRgb, frontT),
      behind: d.vec4f(gathered, through),
      nearest: d.vec4f(nearest, 0, 0, 0),
    };
  });

  const presenting = passes.create(root, {
    label: 'plume-present',
    camera: view,
    color: surface,
    shared: [picture, depth, reduced.front, reduced.behind, reduced.nearest],
  });

  const presentFrag = tgpu.fragmentFn({
    in: { uv: d.vec2f, position: d.builtin.position },
    out: presenting.out,
  })(({ uv, position }) => {
    'use gpu';
    const pixel = d.vec2i(position.xy);
    const seen = std.textureLoad(picture.$, pixel, 0);
    const cam = cameras.current.$;
    let own = cameras.distanceOf(cam, std.textureLoad(depth.$, pixel, 0));

    const centered = uv - 0.5;
    const voidBg = std.mix(
      d.vec3f(0.0016, 0.0019, 0.0028),
      d.vec3f(0.0004, 0.0005, 0.0009),
      std.saturate(std.dot(centered, centered) * 2.4),
    );
    const splatCov = std.saturate(seen.w);

    const redDims = d.vec2f(std.textureDimensions(reduced.front.$));
    const last = d.vec2i(redDims) - 1;
    const at = uv * redDims - 0.5;
    const base = d.vec2i(std.floor(at));
    const f = at - std.floor(at);

    if (splatCov > 0.01 && own > 20) {
      let nearHit = own;
      for (const y of tgpu.unroll([0, 1])) {
        for (const x of tgpu.unroll([0, 1])) {
          const marched = std.clamp(base + d.vec2i(x, y), d.vec2i(), last);
          nearHit = std.min(nearHit, std.textureLoad(reduced.nearest.$, marched, 0).x);
        }
      }
      if (nearHit < 20) own = nearHit;
    }

    const needBehind = splatCov > 0.004 && splatCov < 0.996;
    let frontSum = d.vec4f();
    let behindSum = d.vec4f();
    let weight = d.f32(0);
    for (const y of tgpu.unroll([0, 1])) {
      for (const x of tgpu.unroll([0, 1])) {
        const marched = std.clamp(base + d.vec2i(x, y), d.vec2i(), last);
        const stop = std.textureLoad(reduced.nearest.$, marched, 0).x;
        const gap = own - stop;
        const near = std.mix(1 - f, f, d.vec2f(x, y));
        let w = (near.x * near.y) / (0.0004 + gap * gap);
        if (splatCov > 0.12 && stop > 20) w *= 0.0001;
        frontSum += std.textureLoad(reduced.front.$, marched, 0) * w;
        if (needBehind) behindSum += std.textureLoad(reduced.behind.$, marched, 0) * w;
        weight += w;
      }
    }
    const invW = 1 / std.max(weight, 1e-4);
    const front = frontSum * invW;
    let atSplat = d.vec3f(voidBg);
    if (splatCov > 0.004) {
      atSplat = d.vec3f(seen.xyz);
      if (needBehind) {
        const behind = behindSum * invW;
        atSplat = seen.xyz + (voidBg * behind.w + behind.xyz) * (1 - splatCov);
      }
    }
    let color = atSplat * front.w + front.xyz;

    const ray = cameras.rayOf(cam, uv * d.vec2f(2, -2) + d.vec2f(-1, 1));
    const surfDist = own / std.max(0.1, std.dot(ray.direction, cameras.forwardOf(cam)));
    const glyph = renderLampGlyph(rig.$.key, ray.origin, ray.direction, surfDist);
    color = color * (1 - glyph.w) + glyph.xyz;

    const exposed = exposeShoulder(color, EXPOSURE);
    const encoded = tone.dither(linearToSrgb(exposed), position.xy, d.f32(1));
    return { color: d.vec4f(std.saturate(encoded), 1) };
  });

  const kernels = {
    reduce: root.createComputePipeline({ compute: reduceKernel }),
    illuminate: root.createComputePipeline({ compute: illuminateKernel }),
    march: root.pipe(marching.inject()).createRenderPipeline({
      vertex: common.fullScreenTriangle,
      fragment: marchFrag,
      ...marching.state,
    }),
    present: root.pipe(presenting.inject()).createRenderPipeline({
      vertex: common.fullScreenTriangle,
      fragment: presentFrag,
      ...presenting.state,
    }),
  };
  const cellGroups = groups(fluid.cells);

  const shadowAt = (world: d.v3f, normal: d.v3f) => {
    'use gpu';
    const uvw = (world + normal * (cell * 2.5) - low) * invExtent;
    if (std.any(std.lt(uvw, d.vec3f())) || std.any(std.gt(uvw, d.vec3f(1)))) {
      return d.vec4f(1, 1, 0, 0);
    }
    const f = std.textureSampleLevel(lightField.read.$, smooth.$, uvw, 0);
    const nearbySmoke = std.saturate(
      std.textureSampleLevel(medium.read.$, smooth.$, uvw, 0).x * 0.14,
    );
    return d.vec4f(f.x, f.y, nearbySmoke * std.sqrt(f.x), nearbySmoke * std.sqrt(f.y));
  };

  return {
    params,
    shadowAt,
    initAsync: (compile = pipelines.compile) => compile(Object.values(kernels)),
    updateLight(pass: TgpuComputePass) {
      pass.setPipeline(kernels.reduce);
      dispatch(pass, cellGroups);
      pass.setPipeline(kernels.illuminate);
      dispatch(pass, cellGroups);
    },
    record(frame: Frame) {
      reduced.fit();
      const marchPass = marching.begin(frame);
      marchPass.setPipeline(kernels.march);
      marchPass.setBindGroup(fluid.matter);
      marchPass.draw(3);
      marchPass.end();

      const presentPass = presenting.begin(frame);
      presentPass.setPipeline(kernels.present);
      presentPass.draw(3);
      presentPass.end();
    },
    destroy() {
      reduced.destroy();
      medium.texture.destroy();
      lightField.texture.destroy();
      params.buffer.destroy();
    },
  };
}
