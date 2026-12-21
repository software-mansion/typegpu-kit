import { d, std } from 'typegpu';

const CORE_SOFTNESS = 0.25;
const FALLOFF_MAX = 4;
const FALLOFF_NORM = Math.sqrt(1 + 1 / FALLOFF_MAX ** 2);

export const SpotLamp = d.struct({
  position: d.vec3f,
  intensity: d.f32,
  color: d.vec3f,
  radius: d.f32,
  direction: d.vec3f,
  spread: d.f32,
  reference: d.f32,
});
export type SpotLampValue = d.Infer<typeof SpotLamp>;

export const LightRig = d.struct({
  key: SpotLamp,
  rim: SpotLamp,
  stemDir: d.vec3f,
  isApple: d.f32,
  relight: d.f32,
});

/** Bounded inverse-square photo gain, equal to 1 at `reference` metres. */
export const lampFalloff = (lamp: SpotLampValue, distanceSq: number) => {
  'use gpu';
  const ref = lamp.reference;
  const soft = std.max(lamp.radius, CORE_SOFTNESS * ref);
  const raw = (ref * ref + soft * soft) / (distanceSq + soft * soft);
  const limited = raw / FALLOFF_MAX;
  return (raw * FALLOFF_NORM) / std.sqrt(1 + limited * limited);
};

/** Shared spotlight envelope evaluated identically by volumetric smoke and splat shading. */
export const sharedSpotGain = (lamp: SpotLampValue, world: d.v3f) => {
  'use gpu';
  const ray = world - lamp.position;
  const along = std.dot(ray, lamp.direction);
  if (along <= 0.02) return d.f32(0);
  const perp = ray - lamp.direction * along;
  const radius = lamp.radius * 0.38 + along * lamp.spread;
  const r2 = std.dot(perp, perp) / std.max(radius * radius, 1e-5);
  if (r2 >= 1.95) return d.f32(0);
  const cone = std.exp(-r2 * 1.32) * (1 - std.smoothstep(0.76, 1.95, r2));
  return (
    std.smoothstep(0, 0.16, along) * cone * lampFalloff(lamp, std.dot(ray, ray)) * lamp.intensity
  );
};

/** Shared opposing rim panel envelope evaluated identically by smoke and splats. */
export const sharedRimGain = (lamp: SpotLampValue, world: d.v3f) => {
  'use gpu';
  const ray = world - lamp.position;
  const along = std.dot(ray, lamp.direction);
  if (along <= 0.02) return d.f32(0);
  const perp = ray - lamp.direction * along;
  const radius = 0.26 + along * lamp.spread;
  const r2 = std.dot(perp, perp) / std.max(radius * radius, 1e-5);
  return (
    std.smoothstep(0, 0.16, along) *
    std.exp(-r2 * 0.65) *
    lampFalloff(lamp, std.dot(ray, ray)) *
    lamp.intensity
  );
};

/** Hue-preserving highlight shoulder: linear to 0.54, then exponential roll-off. */
export const exposeShoulder = (rgb: d.v3f, exposure: number) => {
  'use gpu';
  const scaled = std.max(d.vec3f(), rgb * exposure);
  const peak = std.max(scaled.x, std.max(scaled.y, scaled.z));
  if (peak <= 0.54) return scaled;
  const mapped = 0.54 + 0.46 * (1 - std.exp(-2.174 * (peak - 0.54)));
  return scaled * (mapped / peak);
};

export const shadeLampOnSplat = (
  lamp: SpotLampValue,
  gain: number,
  world: d.v3f,
  normal: d.v3f,
  glossNormal: d.v3f,
  viewDir: d.v3f,
  pigment: d.v3f,
  visibility: number,
) => {
  'use gpu';
  if (gain <= 0.0005 || visibility <= 0.0005) return d.vec3f();
  const offset = lamp.position - world;
  const dist = std.max(std.length(offset), 1e-4);
  const dir = offset / dist;
  const spread = std.saturate(lamp.radius / dist);
  const wrap = spread * 0.48;
  const diff = std.pow(std.saturate((std.dot(normal, dir) + wrap) / (1 + wrap)), 1 + wrap * 0.5);
  const halfV = std.normalize(viewDir + dir);
  const ndh = std.saturate(std.dot(halfV, glossNormal));
  const glossFacing = std.smoothstep(-0.08, 0.2, std.dot(glossNormal, dir));
  const spec =
    (std.pow(ndh, 18 / (0.08 + spread)) * 0.075 + std.pow(ndh, 76 / (0.06 + spread)) * 0.19) *
    (0.4 + 1.6 * std.pow(1 - std.saturate(std.dot(viewDir, glossNormal)), 3.2)) *
    glossFacing;
  return lamp.color * (gain * visibility) * (pigment * diff + d.vec3f(spec));
};

export const renderLampGlyph = (
  lamp: SpotLampValue,
  rayOrigin: d.v3f,
  rayDir: d.v3f,
  surfaceDist: number,
) => {
  'use gpu';
  const toLamp = lamp.position - rayOrigin;
  const along = std.dot(toLamp, rayDir);
  if (along <= 0.15) return d.vec4f();
  const bulbR = std.clamp(lamp.radius * 0.15, 0.02, 0.048);
  const rim = std.length(toLamp - rayDir * along) / bulbR;
  if (rim > 14) return d.vec4f();
  const open = std.smoothstep(-0.04, 0.04, surfaceDist - (along - bulbR));
  const peak = std.max(lamp.color.x, std.max(lamp.color.y, lamp.color.z));
  const presence = std.saturate((lamp.intensity * peak) / 1.1);
  const facing = std.max(1 - rim * rim, 0);
  const cov = (1 - std.smoothstep(0.86, 1.06, rim)) * presence * open;
  const core = std.mix(lamp.color, d.vec3f(peak), facing) * (2.6 * std.mix(0.2, 1, facing));
  const halo = (0.36 * std.exp(-rim / 1.5) + 0.032 * std.exp(-rim / 5.2)) * presence * open;
  return d.vec4f(core * cov + lamp.color * halo, cov);
};
