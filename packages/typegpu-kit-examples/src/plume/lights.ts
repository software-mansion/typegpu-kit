import { d, std } from 'typegpu';

export const Lamp = d.struct({
  position: d.vec3f,
  intensity: d.f32,
  color: d.vec3f,
  /** The source's radius in metres, which softens its shading. */
  radius: d.f32,
  direction: d.vec3f,
  /** The beam's radius per metre from the lamp, past its `mouth`. */
  spread: d.f32,
  mouth: d.f32,
  /** How fast the beam fades across, and the squared share of its radius where it ends. */
  fade: d.f32,
  edge: d.f32,
  /** The distance in metres where the lamp gives its `intensity`. */
  reference: d.f32,
});
export type LampValue = d.Infer<typeof Lamp>;

export const LightRig = d.struct({ key: Lamp, rim: Lamp, relight: d.f32 });

/** How much of a lamp reaches a point through clear air, the same for the smoke and the scan. */
export const lampGain = (lamp: LampValue, world: d.v3f) => {
  'use gpu';
  const ray = world - lamp.position;
  const along = std.dot(ray, lamp.direction);
  const perp = ray - lamp.direction * along;
  const radius = lamp.mouth + along * lamp.spread;
  const across = std.dot(perp, perp) / (radius * radius);
  if (along <= 0.02 || across >= lamp.edge) return d.f32(0);
  const beam =
    std.exp(-across * lamp.fade) * (1 - std.smoothstep(lamp.edge * 0.39, lamp.edge, across));
  // Inverse square past half the reference distance, bounded nearer the lamp
  const ref = lamp.reference * lamp.reference;
  const falloff = (1.25 * ref) / (std.dot(ray, ray) + 0.25 * ref);
  return std.smoothstep(0, 0.16, along) * beam * falloff * lamp.intensity;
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

/** A lamp's diffuse and glossy light on the scan, where `visibility` is what smoke and scan let by. */
export const shadeLamp = (
  lamp: LampValue,
  world: d.v3f,
  normal: d.v3f,
  gloss: d.v3f,
  viewDir: d.v3f,
  pigment: d.v3f,
  visibility: number,
) => {
  'use gpu';
  const light = lampGain(lamp, world) * visibility;
  if (light <= 0.0005) return d.vec3f();
  const offset = lamp.position - world;
  const dist = std.length(offset);
  const dir = offset / dist;
  const spread = lamp.radius / dist;
  const wrap = spread * 0.48;
  const diffuse = std.pow(std.saturate((std.dot(normal, dir) + wrap) / (1 + wrap)), 1 + wrap * 0.5);
  const facing = std.saturate(std.dot(std.normalize(viewDir + dir), gloss));
  const lobes =
    std.pow(facing, 18 / (0.08 + spread)) * 0.075 + std.pow(facing, 76 / (0.06 + spread)) * 0.19;
  const specular =
    lobes *
    (0.4 + 1.6 * std.pow(1 - std.saturate(std.dot(viewDir, gloss)), 3.2)) *
    std.smoothstep(-0.08, 0.2, std.dot(gloss, dir));
  return lamp.color * light * (pigment * diffuse + d.vec3f(specular));
};

/** The lamp's bulb and halo as premultiplied colour and coverage, hidden behind `surfaceDist`. */
export const lampGlyph = (
  lamp: LampValue,
  rayOrigin: d.v3f,
  rayDir: d.v3f,
  surfaceDist: number,
) => {
  'use gpu';
  const toLamp = lamp.position - rayOrigin;
  const along = std.dot(toLamp, rayDir);
  const bulb = lamp.radius * 0.15;
  const rim = std.length(toLamp - rayDir * along) / bulb;
  if (along <= 0.15 || rim > 14) return d.vec4f();
  const open = std.smoothstep(-0.04, 0.04, surfaceDist - (along - bulb));
  const peak = std.max(lamp.color.x, std.max(lamp.color.y, lamp.color.z));
  const facing = std.max(1 - rim * rim, 0);
  const coverage = (1 - std.smoothstep(0.86, 1.06, rim)) * open;
  const core = std.mix(lamp.color, d.vec3f(peak), facing) * (2.6 * std.mix(0.2, 1, facing));
  const halo = (0.36 * std.exp(-rim / 1.5) + 0.032 * std.exp(-rim / 5.2)) * open;
  return d.vec4f(core * coverage + lamp.color * halo, coverage);
};
