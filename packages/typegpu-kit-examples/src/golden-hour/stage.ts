import { passes } from '@typegpu/kit';
import { perlin2d, perlin3d } from '@typegpu/noise';
import { d, std, type TgpuUniform } from 'typegpu';
import type { Air } from './air.ts';
import type { Bird, createBird } from './bird.ts';
import type { createFar } from './far.ts';
import { flareAt } from './lens.ts';
import { plumeAt, Plume } from './plumes.ts';
import { crust } from './salt.ts';

/** The camera, which looks along -z with its lens shifted, so that upright things stay upright. */
export const Shot = d.struct({
  eye: d.vec3f,
  /** Tangent of half the picture's height, and its width over its height. */
  tan: d.f32,
  aspect: d.f32,
  shift: d.f32,
  /** Width of a pixel a metre away. */
  pixel: d.f32,
  time: d.f32,
  /** Stops that the camera opens beyond what the light asks for, as a factor. */
  open: d.f32,
  /** How much the camera warms a low sun, 0 to 1. */
  gold: d.f32,
  /** The sun in the picture, from -1 to 1. */
  sun: d.vec2f,
  /** How much of a picture's glare is in the lens, 0 to 1. */
  flare: d.f32,
  /** What is left of the camera's flash, 0 to 1. */
  flash: d.f32,
});

/** A sphere that holds the sitter: how high its middle is and its radius, standing and melted. */
const STANDING = d.vec2f(1.02, 1.28);
const LYING = d.vec2f(0.3, 1.62);

const Hit = d.struct({ t: d.f32, gap: d.f32, near: d.vec3f });

/** The way into a sphere round the sitter, and out of it. */
const bounds = (from: d.v3f, direction: d.v3f, melt: number) => {
  'use gpu';
  const sphere = std.mix(STANDING, LYING, std.saturate(melt));
  const o = from - d.vec3f(0, sphere.x, 0.1);
  const b = std.dot(o, direction);
  const disc = b * b - std.dot(o, o) + sphere.y * sphere.y;
  if (disc < 0) {
    return d.vec2f(1, -1);
  }
  const root = std.sqrt(disc);
  return d.vec2f(std.max(-b - root, 0), -b + root);
};

/** The scene that a ray from the camera meets: the salt, the sitter and the sky behind them. */
export function createStage(options: {
  shot: TgpuUniform<typeof Shot>;
  pose: TgpuUniform<typeof Bird>;
  bird: ReturnType<typeof createBird>;
  air: Air;
  far: ReturnType<typeof createFar>;
}) {
  const { shot, pose, bird, air, far } = options;

  /** The first hit along a ray, or a `t` of -1 and how near it came. */
  const march = (from: d.v3f, direction: d.v3f, steps: number, soft: number) => {
    'use gpu';
    const span = bounds(from, direction, pose.$.melt);
    let gap = d.f32(1);
    let near = d.vec3f();
    let t = span.x;
    if (span.y < span.x) {
      return Hit({ t: d.f32(-1), gap, near });
    }
    for (let i = 0; i < steps; i++) {
      const p = from + direction * t;
      const away = bird.gapAt(p);
      if (away < gap) {
        gap = away;
        near = d.vec3f(p);
      }
      if (away < soft * t * 0.5 + 2e-4) {
        return Hit({ t, gap, near });
      }
      t += away * 0.88;
      if (t > span.y) {
        break;
      }
    }
    return Hit({ t: d.f32(-1), gap, near });
  };

  /** Sunlight that reaches a point past the sitter, coloured by the feathers that it crosses. */
  const sunlit = (from: d.v3f, steps: number) => {
    'use gpu';
    const sun = air.sun();
    if (sun.y < -0.06) {
      return d.vec3f();
    }
    let light = d.vec3f(1);
    for (let i = 0; i < 3; i++) {
      const fan = pose.$.fans[i];
      const plume = plumeAt(fan, from, sun, 0.012, 0.006);
      light *= std.mix(d.vec3f(1), plume.tint * plume.tint * 0.62, plume.cover);
    }
    const span = bounds(from, sun, pose.$.melt);
    if (span.y > span.x) {
      let open = d.f32(1);
      let t = std.max(span.x, 0.012);
      for (let i = 0; i < steps; i++) {
        const away = bird.gapAt(from + sun * t);
        open = std.min(open, 0.5 + (0.5 * away) / (0.018 * t + 0.002));
        if (open < 0 || t > span.y) {
          break;
        }
        t += std.clamp(away, 0.015, 0.3);
      }
      open = std.saturate(open);
      light *= open * open * (3 - 2 * open);
    }
    return light;
  };

  /** Light from the sky and the ground on a white surface, from the side that it faces. */
  const ambient = (normal: d.v3f) => {
    'use gpu';
    const light = air.light();
    const share = normal * normal;
    const sun = air.sun();
    const flat = sun.xz / std.max(std.length(sun.xz), 1e-4);
    const along = std.dot(normal.xz, flat);
    const aside = std.max(share.x + share.z - along * along, 0);
    return (
      std.mix(light.down, light.up, std.step(0, normal.y)) * share.y +
      std.mix(light.far, light.near, std.step(0, along)) * (along * along) +
      light.across * aside
    );
  };

  /** Rises to 1 as the sun gets low, when a phone opens up the shade by itself. */
  const evening = () => {
    'use gpu';
    return std.smoothstep(0.5, 0.12, air.sun().y);
  };

  /** Rises to 1 once the sun is well down. */
  const night = () => {
    'use gpu';
    return std.smoothstep(-0.05, -0.16, air.sun().y);
  };

  /** The camera's own light, already as bright as the camera is open for. */
  const flashOn = (facing: number, t: number) => {
    'use gpu';
    const near = shot.$.eye.z / std.max(t, 1);
    return (
      (shot.$.flash * 0.5 * near * near * std.saturate(facing)) /
      (air.light().exposure * shot.$.open)
    );
  };

  const featherLight = (plume: d.InferGPU<typeof Plume>, normal: d.v3f, direction: d.v3f) => {
    'use gpu';
    const light = air.light();
    const sun = air.sun();
    const right = std.normalize(std.cross(d.vec3f(0, 1, 0), normal) + d.vec3f(1e-4, 0, 0));
    let n = std.normalize(normal + right * (plume.bend * 0.55));
    n = n * std.select(d.f32(1), d.f32(-1), std.dot(n, direction) > 0);
    const facing = std.dot(n, sun);
    const front = plume.tint * (light.sun * (std.saturate(facing) / Math.PI) + ambient(n) * 0.8);
    // Lit from behind, a feather glows, most of all in front of the sun
    const ahead = std.saturate(std.dot(direction, sun));
    const lobe = 0.26 + 0.26 * std.pow(ahead, 6) + 0.5 * std.pow(ahead, 60);
    const back =
      plume.tint *
      std.sqrt(plume.tint) *
      (light.sun * ((0.25 + std.saturate(-facing)) * lobe * 0.62) + ambient(n * -1) * 0.42);
    return front + back;
  };

  /** Draws the sitter that a ray hit, or came near, over what is behind it. */
  const sitter = (
    hit: d.InferGPU<typeof Hit>,
    from: d.v3f,
    direction: d.v3f,
    behind: d.v3f,
    limit: number,
    soft: number,
    fine: boolean,
  ) => {
    'use gpu';
    const light = air.light();
    const sun = air.sun();
    const solid = hit.t > 0 && hit.t < limit;
    const direct = std.select(d.f32(0.12), d.f32(1), fine);
    let color = d.vec3f(behind);
    const plumes = d.arrayOf(
      Plume,
      3,
    )([
      plumeAt(pose.$.fans[0], from, direction, soft, 1e-4),
      plumeAt(pose.$.fans[1], from, direction, soft, 1e-4),
      plumeAt(pose.$.fans[2], from, direction, soft, 1e-4),
    ]);
    for (let pass = 0; pass < 2; pass++) {
      if (pass === 1 && !solid) {
        break;
      }
      for (let i = 0; i < 3; i++) {
        const plume = plumes[i];
        const inFront = solid && plume.t < hit.t;
        if (
          plume.cover <= 0 ||
          plume.t < 0 ||
          plume.t > limit ||
          solid !== inFront ||
          inFront !== (pass === 1)
        ) {
          continue;
        }
        const lit =
          featherLight(plume, pose.$.fans[i].normal, direction) +
          plume.tint * flashOn(0.6 * direct, plume.t);
        const through = color * (plume.tint * plume.tint) * 0.3;
        color = std.mix(color, lit + through, plume.cover);
      }
      if (pass === 1) {
        break;
      }
      if (!solid) {
        // Down stands out from the skin, and catches light from behind
        if (hit.gap < 0.045 && bird.partsAt(hit.near).down <= hit.gap + 0.004) {
          const p = hit.near;
          const strands = 0.62 + 0.75 * perlin3d.sample(p * d.vec3f(85, 60, 85));
          const thick =
            std.saturate(1 - hit.gap / 0.034) *
            std.saturate(strands) *
            std.smoothstep(0.02, 0.2, p.y);
          const ahead = std.saturate(std.dot(direction, sun));
          const lit = light.sun * (0.12 + 0.5 * std.pow(ahead, 3)) + (light.near + light.up) * 0.45;
          color = std.mix(color, lit, thick * thick * 0.62);
        }
        continue;
      }
      const p = from + direction * hit.t;
      const n = bird.normalAt(p);
      const parts = bird.partsAt(p);
      const albedo = bird.paintAt(p, parts);
      const soften = std.select(d.f32(0), d.f32(0.34), parts.down <= hit.gap + 1e-5);
      const facing = std.dot(n, sun);
      const wrap = std.saturate((facing + soften) / (1 + soften));
      const shade = sunlit(p + n * 0.018, 22);
      // Light that bounces off the lit salt, and less of it near the sitter's own feet
      const low = std.saturate(p.y * 0.9);
      const closed = 0.5 + 0.5 * std.saturate(bird.gapAt(p + n * 0.12) / 0.12);
      let lit =
        light.sun * shade * (wrap / Math.PI) +
        ambient(n) * closed * ((0.75 + 0.25 * low) * (std.mix(1, 2.3, evening()) + 2 * night()));
      // Eyes are what a phone's portrait mode lifts out of the shade
      lit *= 1 + 1.1 * evening() * std.step(parts.eye, hit.gap + 1e-5);
      // The light inside of thin feathers is warmer than on them
      lit *= std.mix(d.vec3f(1), d.vec3f(1.12, 0.94, 0.84), soften * 2 * (1 - std.abs(facing)));
      color = albedo * (lit + flashOn(-std.dot(n, direction) * direct, hit.t));
      const edge =
        std.pow(std.saturate(1 + std.dot(n, direction)), 4) * std.smoothstep(0, 0.2, p.y);
      const ahead = std.saturate(std.dot(direction, sun));
      if (soften > 0) {
        color +=
          light.sun * (edge * std.pow(ahead, 2) * 0.5) + (light.near + light.up) * (edge * 0.12);
        // What has melted is wet
        const pool = pose.$.melt * std.smoothstep(0.34, 0.05, p.y);
        if (pool > 0.01) {
          const mirrored = std.reflect(direction, n);
          const up = std.normalize(d.vec3f(mirrored.x, std.abs(mirrored.y) + 0.02, mirrored.z));
          const gloss = 0.05 + 0.5 * std.pow(std.saturate(1 + std.dot(n, direction)), 3);
          const spot = std.pow(std.saturate(std.dot(mirrored, sun)), 60);
          color += (air.sky(up) * gloss + light.sun * shade * spot * 0.35) * pool;
        }
      } else {
        // Horn, lids and eyes shine
        const mirrored = std.reflect(direction, n);
        const wet = std.step(parts.eye, hit.gap + 1e-5);
        const fresnel = 0.03 + 0.4 * edge;
        color +=
          air.sky(std.normalize(d.vec3f(mirrored.x, std.abs(mirrored.y) + 0.02, mirrored.z))) *
          fresnel;
        const half = std.saturate(std.dot(mirrored, sun));
        color += light.sun * shade * (std.pow(half, 90) * (0.7 + 3 * wet));
        // A catchlight, as portraits have
        const spot = std.normalize(d.vec3f(-0.35, 0.62, 0.7));
        color +=
          (light.up + light.near) *
          (std.smoothstep(0.955, 0.965, std.dot(mirrored, spot)) * 1.3 * wet);
      }
    }
    return color;
  };

  const land = (from: d.v3f, direction: d.v3f, t: number, stars: d.v3f) => {
    'use gpu';
    const light = air.light();
    const sun = air.sun();
    const p = from + direction * t;
    const soft = (shot.$.pixel * t) / std.max(-direction.y, 0.02);
    const ground = crust(p.xz, soft);
    let open = d.vec3f(1);
    const near = std.dot(p.xz, p.xz) < 400;
    if (near) {
      open = sunlit(p + d.vec3f(0, 0.004, 0), 34);
    }
    const c = pose.$.centre;
    const under = p - d.vec3f(c.x, 0, c.z);
    const covered = 1 - (0.5 * std.exp(-std.dot(under, under) * 2.6)) / (0.55 + c.y * 0.7);
    const facing = std.saturate(std.dot(ground.normal, sun));
    let color =
      ground.albedo *
      (light.sun * open * (facing / Math.PI) +
        light.up * covered * std.mix(1, 1.9, evening()) +
        flashOn(d.f32(0.32), t));
    if (ground.wet > 0.01) {
      const wave = perlin2d.sampleWithGradient(p.xz * 3 + shot.$.time * 0.25).yz * 0.004;
      const n = std.normalize(d.vec3f(wave.x, 1, wave.y));
      const mirrored = std.reflect(direction, n);
      const up = std.normalize(d.vec3f(mirrored.x, std.max(mirrored.y, 0.002), mirrored.z));
      let seen = far.seen(up, shot.$.pixel * 2, stars);
      if (near) {
        const mirror = shot.$.pixel * 2;
        seen = sitter(march(p, up, 34, mirror), p, up, seen, d.f32(60), mirror, false);
      }
      const fresnel = 0.1 + 0.9 * std.pow(1 - std.saturate(-direction.y), 3.2);
      color = std.mix(color, seen, ground.wet * fresnel);
    }
    return air.through(color, direction, (t * 6) / 1000);
  };

  const Out = d.struct({ position: d.vec4f, uv: d.vec2f, seen: d.vec3f });

  return passes.drawing({
    label: 'viewfinder',
    Vertex: Out,
    interpolate: { seen: 'flat' },
    draw: (commands) => commands.draw(3),
    at: (index) => {
      'use gpu';
      const uv = d.vec2f(d.f32((index << 1) & 2), d.f32(index & 2));
      // How much of the sun the sitter leaves to the lens
      let seen = d.vec3f();
      for (let i = 0; i < 4; i++) {
        const a = d.f32(i) * 1.57;
        seen += sunlit(shot.$.eye + d.vec3f(std.cos(a), std.sin(a), 0) * 0.03, 30) * 0.25;
      }
      return Out({ position: d.vec4f(uv * d.vec2f(2, -2) + d.vec2f(-1, 1), 0, 1), uv, seen });
    },
    pixelOf: ({ uv, seen }) => {
      'use gpu';
      const s = shot.$;
      const at = d.vec2f(uv.x * 2 - 1, 1 - uv.y * 2);
      const direction = std.normalize(
        d.vec3f(at.x * s.aspect * s.tan, (at.y - s.shift) * s.tan, -1),
      );
      const light = air.light();
      // The flat water holds the same stars, upside down
      const stars = far.stars(d.vec3f(direction.x, std.abs(direction.y), direction.z));
      const limit = std.select(d.f32(1e5), s.eye.y / -direction.y, direction.y < -1e-4);
      const hit = march(s.eye, direction, 84, s.pixel);
      let color = d.vec3f();
      if (hit.t <= 0 || hit.t >= limit) {
        // Hot air over the salt bends what is far away
        const heat = std.smoothstep(0.2, 0.5, air.sun().y) * std.exp(std.abs(direction.y) * -16);
        const wave = perlin2d.sample(d.vec2f(at.x * 11, at.y * 34 - s.time * 3));
        const bent = std.normalize(direction + d.vec3f(0.004, 0.011, 0) * (wave * heat));
        if (bent.y < -1e-4) {
          color = land(s.eye, bent, std.min(s.eye.y / -bent.y, 4000), stars);
        } else {
          color = far.seen(bent, s.pixel, stars);
        }
      }
      color = sitter(hit, s.eye, direction, color, limit, s.pixel, true);

      const inside = std.smoothstep(1.5, 0.9, std.length(s.sun));
      color += light.sun * seen * flareAt(at, s.sun, s.aspect) * (inside * s.flare);
      color *= std.mix(d.vec3f(1), d.vec3f(1.18, 0.97, 0.86), s.gold);
      return d.vec4f(std.min(color * (light.exposure * s.open), d.vec3f(60)), 1);
    },
  });
}
