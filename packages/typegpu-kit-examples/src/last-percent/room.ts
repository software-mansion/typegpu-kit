// The room round the battery: a plaster wall and a satin table whose only lamp is the world in the
// glass, with the terminal, the plug and its cable

import type { post, Scope } from '@typegpu/kit';
import type { Inject } from '@typegpu/kit/inject';
import { perlin2d } from '@typegpu/noise';
import { sdBezier, sdRoundedBox2d, sdRoundedBox3d } from '@typegpu/sdf';
import { common, d, std, tgpu, type TgpuRenderCommands } from 'typegpu';

/** The battery: its middle, half its size, and half the size of the picture inside. */
export const BATTERY = { x: -0.58, y: 1.13 };
const OUTER = d.vec3f(2.34, 1.1, 0.42);
const CORNER = 0.52;
const BEVEL = 0.13;
export const INNER = d.vec2f(2.16, 0.9);
const INNER_CORNER = 0.36;
/** The picture stands this far behind the battery's middle. */
const BACK = -0.22;
/** The wall's depth. */
export const WALL = -1.35;
/** Blur levels of the picture: the last with whole texels, and its width in texels. */
const LAST = 7;
const TEXELS = 1536;
/** Lamps across and up the picture that stand for its light. */
const LAMPS = d.vec2i(6, 2);

export const Room = d.struct({
  eye: d.vec3f,
  right: d.vec3f,
  up: d.vec3f,
  forward: d.vec3f,
  /** Tangents of half the view's width and height. */
  lens: d.vec2f,
  plug: d.vec3f,
  /** The battery's shove to the side. */
  shove: d.f32,
  /** The sun's place on the picture in the room, and the picture's exposure. */
  sun: d.vec2f,
  exposure: d.f32,
  /** The rim's own light as the charge runs out. */
  ember: d.vec3f,
  /** The spark of the plug going home, from 1 to 0. */
  spark: d.f32,
  /** The number's paint, and how much of it glows by itself. */
  paint: d.vec4f,
  /** The number's corner on the wall, and its height. */
  number: d.vec3f,
  charging: d.f32,
  /** A pixel's size at the battery. */
  pixel: d.f32,
  time: d.f32,
});

const Solid = d.struct({ distance: d.f32, kind: d.f32 });
const [METAL, PLUG, COLLAR, CABLE] = [0, 1, 2, 3];

const nearer = tgpu.fn(
  [Solid, d.f32, d.f32],
  Solid,
)((a, distance, kind) => {
  'use gpu';
  if (distance < a.distance) {
    return Solid({ distance, kind });
  }
  return Solid(a);
});

const PLASTER = d.vec3f(0.44, 0.365, 0.325);
const TABLE = d.vec3f(0.33, 0.235, 0.18);

export interface RoomOptions {
  readonly picture: post.Rendered;
  /** The sun's light through the air, before exposure. */
  readonly sunlight: () => d.v3f;
  readonly noise: Inject;
  readonly paintAt: (uv: d.v2f) => number;
  readonly aspect: number;
  readonly format: GPUTextureFormat;
}

export function createRoom(root: Scope, options: RoomOptions) {
  const { paintAt, aspect } = options;
  const room = root.createUniform(Room);
  const sampler = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    addressModeU: 'mirror-repeat',
    addressModeV: 'mirror-repeat',
  });
  const picture = options.picture.output.createView(d.texture2d(d.f32));
  /** The sun's beam, and what the rim carries, worked out once a pixel. */
  const sunbeam = tgpu.privateVar(d.vec3f);
  const pipe = tgpu.privateVar(d.vec3f);

  /** The picture's light at a point of its plane, blurred by `level`. */
  const pictureAt = (at: d.v2f, level: number) => {
    'use gpu';
    const uv = (at / (INNER * 2)) * d.vec2f(1, -1) + 0.5;
    return std.textureSampleLevel(picture.$, sampler.$, uv, d.f32(level)).xyz;
  };

  const centre = () => {
    'use gpu';
    return d.vec3f(BATTERY.x + room.$.shove, BATTERY.y, 0);
  };

  const glassAt = (p: d.v3f) => {
    'use gpu';
    const flat = sdRoundedBox2d(p.xy, OUTER.xy - BEVEL, CORNER - BEVEL);
    const q = d.vec2f(flat, std.abs(p.z) - OUTER.z + BEVEL);
    return std.min(std.max(q.x, q.y), 0) + std.length(std.max(q, d.vec2f())) - BEVEL;
  };

  const glassNormal = (p: d.v3f) => {
    'use gpu';
    const e = d.vec2f(1, -1) * 0.002;
    return std.normalize(
      e.xyy * glassAt(p + e.xyy) +
        e.yyx * glassAt(p + e.yyx) +
        e.yxy * glassAt(p + e.yxy) +
        e.xxx * glassAt(p + e.xxx),
    );
  };

  const solids = (p: d.v3f) => {
    'use gpu';
    const c = centre();
    const terminal = p - c - d.vec3f(OUTER.x + 0.1, 0, 0);
    let hit = Solid({
      distance: sdRoundedBox3d(terminal, d.vec3f(0.17, 0.4, 0.27), 0.08),
      kind: METAL,
    });
    const at = room.$.plug;
    const q = p - at;
    // The plug's face takes the terminal; ribs for the fingers
    const ribs =
      0.012 *
      std.smoothstep(-0.4, 0.4, std.sin(q.x * 52)) *
      std.smoothstep(0.02, 0.08, q.x) *
      std.smoothstep(0.34, 0.28, q.x);
    hit = nearer(hit, sdRoundedBox3d(q, d.vec3f(0.34, 0.46, 0.32), 0.13) + ribs, PLUG);
    hit = nearer(
      hit,
      sdRoundedBox3d(q + d.vec3f(0.33, 0, 0), d.vec3f(0.055, 0.455, 0.305), 0.05),
      COLLAR,
    );
    const neck = std.length(q.yz) - std.mix(0.17, 0.095, std.saturate((q.x - 0.34) / 0.34));
    hit = nearer(hit, std.max(neck + 0.01 * std.sin(q.x * 75), std.abs(q.x - 0.5) - 0.19), PLUG);
    // The cable falls to the table in the plug's own plane, and runs off
    const tail = at.xy + d.vec2f(0.62, 0);
    const reach = 0.5 + at.y * 0.35;
    const middle = d.vec2f(tail.x + reach + 0.14, std.mix(0.075, at.y, 0.5));
    const line = sdBezier(p.xy, tail, d.vec2f(tail.x + reach, at.y + 0.001), middle);
    const far = sdBezier(
      p.xy,
      middle,
      d.vec2f(tail.x + reach + 0.28, 0.074),
      d.vec2f(tail.x + reach + 3, 0.075),
    );
    const cable = std.length(d.vec2f(std.min(line, far), p.z - at.z)) - 0.075;
    hit = nearer(hit, cable, CABLE);
    return hit;
  };

  const solidNormal = (p: d.v3f) => {
    'use gpu';
    const e = d.vec2f(1, -1) * 0.002;
    return std.normalize(
      e.xyy * solids(p + e.xyy).distance +
        e.yyx * solids(p + e.yyx).distance +
        e.yxy * solids(p + e.yxy).distance +
        e.xxx * solids(p + e.xxx).distance,
    );
  };

  /** Light the picture throws on a matte surface: its lamps, and the sun's own beam in front. */
  const lightAt = (p: d.v3f, normal: d.v3f, wrap: number) => {
    'use gpu';
    const c = centre();
    let sum = d.vec3f();
    const area = (INNER.x * INNER.y * 4) / (LAMPS.x * LAMPS.y);
    for (let i = d.i32(0); i < LAMPS.x; i++) {
      for (let j = d.i32(0); j < LAMPS.y; j++) {
        const uv = (d.vec2f(d.f32(i), d.f32(j)) + 0.5) / d.vec2f(LAMPS);
        const at = (uv - 0.5) * INNER * 2 * d.vec2f(1, -1);
        const away = c + d.vec3f(at, 0) - p;
        const square = std.dot(away, away);
        const to = away / std.sqrt(square);
        const leaving = 0.25 + 0.75 * std.abs(to.z);
        const meets = std.saturate((std.dot(normal, to) + wrap) / (1 + wrap));
        const radiance = std.textureSampleLevel(picture.$, sampler.$, uv, LAST).xyz;
        sum += radiance * ((leaving * meets * area) / (Math.PI * (square + 0.12)));
      }
    }
    // The rim's own glow, as a tube along the top and the bottom up to the charge
    const start = c.x - OUTER.x + 0.1;
    const x = std.clamp(p.x, start, std.max(room.$.sun.x, start + 0.02));
    const long = room.$.sun.x - start;
    for (const side of tgpu.unroll([-1, 1])) {
      const away = d.vec3f(x, c.y + side * (OUTER.y - 0.08), 0) - p;
      const far = std.length(away) + 0.05;
      const meets = std.saturate((std.dot(normal, away) / far + wrap) / (1 + wrap));
      sum += pipe.$ * ((meets * 0.1 * (long + 0.5)) / (far * (far + long * 0.5)));
    }
    // The spark at the terminal as the plug goes home
    if (room.$.spark > 0.002) {
      const away = c + d.vec3f(OUTER.x + 0.02, 0, 0.35) - p;
      const square = std.dot(away, away);
      const meets = std.saturate((std.dot(normal, away) / std.sqrt(square) + 0.2) / 1.2);
      sum += d.vec3f(1, 0.93, 0.8) * ((meets * room.$.spark * 5) / (square + 0.08));
    }
    return sum;
  };

  /** What the whole room gives back: the average of the picture, off the walls. */
  const bounce = () => {
    'use gpu';
    return (
      std.min(std.textureSampleLevel(picture.$, sampler.$, d.vec2f(0.5), 10).xyz, d.vec3f(4)) *
        0.3 +
      d.vec3f(0.009, 0.013, 0.024)
    );
  };

  /** The sun's beam through the glass: a warm pool that sweeps the table as the sun moves. */
  const beamAt = (p: d.v3f, normal: d.v3f, sharp: number) => {
    'use gpu';
    const from = d.vec3f(room.$.sun, 0.1);
    const away = from - p;
    const square = std.dot(away, away);
    const to = away / std.sqrt(square);
    const forward = std.pow(std.abs(to.z), 1.5);
    const meets = std.saturate(std.dot(normal, to));
    let light = (forward * meets) / (square + 0.2);
    if (sharp > 0 && light > 0.001) {
      // Glass gathers light in threads
      const flat = d.vec2f((p.x - from.x) / std.max(p.z, 0.2), p.z);
      const web = 1 - std.abs(perlin2d.sample(flat * d.vec2f(3.1, 1.1) + 5)) * 2.2;
      const fine =
        1 - std.abs(perlin2d.sample(flat * d.vec2f(7.3, 2.3) + room.$.time * 0.03)) * 2.2;
      light *= 0.75 + 0.6 * std.pow(std.saturate(web), 5) + 0.35 * std.pow(std.saturate(fine), 5);
      // The plug and its cable stand in the way
      let t = d.f32(0.04);
      const reach = std.sqrt(square);
      for (let i = d.u32(0); i < 18; i++) {
        const gap = solids(p + to * t).distance;
        light *= std.saturate(0.25 + (9 * gap) / t);
        t += std.clamp(gap, 0.05, 0.5);
        if (t > reach || light < 0.001) {
          break;
        }
      }
    }
    return sunbeam.$ * light;
  };

  const wallAt = (p: d.v3f) => {
    'use gpu';
    const rough =
      perlin2d.sample(p.xy * 1.7) * 0.5 +
      perlin2d.sample(p.xy * d.vec2f(5.3, 6.1)) * 0.3 +
      perlin2d.sample(p.xy * 17) * 0.12;
    const at = (p.xy - room.$.number.xy) / room.$.number.z;
    const uv = d.vec2f(at.x / aspect, -at.y);
    let paint = d.f32(0);
    let low = d.f32(0);
    if (uv.x > 0 && uv.x < 1 && uv.y > 0 && uv.y < 1) {
      paint = paintAt(uv);
      low = paintAt(uv + d.vec2f(0, 0.007));
    }
    const albedo = std.mix(PLASTER * (1 + rough * 0.12), room.$.paint.xyz, paint);
    const normal = std.normalize(d.vec3f(rough * 0.06, rough * 0.05 - (paint - low) * 0.5, 1));
    const light = lightAt(p, normal, 0.25) * 4 + bounce() * 3 + beamAt(p, normal, 0) * 1.3;
    return albedo * light + room.$.paint.xyz * (paint * room.$.paint.w);
  };

  const tableAt = (p: d.v3f, ray: d.v3f) => {
    'use gpu';
    const grain =
      perlin2d.sample(p.xz * d.vec2f(0.9, 13)) * 0.5 +
      perlin2d.sample(p.xz * d.vec2f(2.7, 41)) * 0.35;
    const normal = std.normalize(d.vec3f(grain * 0.006, 1, grain * 0.012));
    const c = centre();
    const albedo = TABLE * (1 + grain * 0.34);
    // Dark where the battery and the plug stand on it
    const foot = sdRoundedBox2d(p.xz - c.xz, d.vec2f(OUTER.x - 0.2, OUTER.z), 0.1);
    const contact = std.smoothstep(-0.12, 0.3, foot);
    const thing = solids(p + d.vec3f(0, 0.09, 0)).distance;
    const shade = 0.3 + 0.7 * std.smoothstep(-0.02, 0.32, thing);
    const light = (lightAt(p, normal, d.f32(0)) * (0.25 + 0.75 * contact) + bounce()) * shade;
    let color = albedo * (light * 2.8 + beamAt(p + normal * 0.01, normal, 1));

    // The satin mirrors the battery, softer with distance
    const mirror = std.reflect(ray, normal);
    const fresnel = 0.05 + 0.75 * std.pow(1 - std.saturate(-std.dot(ray, normal)), 4);
    const t = (OUTER.z - p.z) / std.min(mirror.z, -1e-3);
    if (p.z > OUTER.z && t > 0) {
      const at = p + mirror * t - c;
      const blur = 0.015 + t * 0.075;
      const rim = sdRoundedBox2d(at.xy, OUTER.xy, CORNER);
      const pane = sdRoundedBox2d(at.xy, INNER, INNER_CORNER);
      const level = std.log2(std.max((blur * TEXELS) / (INNER.x * 2), 1));
      const inside = std.smoothstep(blur, -blur, pane);
      const seen = std.min(
        pictureAt(std.clamp(at.xy, INNER * -0.98, INNER * 0.98), level),
        d.vec3f(9),
      );
      const edge = std.smoothstep(blur, -blur, rim) * (1 - inside);
      const lit = std.smoothstep(0.12, -0.12, at.x - (room.$.sun.x - c.x));
      color += (seen * inside + pipe.$ * (edge * lit * 0.3)) * fresnel * shade;
      color += bounce() * 1.2 * fresnel * (1 - std.max(inside, edge));
    }
    return color;
  };

  /** The room as glass and metal see it: dim walls, and a tall soft window on the left. */
  const reflected = (dir: d.v3f) => {
    'use gpu';
    const lamp = bounce();
    const across = d.vec2f(dir.x / std.max(dir.z, 0.05), dir.y / std.max(dir.z, 0.05));
    const strip =
      std.smoothstep(0.5, 0.36, std.abs(across.x + 1.2)) *
      std.smoothstep(0.1, 0.3, across.y) *
      std.smoothstep(1.9, 1.6, across.y);
    const up = std.smoothstep(-0.2, 1, dir.y);
    return lamp * (0.6 + 1.2 * up) + (lamp * 3 + 0.012) * strip;
  };

  const solidAt = (p: d.v3f, ray: d.v3f, kind: number) => {
    'use gpu';
    const normal = solidNormal(p);
    let albedo = d.vec3f(0.62, 0.05, 0.022);
    let gloss = d.f32(0.1);
    let metal = d.f32(0);
    if (kind === METAL) {
      albedo = d.vec3f(0.42, 0.4, 0.38) * (0.85 + 0.15 * std.sin(p.y * 160));
      metal = 1;
    } else if (kind === COLLAR) {
      albedo = d.vec3f(0.84, 0.79, 0.72);
      metal = 1;
      // The socket the terminal goes into, with its two contacts
      const q = p - room.$.plug;
      const socket = sdRoundedBox2d(q.zy, d.vec2f(0.21, 0.35), 0.07);
      const contact = sdRoundedBox2d(d.vec2f(q.z, std.abs(q.y) - 0.15), d.vec2f(0.1, 0.045), 0.03);
      const face = std.smoothstep(-0.7, -0.9, normal.x);
      albedo *= 1 - 0.93 * face * std.smoothstep(0.01, -0.01, socket);
      albedo = std.mix(
        albedo,
        d.vec3f(0.9, 0.7, 0.4),
        face * std.smoothstep(0.008, -0.008, contact),
      );
    } else if (kind === CABLE) {
      const q = p - room.$.plug;
      const braid = std.sin((q.x - q.y) * 70 + q.z * 60) * std.sin((q.x - q.y) * 70 - q.z * 60);
      albedo = std.mix(
        d.vec3f(0.6, 0.53, 0.43),
        d.vec3f(0.12, 0.09, 0.08),
        std.smoothstep(0.1, 0.35, braid),
      );
      gloss = 0.01;
    }
    const open = std.saturate(p.y / 0.35) * 0.6 + 0.4;
    const matte = (lightAt(p, normal, 0.3) * 1.9 + bounce() * 2.2) * open + beamAt(p, normal, 0);
    const mirror = std.reflect(ray, normal);
    const edge = std.pow(1 - std.saturate(-std.dot(ray, normal)), 5);
    // The picture's lamps as soft highlights
    let shine = reflected(mirror);
    const c = centre();
    const toward = std.normalize(c + d.vec3f(INNER.x * 0.7, 0.1, 0.2) - p);
    shine +=
      pictureAt(d.vec2f(INNER.x * 0.6, 0), 6) *
      std.pow(std.saturate(std.dot(mirror, toward)), 5) *
      1.2;
    const plain = albedo * matte + shine * (gloss + edge * 0.5);
    return std.mix(plain, albedo * (matte * 0.6 + shine * 0.9), metal);
  };

  /** Looks into the glass: the picture, bent at the rim, and the light the rim carries. */
  const batteryAt = (p: d.v3f, ray: d.v3f) => {
    'use gpu';
    const normal = glassNormal(p);
    const into = std.refract(ray, normal, 1 / 1.42);
    const t = (BACK - p.z) / std.min(into.z, -0.05);
    const at = p.xy + into.xy * t;
    const pane = sdRoundedBox2d(at, INNER, INNER_CORNER);
    const front = sdRoundedBox2d(p.xy, INNER, INNER_CORNER);
    const texel = room.$.pixel;
    let color = pictureAt(at, 0);

    // Past the picture's edge the glass folds it back, dimmer
    const sunX = room.$.sun.x - centre().x;
    const lit = std.smoothstep(0.05, -0.05, p.x - sunX);
    const hot = std.exp(-((p.x - sunX) ** 2) * 9);
    const bodyOf = std.min(pictureAt(std.clamp(at, INNER * -0.96, INNER * 0.96), 5), d.vec3f(5));
    // The rim is a lens: the picture's edge folded back, squeezed and upside down
    const inward = std.normalize(p.xy - std.clamp(p.xy, INNER * -0.62, INNER * 0.62) + 1e-4);
    const folded = p.xy - inward * (0.16 + 3.2 * std.max(front, 0) + 0.5 * std.abs(normal.z));
    const bent = std.min(pictureAt(folded, 2.5), d.vec3f(4));
    const depth = std.smoothstep(0, 0.2, front);
    const flow = 1 + 0.5 * room.$.charging * std.sin(p.x * 7 - room.$.time * 13);
    // A thread of light runs in the middle of the glass and thins towards its edges
    const core = std.exp(-((depth - 0.5) ** 2) * 26);
    const carried = pipe.$ * ((lit * (0.24 + 1.5 * core) + hot * (0.5 + 1.6 * core)) * flow);
    const glint = std.smoothstep(0.62, 0.8, normal.y) * std.smoothstep(0.97, 0.86, normal.y);
    const flare = std.exp(-std.length(p.xy - d.vec2f(OUTER.x, 0)) * 1.1) * room.$.spark * 9;
    const rim =
      bent * (0.12 + 0.34 * normal.z) * (0.6 + 0.4 * lit) +
      bodyOf * 0.1 +
      carried +
      (bounce() * 2.4 + 0.015) * glint +
      d.vec3f(flare);
    const outside = std.smoothstep(-texel, texel, pane);
    color = std.mix(color, bodyOf * 0.3, outside);
    color = std.mix(color, rim, std.smoothstep(-texel, texel, front));
    // A dark seam where the cavity meets the glass, and a lit lip under it
    color *= 1 - 0.55 * std.smoothstep(0.022, 0.004, std.abs(front));
    color +=
      (bodyOf * 0.35 + pipe.$ * lit * 0.2) * std.smoothstep(0.016, 0.004, std.abs(front - 0.024));

    const mirror = std.reflect(ray, normal);
    const fresnel = 0.035 + 0.8 * std.pow(1 - std.saturate(-std.dot(ray, normal)), 4);
    color = color * (1 - fresnel * 0.6) + reflected(mirror) * fresnel * 1.6;
    return color;
  };

  const fragment = tgpu.fragmentFn({ in: { uv: d.vec2f }, out: d.vec4f })(({ uv }) => {
    'use gpu';
    const lens = (uv * 2 - 1) * d.vec2f(1, -1) * room.$.lens;
    const ray = std.normalize(room.$.forward + room.$.right * lens.x + room.$.up * lens.y);
    const eye = room.$.eye;
    const sun = options.sunlight() * room.$.exposure;
    sunbeam.$ = sun * 0.3;
    pipe.$ = sun * 0.26 + room.$.ember;

    const floor = -eye.y / std.min(ray.y, -1e-4);
    const wall = (WALL - eye.z) / std.min(ray.z, -1e-4);
    let far = wall;
    if (ray.y < 0) {
      far = std.min(far, floor);
    }

    // The terminal, the plug and the cable, right of the glass
    const c = centre();
    let t = (0.95 - eye.z) / ray.z;
    let solid = d.f32(-1);
    const enters = eye.x + ray.x * t;
    if (enters > c.x + OUTER.x - 0.5) {
      for (let i = d.u32(0); i < 64; i++) {
        const hit = solids(eye + ray * t);
        if (hit.distance < 0.0012) {
          solid = hit.kind;
          break;
        }
        t += hit.distance * 0.9;
        if (t > far) {
          break;
        }
      }
    }

    let glass = d.f32(-1);
    let g = (OUTER.z - eye.z) / ray.z;
    const at = eye + ray * g - c;
    if (sdRoundedBox2d(at.xy, OUTER.xy, CORNER) < 0.12) {
      for (let i = d.u32(0); i < 28; i++) {
        const near = glassAt(eye + ray * g - c);
        if (near < 0.001) {
          glass = g;
          break;
        }
        g += near;
        if (g > far) {
          break;
        }
      }
    }

    let color = d.vec3f();
    if (solid >= 0 && (glass < 0 || t < glass)) {
      color = solidAt(eye + ray * t, ray, solid);
    } else if (glass >= 0) {
      color = batteryAt(eye + ray * glass - c, ray);
    } else if (ray.y < 0 && floor < wall) {
      color = tableAt(eye + ray * floor, ray);
    } else {
      color = wallAt(eye + ray * wall);
    }
    return d.vec4f(color, 1);
  });

  const pipeline = root.pipe(options.noise).createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment,
    targets: { format: options.format },
  });

  return {
    room,
    draw(pass: TgpuRenderCommands) {
      pipeline.with(pass).draw(3);
    },
  };
}
