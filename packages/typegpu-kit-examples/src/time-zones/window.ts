// The nine windows, one quad each: the sky from the shared tables, the city under it, and the
// colleague at the desk, marched as a distance field and lit by that sky, the lamp and the screen

import { linearToSrgb } from '@typegpu/color';
import { passes, tone, type Scope } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuBuffer, type TgpuUniform, type UniformFlag } from 'typegpu';
import { field, KEYS, LAMP, Look, OF, Pose, row, toHead, who } from './body.ts';
import { landAt, Outdoors, outdoors } from './land.ts';
import type { Tables } from './tables.ts';

export const COUNT = 9;
const DEGREE = Math.PI / 180;

/** Units from the caption plate's foot to a window's top, and where the horizon lies. */
export const VIEW = { tall: 2.95, foot: -0.5, horizon: 0.66 };
/** The eye across the desk. */
const EYE = d.vec3f(0, 2.35, 9);
/** Degrees of sky a unit spans, so a window takes in the sun from low over the roofs to mid-morning. */
const DEGREES = 26;
/** The sun's radius in units, high up and low over the roofs, where posters like it large. */
const DISC = { high: 0.055, low: 0.38 };
const STEPS = 44;

export const Pane = d.struct({
  /** The middle and half size in pixels, from the top left. */
  rect: d.vec4f,
  /** The sun's height and its bearing from the way the window faces, in degrees. */
  sun: d.vec2f,
  /** The pixels a unit spans. */
  unit: d.f32,
  /** 1 while this colleague can take the call, and while there is a party. */
  joins: d.f32,
  party: d.f32,
  /** 1 while fast asleep. */
  asleep: d.f32,
  /** Which side of the window the colleague sits on, in units. */
  side: d.f32,
  /** The caption plate's height in pixels. */
  plate: d.f32,
});

export const Panes = d.arrayOf(Pane, COUNT);

const YES = d.vec3f(1, 0.77, 0.19);
const NO = d.vec3f(0.155, 0.14, 0.185);

export interface WindowOptions {
  readonly tables: Tables;
  readonly panes: TgpuBuffer<typeof Panes> & UniformFlag;
  readonly poses: TgpuBuffer<d.WgslArray<typeof Pose>> & UniformFlag;
  readonly looks: readonly d.InferInput<typeof Look>[];
  readonly seconds: TgpuUniform<d.F32>;
}

/** The exposure for a sky of this mean luminance: an eye that adapts, but not all the way. */
export const exposureOf = (mean: number) => {
  'use gpu';
  return 12 * std.pow(mean / 0.04, -0.715);
};

/** Light that wraps round clay, on a surface facing `normal`. */
const softly = (normal: d.v3f, toward: d.v3f) => {
  'use gpu';
  return std.max(0, (std.dot(normal, toward) + 0.35) / 1.35);
};

export function createWindows(root: Scope, options: WindowOptions) {
  const { tables, seconds } = options;
  const panes = options.panes.as('uniform');
  const poses = options.poses.as('uniform');
  const looks = root.createUniform(d.arrayOf(Look, COUNT), [...options.looks]);

  const normalAt = (point: d.v3f) => {
    'use gpu';
    const e = d.vec2f(1, -1) * 0.004;
    return std.normalize(
      e.xyy * field(point + e.xyy).x +
        e.yyx * field(point + e.yyx).x +
        e.yxy * field(point + e.yxy).x +
        e.xxx * field(point + e.xxx).x,
    );
  };

  /** The face, painted on the head: eyes that close, a mouth that yawns or smiles, and cheeks. */
  const faceAt = (p: d.v3f, skin: d.v3f, fine: number) => {
    'use gpu';
    if (p.z < 0) {
      return d.vec3f(skin);
    }
    const q = d.vec2f(std.abs(p.x), p.y);
    const ink = d.vec3f(0.022, 0.012, 0.014);
    const open = who.$.head.w;
    const smile = who.$.left.w;
    const gape = who.$.chest.w;
    let color = std.mix(
      skin,
      skin * d.vec3f(1.1, 0.5, 0.42),
      0.55 * std.smoothstep(0.15, 0.03, std.length((q - d.vec2f(0.32, -0.13)) * d.vec2f(1, 1.25))),
    );
    // Eyes, squeezed to a curve as they close
    const at = q - d.vec2f(0.205, 0.05);
    const tall = 0.085 * open;
    const ball = std.length(at * d.vec2f(1.45, 0.085 / std.max(tall, 0.012))) - 0.085;
    const lid = std.max(std.abs(at.y + 0.02 - at.x * at.x * 5) - 0.013, std.abs(at.x) - 0.08);
    const eye = std.select(lid, ball, open > 0.25);
    color = std.mix(color, ink, std.saturate(0.5 - eye / fine));
    const glint = std.length(at - d.vec2f(-0.012, 0.035)) - 0.02;
    color = std.mix(color, d.vec3f(1), std.saturate(0.5 - glint / fine) * std.step(0.6, open));
    const brow = std.max(
      std.abs(q.y - 0.2 - open * 0.03 + q.x * q.x * 0.5) - 0.016,
      std.abs(q.x - 0.2) - 0.075,
    );
    color = std.mix(color, skin * 0.28, std.saturate(0.5 - brow / fine));
    // The mouth
    const m = p.xy - d.vec2f(0, -0.235);
    const curve = std.max(
      std.abs(m.y - (m.x * m.x * 4.5 - 0.02) * smile) - 0.014,
      std.abs(m.x) - 0.115,
    );
    color = std.mix(color, ink, std.saturate(0.5 - curve / fine) * std.step(gape, 0.3));
    const wide = 0.07 + 0.045 * smile;
    const hole = std.length(m * d.vec2f(1 / wide, 1 / std.max(0.15 * gape, 0.02))) * wide - wide;
    const throat = std.mix(
      d.vec3f(0.09, 0.012, 0.015),
      d.vec3f(0.6, 0.12, 0.12),
      std.smoothstep(-0.02, -0.1, m.y),
    );
    return std.mix(color, throat, std.saturate(0.5 - hole / fine) * std.step(0.3, gape));
  };

  const dogFace = (point: d.v3f, fur: d.v3f, fine: number) => {
    'use gpu';
    const p = point - d.vec3f(0, 1.16 + (who.$.more.w - 1) * 2.4, 0);
    if (p.z < -0.1) {
      return d.vec3f(fur);
    }
    const q = d.vec2f(std.abs(p.x), p.y);
    // A pale blaze, and one brown eye patch
    const pale = std.min(std.abs(p.x) - 0.09 - std.max(0, -p.y) * 0.5, std.length(p.xy + d.vec2f(0, 0.62)) - 0.3);
    let color = std.mix(fur, d.vec3f(0.92, 0.85, 0.75), std.saturate(0.5 - pale / 0.03));
    const eye = std.length((q - d.vec2f(0.19, 0.08)) * d.vec2f(1.2, 1)) - 0.07;
    color = std.mix(color, d.vec3f(0.015), std.saturate(0.5 - eye / fine));
    const glint = std.length(q - d.vec2f(0.18, 0.11)) - 0.02;
    color = std.mix(color, d.vec3f(1), std.saturate(0.5 - glint / fine));
    const smile = std.max(
      std.abs(q.y + 0.31 + 0.07 * std.cos(q.x * 22)) - 0.013,
      q.x - 0.14,
    );
    return std.mix(color, d.vec3f(0.03), std.saturate(0.5 - smile / fine) * std.step(0.3, p.z));
  };

  const paintOf = (point: d.v3f, made: number, fine: number) => {
    'use gpu';
    const look = looks.$[row.$];
    switch (d.u32(made + 0.5)) {
      case OF.desk:
        return d.vec3f(0.56, 0.36, 0.2);
      case OF.skin:
        return faceAt(
          toHead(point + d.vec3f(0, who.$.more.z * 2.6, 0)),
          look.skin,
          fine * 1.4,
        );
      case OF.shirt: {
        const band = std.smoothstep(0.42, 0.5, std.abs(std.fract(point.y * 4.2) - 0.5));
        // Striped pyjamas under the nightcap
        return std.mix(look.shirt, std.mix(look.shirt, d.vec3f(0.9), 0.75), band * who.$.leftElbow.w);
      }
      case OF.hair:
        return d.vec3f(look.hair);
      case OF.trim:
        return d.vec3f(look.trim);
      case OF.keyboard: {
        const cell = (point.xz - KEYS.middle.xz) / d.vec2f(0.1, 0.095);
        const key = std.abs(std.fract(cell) - 0.5);
        const cap = std.smoothstep(0.46, 0.38, std.max(key.x, key.y));
        return std.mix(d.vec3f(0.24, 0.23, 0.27), d.vec3f(0.86, 0.84, 0.8), cap);
      }
      case OF.shade:
        return look.trim * 0.8 + 0.1;
      case OF.metal:
        return d.vec3f(0.13, 0.12, 0.15);
      case OF.mug:
        return d.vec3f(0.88, 0.85, 0.8);
      case OF.fur:
        return dogFace(point, d.vec3f(0.62, 0.3, 0.1), fine * 1.4);
      case OF.ear:
        return d.vec3f(0.24, 0.09, 0.035);
      case OF.hat: {
        const twist = std.fract((point.y * 2.4 + point.x * 1.6) * 1.3);
        return std.mix(look.trim, d.vec3f(0.95), std.smoothstep(0.48, 0.52, twist));
      }
      default:
        return d.vec3f(0.018, 0.016, 0.022);
    }
  };

  const Vertex = d.struct({
    position: d.vec4f,
    at: d.vec2f,
    row: d.u32,
    sky: d.vec3f,
    sun: d.vec3f,
    /** The sun on the clouds, whose horizon lies lower. */
    glow: d.vec3f,
    exposure: d.f32,
  });

  return passes.drawing({
    label: 'windows',
    Vertex,
    draw: (pass) => pass.draw(4, COUNT),
    primitive: { topology: 'triangle-strip' },
    interpolate: { sky: 'flat', sun: 'flat', glow: 'flat', exposure: 'flat' },
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const pane = panes.$[instanceIndex];
      const corner = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1)) * 2 - 1;
      // A pixel more all round for the soft edge
      const at = corner * (pane.rect.zw + 1);
      const uv = (pane.rect.xy + at) / passes.viewport.$.size;
      const light = tables.daylightAt(pane.sun.x);
      const exposure = exposureOf(light.mean);
      return Vertex({
        position: d.vec4f(uv.x * 2 - 1, 1 - uv.y * 2, 0, 1),
        at,
        row: instanceIndex,
        sky: light.sky * exposure,
        sun: (light.sun * exposure) / Math.PI,
        glow: tables.daylightAt(pane.sun.x + 2.2).sun * exposure,
        exposure,
      });
    },
    blend: { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: {} },
    pixelOf: (vertex) => {
      'use gpu';
      const pane = panes.$[vertex.row];
      row.$ = vertex.row;
      who.$ = Pose(poses.$[vertex.row]);
      const fine = 1 / pane.unit;
      const night = std.smoothstep(1.5, -5, pane.sun.x);
      const time = seconds.$ + d.f32(vertex.row) * 1.7;

      // Units, from the foot of the desk up
      const at = d.vec2f(vertex.at.x, pane.rect.w - vertex.at.y) * fine + d.vec2f(0, VIEW.foot);
      const up = (at.y - VIEW.horizon) * DEGREES;
      const across = at.x * DEGREES;
      const around = pane.sun.y - across;
      const wrapped = around - 360 * std.floor(around / 360 + 0.5);

      // The sky, its sun and stars
      let color = tables.skyAt(std.max(up, 0.05), wrapped, pane.sun.x) * vertex.exposure;
      const haze = tables.skyAt(1.2, wrapped, pane.sun.x) * vertex.exposure;
      const sunAt = d.vec2f(pane.sun.y / DEGREES, VIEW.horizon + pane.sun.x / DEGREES);
      const low = std.smoothstep(14, 1, pane.sun.x);
      // Refraction flattens it as it sets
      const disc =
        std.length((at - sunAt) * d.vec2f(1, 1 + low * 0.13)) - std.mix(DISC.high, DISC.low, low);
      const share = std.saturate(0.5 - disc / fine);
      const glare = std.max(std.max(vertex.sun.x, vertex.sun.y), vertex.sun.z);
      const hot = vertex.sun / std.max(glare, 1e-3);
      const fiery = std.mix(d.vec3f(2.6), hot * 0.3 + d.vec3f(0.95, 0.66, 0.24), low);
      const shines = std.saturate(glare * 6);
      color += hot * 0.3 * std.exp(-std.max(disc, 0) * 5) * std.saturate(glare * 3) * (1 - low * 0.6);
      const speck = at * 11;
      randf.seed3(d.vec3f(std.floor(speck), d.f32(vertex.row)));
      if (randf.sample() > 0.8) {
        const place = d.vec2f(randf.sample(), randf.sample()) * 0.7 + 0.15;
        const size = randf.sample();
        const far = std.length(std.fract(speck) - place) / 11;
        const beat = 0.75 + 0.25 * std.sin(time * 2 + size * 40);
        const star = std.saturate(1.1 - far / std.max(fine * 0.9, 0.012 * size + 0.004));
        color += d.vec3f(0.85, 0.92, 1) * star * beat * std.smoothstep(-7, -13, pane.sun.x) * 0.9;
      }

      // Streaks of cloud, which the sun still reaches after it has left the ground
      const own = d.f32(vertex.row);
      const drift =
        d.vec2f(at.x * (0.42 + 0.05 * own) + time * 0.014, at.y * (1.7 + std.sin(own * 5) * 0.6)) +
        d.vec2f(own * 7.31, own * 3.77);
      const billow =
        perlin2d.sample(drift) +
        perlin2d.sample(drift * 2.3 + 3.1) * 0.5 +
        perlin2d.sample(drift * 5.1 + 9.7) * 0.22;
      const cloud = std.smoothstep(0.14 + 0.1 * std.sin(own * 2.6), 0.64, billow) * std.smoothstep(0.5, 1.1, at.y) * 0.85;
      const facing = 0.16 + 0.5 * std.exp(-std.length(at - sunAt) * 0.9);
      const lining = vertex.glow * facing + vertex.sky * 0.85;
      color = std.mix(color, fiery, share * shines);
      color = std.mix(color, lining, cloud * (1 - share * 0.5));

      // The city, lit where the sun stands on this side of it
      const behind = std.cos(pane.sun.y * DEGREE);
      const steep = std.sin(std.max(pane.sun.x, 0) * DEGREE);
      outdoors.$ = Outdoors({
        sky: vertex.sky + d.vec3f(0.006, 0.007, 0.012) * night,
        sun: vertex.sun * (std.max(-behind, 0) * 0.45 + 0.025 + steep * 0.2),
        haze,
        night,
        fine,
        seconds: time,
      });
      const mark = -std.sign(pane.side) * std.min(1.12, pane.rect.z * fine * 0.62);
      color = landAt(color, at - d.vec2f(0, VIEW.horizon), mark, d.i32(vertex.row));

      // The colleague. Rays start in front of the desk's edge and end behind it
      const origin = EYE + d.vec3f(pane.side, 0, 0);
      const ray = std.normalize(d.vec3f(at, 0) - origin);
      const last = (EYE.z + 1.15) / -ray.z;
      let t = (EYE.z - 1) / -ray.z;
      let near = d.f32(1e3);
      let made = d.f32(-1);
      const shift = d.vec3f(pane.side, 0, 0);
      for (let i = 0; i < STEPS; i++) {
        const point = origin + ray * t - shift;
        const found = field(point);
        if (found.x < fine * 0.35) {
          made = found.y;
          near = 0;
          break;
        }
        near = std.min(near, found.x);
        t += found.x * 0.92;
        if (t > last) {
          break;
        }
      }
      const lamp = who.$.more.x;
      const screen = who.$.more.y;
      const warm = d.vec3f(1, 0.6, 0.26);
      const sunRay = d.vec3f(
        std.sin(pane.sun.y * DEGREE) * std.cos(pane.sun.x * DEGREE),
        std.sin(pane.sun.x * DEGREE),
        -behind * std.cos(pane.sun.x * DEGREE),
      );
      if (made > -0.5) {
        const point = origin + ray * t - shift;
        const normal = normalAt(point);
        const albedo = paintOf(point, made, fine);
        const open = std.saturate(0.35 + field(point + normal * 0.16).x * 4.4);
        // The window lights from behind, and the room gives some of it back
        const pale = d.vec3f(1.12, 1, 0.86) * tone.luminance(vertex.sky);
        const room = std.mix(vertex.sky, pale, 0.6) * (1.25 + normal.y * 0.35);
        let light = room + d.vec3f(0.03, 0.032, 0.055);
        const inside = std.smoothstep(-0.05, 0.25, behind);
        let shadow = d.f32(1);
        if (inside * glare > 0.01) {
          let s = d.f32(0.05);
          for (let i = 0; i < 14; i++) {
            const clear = field(point + normal * 0.02 + sunRay * s).x;
            shadow = std.min(shadow, 0.5 + (0.5 * clear) / (0.07 * s + 0.01));
            s += std.clamp(clear, 0.05, 0.3);
            if (shadow < 0.02 || point.z + sunRay.z * s < -1.2) {
              break;
            }
          }
          shadow = std.smoothstep(0, 1, std.saturate(shadow));
        }
        light += vertex.sun * std.max(std.dot(normal, sunRay), 0) * inside * shadow * 1.5;
        const toLamp = LAMP - point;
        const lampFar = std.dot(toLamp, toLamp);
        light += (warm * lamp * softly(normal, std.normalize(toLamp)) * 0.95) / (0.25 + lampFar);
        const toScreen = d.vec3f(0, 0.75, 2.2) - point;
        light += d.vec3f(0.42, 0.6, 1) * screen * softly(normal, std.normalize(toScreen)) * 0.34;
        // Party lights that go round
        const beat = time * 3;
        const disco = d.vec3f(std.sin(beat), std.sin(beat + 2.1), std.sin(beat + 4.2)) * 0.5 + 0.5;
        light += disco * disco * pane.party * softly(normal, d.vec3f(-0.5, 0.6, 0.62)) * (0.15 + 0.5 * night);
        let body = albedo * light * open;
        const rim = std.pow(1 - std.saturate(-std.dot(normal, ray)), 3);
        body += (vertex.sky * 0.5 + vertex.sun * inside * 0.35 * shadow) * rim * open;
        if (made === OF.shade) {
          body += (looks.$[row.$].trim * 0.5 + warm * 0.5) * lamp * 0.75;
        }
        if (made === OF.dark) {
          body += haze * std.smoothstep(0.55, 0.95, normal.y + normal.x * 0.4) * 0.8;
        }
        color = d.vec3f(body);
      }
      // The bulb's bloom
      const bulb = std.length(at - d.vec2f(LAMP.x + pane.side, LAMP.y + 0.02));
      color += warm * lamp * (0.05 / (bulb * bulb * 6 + 0.14)) * 0.55;

      // A little more colour than the eye would see, as film gives
      const grey = d.vec3f(tone.luminance(color));
      let shown = linearToSrgb(tone.neutral(std.max(grey + (color - grey) * 1.28, d.vec3f())));

      // Snores
      if (pane.asleep > 0.01) {
        for (let i = 0; i < 3; i++) {
          const age = std.fract(time * 0.3 + d.f32(i) / 3);
          const size = 0.07 + age * 0.12;
          const place = d.vec2f(
            pane.side - 0.35 - age * 0.35 + 0.06 * std.sin(age * 9),
            1.15 + age * 1.05,
          );
          const z = (at - place) / size;
          const bars = std.max(std.abs(std.abs(z.y) - 0.8) - 0.2, std.abs(z.x) - 0.85);
          const slant = std.max(std.abs(z.x - z.y * 0.75) - 0.27, std.abs(z.y) - 0.9);
          const ink = std.saturate(0.5 - (std.min(bars, slant) * size) / fine);
          const alpha = ink * pane.asleep * std.smoothstep(0, 0.15, age) * std.smoothstep(1, 0.75, age);
          shown = std.mix(shown, d.vec3f(1), alpha * 0.95);
        }
      }

      // The caption plate on the front of the desk
      const plate = vertex.at.y - (pane.rect.w - pane.plate);
      shown = std.mix(shown, std.mix(NO, YES, pane.joins), std.saturate(plate + 0.5));
      const corner = std.min(pane.rect.w, pane.rect.z) * 0.12;
      const edge = sdRoundedBox2d(vertex.at, pane.rect.zw, corner);
      return d.vec4f(tone.dither(shown, vertex.position.xy, d.f32(1)), 1) * std.saturate(0.5 - edge);
    },
  });
}
