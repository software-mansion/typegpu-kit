import type { Frame } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import type { SkyTables } from './air.ts';
import { GLOBE, HORIZON, RADIUS, SKY_RISE, type Stage } from './stage.ts';

const LAND = 384;
/** Tallest land above the horizon's level, in globe units. */
const TALL = 0.36;
const STEPS = 44;
/** Where the lander stands, on its flat patch. */
const LANDER = d.vec2f(0.3, 0.36);
/** Its size: the hull is a tenth of this across. */
const CRAFT = 1;
const EARTH = 0;
const MARS = 1;
const TWIN = 2;
const TITAN = 3;

/** A world under glass: a landscape baked when the planet changes, and that planet's own sky. */
export function createGlobe(
  root: TgpuRoot,
  options: { stage: TgpuUniform<typeof Stage>; air: SkyTables },
) {
  const { stage, air } = options;
  const land = root.createTexture({ size: [LAND, LAND], format: 'rgba16float' }).$usage('storage', 'sampled');
  const landView = land.createView();
  const landOut = land.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  /** The globe's middle, which leans with the lamp. */
  const globeAt = () => {
    'use gpu';
    return GLOBE + d.vec3f(stage.$.rock * GLOBE.y, 0, 0);
  };

  const heap = (p: d.v2f) => {
    'use gpu';
    let sum = d.f32(0);
    let size = d.f32(0.5);
    let at = d.vec2f(p);
    for (let i = d.u32(0); i < 5; i++) {
      sum += perlin2d.sample(at) * size;
      at = d.vec2f(at.x * 1.6 + at.y * 1.2, at.y * 1.6 - at.x * 1.2) + 3.7;
      size *= 0.5;
    }
    return sum;
  };

  const ridges = (p: d.v2f) => {
    'use gpu';
    let sum = d.f32(0);
    let size = d.f32(0.5);
    let at = d.vec2f(p);
    for (let i = d.u32(0); i < 5; i++) {
      const crest = 1 - std.abs(perlin2d.sample(at)) * 1.6;
      sum += crest * crest * size;
      at = d.vec2f(at.x * 1.6 + at.y * 1.2, at.y * 1.6 - at.x * 1.2) + 7.1;
      size *= 0.48;
    }
    return sum;
  };

  /** Height of the land from 0 to 1, over a square two units wide. The sun sets at -y. */
  const shapeOf = (p: d.v2f, planet: number) => {
    'use gpu';
    const across = std.abs(p.x + 0.1);
    // Valleys open towards the sun, so it sets between hills
    const sides = std.smoothstep(0.14, 0.75, across + p.y * 0.12);
    const far = std.smoothstep(0.5, -0.7, p.y);
    if (planet === EARTH) {
      const hills = ridges(p * 1.9 + 4.2) - 0.52;
      return std.max(hills * sides * (0.45 + far * 0.7) * 1.25 + heap(p * 5) * 0.03 * sides - 0.02, 0);
    }
    if (planet === MARS) {
      const mesa = std.smoothstep(0.02, 0.2, heap(p * 1.7 + 11.3));
      const dune = 1 - std.abs(std.sin((p.y + heap(p * 1.4) * 0.45) * 13));
      return mesa * sides * (0.28 + far * 0.42) + dune * 0.045 + heap(p * 9) * 0.03 + 0.04;
    }
    if (planet === TWIN) {
      const puff = 1 - std.abs(heap(p * 1.5 + 2.2)) * 2;
      return puff * puff * 0.17 + sides * 0.24 * (0.6 + heap(p * 2.2)) + 0.02;
    }
    if (planet === TITAN) {
      const shore = heap(p * 1.8 + 31.4) + sides * 0.42 - 0.2;
      return std.max(shore * 0.6 + heap(p * 8) * 0.04, 0);
    }
    const plates = std.smoothstep(0, 0.09, std.abs(perlin2d.sample(p * 5.5 + heap(p * 3) * 0.7)));
    const cone = std.max(0.62 - std.length((p - d.vec2f(-0.52, -0.5)) * d.vec2f(1, 1.2)) * 1.35, 0);
    return cone * 0.95 + plates * 0.05 + heap(p * 6) * 0.05 + 0.03;
  };

  const heightOf = (p: d.v2f, planet: number) => {
    'use gpu';
    const flat = std.smoothstep(0.13, 0.26, std.length(p - LANDER));
    return std.mix(0.035, std.saturate(shapeOf(p, planet)), flat);
  };

  const bake = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= LAND || gid.y >= LAND) return;
    const p = ((d.vec2f(gid.xy) + 0.5) / LAND) * 2 - 1;
    const planet = stage.$.planet;
    const e = 2 / LAND;
    const height = heightOf(p, planet);
    const slope = d.vec2f(
      heightOf(p + d.vec2f(e, 0), planet) - height,
      heightOf(p + d.vec2f(0, e), planet) - height,
    );
    std.textureStore(landOut.$, gid.xy, d.vec4f(height, slope / e, heap(p * 14)));
  });
  const bakePipeline = root.createComputePipeline({ compute: bake });

  const landAt = (p: d.v2f) => {
    'use gpu';
    return std.textureSampleLevel(landView.$, smooth.$, p * 0.5 + 0.5, 0);
  };

  /** The sky a point on the glass shows, as if the eye stood on the horizon's level. */
  const skyFor = (q: d.v3f) => {
    'use gpu';
    const rise = std.max((q.y - HORIZON) * SKY_RISE, 0.0015);
    const turn = std.atan2(q.x, -q.z);
    const across = std.cos(rise);
    return d.vec3f(std.sin(turn) * across, std.sin(rise), -std.cos(turn) * across);
  };

  /** A sun's disc, darker to its rim, flattened as air does near the horizon. */
  const disc = (ray: d.v3f, sun: d.v3f, radius: number) => {
    'use gpu';
    const flat = 1.18 - std.saturate(sun.y * 4) * 0.18;
    const turn = std.atan2(ray.x, -ray.z) - std.atan2(sun.x, -sun.z);
    const away = std.length(d.vec2f(std.atan2(std.sin(turn), std.cos(turn)), ((ray.y - sun.y) * flat) / SKY_RISE)) / std.max(radius, 1e-4);
    return std.smoothstep(1.04, 0.94, away) * std.sqrt(std.max(1.05 - away * away * 0.7, 0));
  };

  const suns = (ray: d.v3f) => {
    'use gpu';
    const s = air.suns.$;
    const l = air.lamp.$;
    return (
      l.firstDisc * disc(ray, s.first, stage.$.radii.x) +
      l.secondDisc * (disc(ray, s.second, stage.$.radii.y) * stage.$.pair)
    );
  };

  /** Stars that come out where the sky is dark. */
  const starsAt = (ray: d.v3f, sky: d.v3f) => {
    'use gpu';
    const cell = d.vec2f(std.atan2(ray.x, -ray.z) * 26, ray.y * 34);
    const grain = perlin2d.sample(cell) * perlin2d.sample(cell * 1.7 + 9.1);
    const dark = std.smoothstep(0.9, 0.05, std.length(sky) * air.lamp.$.seen);
    return std.smoothstep(0.2, 0.32, grain) * dark * std.smoothstep(0.05, 0.4, ray.y);
  };

  const turned = (p: d.v3f) => {
    'use gpu';
    const c = std.cos(stage.$.spin);
    const s = std.sin(stage.$.spin);
    return d.vec3f(p.x * c + p.z * s, p.y, p.z * c - p.x * s);
  };

  /** Distance to the lander, no taller than a grain of rice. */
  const lander = (p: d.v3f) => {
    'use gpu';
    const q = (p - d.vec3f(LANDER.x, HORIZON + 0.035 * TALL + stage.$.hop, LANDER.y)) / CRAFT;
    const side = d.vec3f(std.abs(q.x), q.y, std.abs(q.z));
    const across = std.length(q.xz);
    const hull = std.max(across - 0.105 + std.abs(q.y - 0.115) * 0.5, std.abs(q.y - 0.115) - 0.04);
    const dome = std.length(q - d.vec3f(0, 0.15, 0)) - 0.068;
    const foot = d.vec3f(0.115, 0.008, 0.115);
    const hip = d.vec3f(0.05, 0.1, 0.05);
    const t = std.saturate(std.dot(side - foot, hip - foot) / std.dot(hip - foot, hip - foot));
    const legs = std.min(std.length(side - foot - (hip - foot) * t) - 0.01, std.length((side - foot) * d.vec3f(1, 2.2, 1)) - 0.028);
    const mast = std.max(std.length(q.xz) - 0.005, std.abs(q.y - 0.25) - 0.04);
    return std.min(std.min(std.min(hull, dome), legs), mast) * CRAFT * 0.85;
  };

  /** The light of the land where a ray meets it. */
  const landLight = (at: d.v3f, ray: d.v3f, sky: d.v3f, craft: boolean) => {
    'use gpu';
    const s = air.suns.$;
    const l = air.lamp.$;
    const texel = landAt(at.xz);
    const planet = stage.$.planet;
    let normal = std.normalize(d.vec3f(-texel.y * TALL, 1, -texel.z * TALL));
    let color = d.vec3f(0.3);
    let wet = d.f32(0);
    const grit = 0.8 + texel.w * 0.8;
    if (planet === EARTH) {
      wet = std.smoothstep(0.012, 0.002, texel.x);
      color = std.mix(d.vec3f(0.12, 0.13, 0.07), d.vec3f(0.3, 0.26, 0.22), std.smoothstep(0.25, 0.5, texel.x)) * grit;
      color = std.mix(color, d.vec3f(0.85), std.smoothstep(0.46, 0.6, texel.x + texel.w * 0.1));
    } else if (planet === MARS) {
      color = std.mix(d.vec3f(0.5, 0.2, 0.09), d.vec3f(0.3, 0.12, 0.07), std.saturate(texel.x * 2)) * grit;
    } else if (planet === TWIN) {
      color = std.mix(d.vec3f(0.2, 0.24, 0.5), d.vec3f(0.85, 0.75, 0.9), std.saturate(texel.x * 3.2));
    } else if (planet === TITAN) {
      wet = std.smoothstep(0.012, 0.002, texel.x);
      color = d.vec3f(0.3, 0.17, 0.08) * grit;
    } else {
      const crack = std.smoothstep(0.07, 0.03, texel.x);
      color = std.mix(d.vec3f(0.34, 0.22, 0.1) * grit, d.vec3f(0.1, 0.05, 0.02), crack);
    }
    if (craft) {
      // Gold foil under a white dome with one round window
      const part = at.y - HORIZON - stage.$.hop;
      color = std.select(d.vec3f(0.85, 0.5, 0.16), d.vec3f(0.9, 0.88, 0.84), part > 0.16);
      const pane = std.length(d.vec2f(at.x - LANDER.x - 0.01, part - 0.195)) - 0.026;
      color = std.select(color, d.vec3f(0.05, 0.08, 0.12), pane < 0 && part > 0.16);
      wet = 0;
      const e = d.vec2f(0.003, 0);
      const here = lander(at);
      normal = std.normalize(
        d.vec3f(lander(at + e.xyy) - here, lander(at + e.yxy) - here, lander(at + e.yyx) - here),
      );
    }
    const wrap = std.select(0.12, 0.45, planet === TWIN);
    const facing = std.saturate((std.dot(normal, s.first) + wrap) / (1 + wrap));
    const facing2 = std.saturate((std.dot(normal, s.second) + wrap) / (1 + wrap));
    let light = color * ((l.firstDisc * facing + l.secondDisc * facing2) * 0.45 + l.sky * (0.9 + 0.5 * normal.y));
    if (wet > 0.01) {
      // Ripples lay the sky and the sun's path on the water
      const wave = perlin2d.sample(at.xz * d.vec2f(26, 70) + d.vec2f(0, stage.$.time * 1.4));
      const wave2 = perlin2d.sample(at.xz * d.vec2f(60, 150) - d.vec2f(stage.$.time, 0));
      const tilt = std.normalize(d.vec3f(wave2 * 0.05, 1, wave * 0.09 + wave2 * 0.05));
      let back = std.reflect(ray, tilt);
      back = std.normalize(d.vec3f(back.x, std.abs(back.y) * 0.8 + 0.01, back.z));
      // In the globe's squeezed sky
      const seen = d.vec3f(back.x, HORIZON + back.y / SKY_RISE * 0.6, back.z);
      const up = skyFor(seen);
      const glitter = std.pow(std.max(std.dot(up, s.first), 0), 220) * 0.5;
      const mirror = air.skyAt(up) * 0.4 + l.firstDisc * glitter * 0.6;
      light = std.mix(light, mirror, wet);
    }
    // Air between: the far land goes to the sky's colour over it
    const far = std.saturate(std.length(at - d.vec3f(0, HORIZON, 0.95)) / 1.9);
    const thick = std.select(std.select(0.8, 1.7, planet >= TITAN), 0.7, planet === EARTH);
    const haze = 1 - std.exp(-far * far * thick);
    return std.mix(light, sky, haze);
  };

  /** The ground cut by the glass, `deep` below its surface: water over a sea bed, or strata. */
  const cutLight = (at: d.v3f, deep: number) => {
    'use gpu';
    const s = air.suns.$;
    const l = air.lamp.$;
    const planet = stage.$.planet;
    const fall = deep / 0.5;
    const turn = std.atan2(at.x, at.z);
    const rough = perlin2d.sample(d.vec2f(turn * 5, at.y * 9)) * 0.5 + perlin2d.sample(d.vec2f(turn * 19, at.y * 40)) * 0.25;
    const bands = std.sin((at.y + rough * 0.05) * 62) * 0.5 + 0.5;
    const light = (l.firstDisc + l.secondDisc) * 0.05 + l.sky * 0.75;
    if (planet === EARTH || planet === TITAN) {
      const shafts = perlin2d.sample(d.vec2f(turn * 9 + stage.$.time * 0.12, 0.5)) * 0.35 + 0.8;
      const clear = std.select(d.vec3f(0.42, 0.21, 0.05), d.vec3f(0.1, 0.5, 0.56), planet === EARTH);
      const floor = 0.33 + rough * 0.05 + std.sin(turn * 3 + 1) * 0.03;
      const bed = std.smoothstep(floor - 0.01, floor + 0.01, deep);
      const water = clear * std.exp(clear * -1 * fall * 1.4) * std.exp(-fall * 2.2) * (shafts + 0.2);
      const lip = std.smoothstep(0.012, 0, deep) * 0.8;
      return light * (std.mix(water, d.vec3f(0.12, 0.09, 0.06) * (0.6 + bands * 0.5), bed) * 1.3 + lip);
    }
    if (planet === TWIN) {
      // Cloud, thinning down to the dark
      const billow = perlin2d.sample(d.vec2f(turn * 6, at.y * 7 + stage.$.time * 0.05)) * 0.5 + 0.6;
      return light * std.mix(d.vec3f(0.8, 0.62, 0.95), d.vec3f(0.12, 0.1, 0.42), std.saturate(fall * 1.3)) * billow;
    }
    const pale = std.select(d.vec3f(0.5, 0.33, 0.14), d.vec3f(0.56, 0.24, 0.11), planet === MARS);
    let rock = std.mix(pale * 0.55, pale * 1.5, bands * 0.6 + rough) * std.exp(-fall * 0.7);
    if (planet !== MARS) {
      // Magma, low under the plates
      const melt = std.smoothstep(0.3, 0.44, deep + rough * 0.12);
      rock += d.vec3f(1.5, 0.32, 0.04) * melt * (0.7 / std.max(l.seen, 0.01));
      return rock * std.mix(light, d.vec3f(1), melt);
    }
    return rock * light * (0.9 + 0.2 * std.saturate(s.first.y * 4));
  };

  /**
   * The light a ray brings through the glass: `enter` is where it meets the globe, from its middle.
   */
  const inside = (enter: d.v3f, ray: d.v3f) => {
    'use gpu';
    const bent = std.refract(ray, enter, 1 / 1.07);
    const o = turned(enter);
    const v = turned(bent);
    const far = -2 * std.dot(o, v);
    const out = o + v * far;
    const up = skyFor(out);
    const sky = air.skyAt(up);

    // Below the ground at once: the glass cuts it
    const deep = HORIZON + landAt(o.xz).x * TALL - o.y;
    if (deep > 0) return cutLight(o, deep) * air.lamp.$.seen;

    // The land's height is met by stepping, then halving the last step
    let hit = d.f32(-1);
    let before = d.f32(0);
    const top = HORIZON + TALL;
    if (out.y < top || o.y < top) {
      const step = far / STEPS;
      for (let i = d.u32(1); i <= STEPS; i++) {
        const t = d.f32(i) * step;
        const p = o + v * t;
        if (p.y < HORIZON + landAt(p.xz).x * TALL) {
          hit = t;
          break;
        }
        before = t;
      }
      if (hit > 0) {
        for (let i = d.u32(0); i < 6; i++) {
          const middle = (before + hit) * 0.5;
          const p = o + v * middle;
          if (p.y < HORIZON + landAt(p.xz).x * TALL) {
            hit = middle;
          } else {
            before = middle;
          }
        }
      }
    }
    // The lander, where a ray passes near it
    const mid = d.vec3f(LANDER.x, HORIZON + 0.15 + stage.$.hop, LANDER.y);
    const close = std.dot(mid - o, v);
    let craft = false;
    if (std.length(o + v * close - mid) < 0.26) {
      let t = std.max(close - 0.26, 0);
      for (let i = d.u32(0); i < 28; i++) {
        const near = lander(o + v * t);
        if (near < 0.0012) {
          craft = hit < 0 || t < hit;
          break;
        }
        t += near;
        if (t > close + 0.26) break;
      }
      if (craft) hit = t;
    }

    let light = d.vec3f();
    if (hit > 0) {
      light = landLight(o + v * hit, v, sky, craft);
    } else {
      light = sky + suns(up) * 0.9 + starsAt(up, sky) * 0.12 / air.lamp.$.seen;
    }
    // The mast's lamp
    const beacon = d.vec3f(LANDER.x, HORIZON + 0.305 + stage.$.hop, LANDER.y);
    const off = std.length(o + v * std.dot(beacon - o, v) - beacon);
    const blink = std.pow(std.max(std.sin(stage.$.time * 3.2), 0), 12);
    const glow = std.exp(-off * off * 5000) * blink * 4;
    // Bright glows keep their colour, as film does
    const shown = light * air.lamp.$.seen;
    const level = std.dot(shown, d.vec3f(0.2126, 0.7152, 0.0722));
    return shown / (1 + level * 0.5) + d.vec3f(1, 0.12, 0.06) * glow;
  };

  let stale = true;
  return {
    inside,
    globeAt,
    /** Distance along a ray to the glass, or -1 where it misses. */
    meet: (eye: d.v3f, ray: d.v3f) => {
      'use gpu';
      const o = eye - globeAt();
      const b = std.dot(o, ray);
      const c = std.dot(o, o) - RADIUS * RADIUS;
      const h = b * b - c;
      if (h < 0 || b > 0) return d.f32(-1);
      return -b - std.sqrt(h);
    },
    /** The planet's land bakes in the next `record`. */
    renew() {
      stale = true;
    },
    record(frame: Frame) {
      if (!stale) return;
      stale = false;
      const pass = frame.encoder.beginComputePass();
      bakePipeline.with(pass).dispatchWorkgroups(LAND / 8, LAND / 8);
      pass.end();
    },
  };
}

export type Globe = ReturnType<typeof createGlobe>;
