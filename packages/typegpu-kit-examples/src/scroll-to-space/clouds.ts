import { d, std, type TgpuRoot } from 'typegpu';
import type { Air } from './air.ts';
import { GROUND, horizonOf } from './medium.ts';
import type { Weather } from './weather.ts';

/** Metres to the base and the top of the clouds. */
export const BASE = 1500;
const CEILING = 2750;
/** Metres a ray is marched for, over which it gives way to the flat map of the clouds. */
const NEAR = 16_000;
const FAR = 34_000;
/** Strides through clear air and through cloud, at least in metres and as shares of the distance. */
const STEPS = 96;
const STRIDE = { least: 90, share: 0.055 };
const CLOSE = { least: 26, share: 0.013 };
/** Close steps through clear air before the march strides again. */
const PATIENT = 5;
const LIGHT_STEPS = 5;
const EXTINCTION = 0.022;
/** Radius and offset of the cloud that the page goes through. */
const OURS = 1100;

/** The clouds' radiance over their transmittance. */
const Veil = d.struct({ light: d.vec3f, through: d.f32 });

const lobe = (cosine: number, g: number) => {
  'use gpu';
  const base = 1 + g * g - 2 * g * cosine;
  return (1 - g * g) / (4 * Math.PI * base * std.sqrt(base));
};

/** Kilometres to a shell `height` metres up, near and far, or -1 for both when missed. */
const crossing = (h: number, mu: number, shell: number) => {
  'use gpu';
  const s = shell / 1000;
  const b = (GROUND + h) * mu;
  const disc = b * b - (h - s) * (2 * GROUND + h + s);
  if (disc < 0) {
    return d.vec2f(-1);
  }
  const root = std.sqrt(disc);
  return d.vec2f(-b - root, -b + root);
};

/** A deck of cumulus over the whole planet: marched near the eye, and a lit map from far away. */
export function createClouds(root: TgpuRoot, air: Air, weather: Weather) {
  const wind = root.createUniform(d.vec2f);

  /** How cloudy the weather is over a point of the ground, by systems as wide as countries. */
  const systemsAt = (metres: d.v2f, footprint: number) => {
    'use gpu';
    const broad = weather.at(metres + d.vec2f(3.1e5, 1.7e5), d.f32(9.3e5), footprint);
    const bend = (broad.xw - 0.5) * 9e5;
    const world = weather.at(metres + bend + d.vec2f(1.3e6, 0), d.f32(7.7e6), footprint);
    const home = std.exp(-std.length(metres) / 1.6e5);
    return std.mix((world.x - 0.5) * 2.6 + (broad.x - 0.5) * 1.5 - 0.06, 0.02, home);
  };

  /** How much of the sky is cloud there, by cells that drift on the wind. */
  const coverAt = (metres: d.v2f, footprint: number, systems: number) => {
    'use gpu';
    const blown = metres + wind.$;
    const cells = weather.at(blown, d.f32(41_000), footprint);
    const small = weather.at(blown, d.f32(9700), footprint);
    const shape = cells.y * 0.62 + small.y * 0.3 + (cells.x - 0.5) * 0.5;
    const ours = std.exp(-std.dot(metres, metres) / (OURS * OURS)) * 0.75;
    // A far pixel holds many clouds, so its edges are soft
    const steep = std.mix(2.6, 1.5, std.smoothstep(150, 1500, footprint));
    return std.saturate((shape - 0.46 + systems + ours) * steep);
  };

  /** Cloud at a point that a ray meets after `t` metres, cut finer near the eye. */
  const thickness = (
    metres: d.v2f,
    height: number,
    footprint: number,
    systems: number,
    t: number,
  ) => {
    'use gpu';
    const share = (height - BASE) / (CEILING - BASE);
    if (share <= 0 || share >= 1) {
      return d.f32(0);
    }
    const cover = coverAt(metres, footprint, systems);
    if (cover <= 0.01) {
      return d.f32(0);
    }
    // Flat below and heaped above, taller where there is more of it
    const top = 0.25 + 0.75 * cover;
    const body = std.smoothstep(0, 0.09, share) * std.smoothstep(top, top * 0.35, share);
    let dense = cover * body;
    const point = d.vec3f(metres.x + wind.$.x, height, metres.y + wind.$.y);
    const puffs = weather.solid(point / 2300);
    dense = dense - (1 - puffs.x) * 0.55;
    if (t < 9000 && dense > 0) {
      const wisps = weather.solid(point / 520);
      dense -= (1 - wisps.y) * 0.2 * (1 - std.saturate(dense * 1.6));
      // Within a cloud the eye sees it torn
      if (t < 1500) {
        const torn = std.smoothstep(0.5, 0.64, weather.solid(point / d.vec3f(2600, 1100, 2600)).z);
        dense *= std.mix(1, 0.03 + torn, std.smoothstep(1500, 300, t));
      }
    }
    return std.saturate(dense * 2.4);
  };

  /** Sunlight and skylight on the deck as a sheet, for a pixel of `footprint` metres. */
  const sheet = (direction: d.v3f, t: number, pixel: number) => {
    'use gpu';
    const flat = std.max(std.length(direction.xz), 1e-6);
    const angle = std.asin(std.saturate((t * flat) / GROUND));
    const bearing = direction.xz / flat;
    const metres = bearing * (angle * GROUND * 1000);
    const up = d.vec3f(bearing * std.sin(angle), std.cos(angle)).xzy;
    const slant = std.max(std.abs(std.dot(direction, up)), 0.02);
    const footprint = (t * 1000 * pixel) / std.sqrt(slant);
    const systems = systemsAt(metres, footprint);
    const cover = coverAt(metres, footprint, systems);
    // Heaps shade each other away from the sun
    const sun = air.sun();
    const reach = std.max(footprint * 2, 700);
    const beside = coverAt(metres + sun.xz * reach, footprint, systems);
    const relief = std.saturate(1 + (cover - beside) * 0.9);
    // From far away it is the tallest clouds that show, in light that crossed less air
    const far = std.smoothstep(60, 700, footprint);
    const light = air.lightAt(std.mix(d.f32(CEILING / 1000), 11, far));
    const heaps = weather.at(metres + wind.$, d.f32(1.9e5), footprint);
    const facing = std.saturate(std.dot(up, sun));
    const soft = std.smoothstep(-0.03, 0.12, std.dot(up, sun));
    const color =
      light.sun * ((0.2 + 0.8 * facing) * soft * relief * (std.mix(0.62, 1.5, far) / Math.PI)) +
      light.up * std.mix(0.75, 1.1, far);
    const share =
      std.smoothstep(0.02, 0.75, cover) *
      std.min(std.mix(1, 0.35 + 1.1 * heaps.x * heaps.y, far * 0.8), 1);
    // Seen from the side a broken deck closes up
    const alpha = 1 - std.pow(1 - share * 0.94, 1 + 0.16 / slant);
    return Veil({
      light: color * (alpha * std.mix(1, 0.6 + 0.8 * heaps.w, far)),
      through: 1 - alpha,
    });
  };

  return {
    /** Blows the clouds along for `time` seconds. */
    drift(time: number) {
      wind.write(d.vec2f(time * -26, time * 9));
    },
    /** The clouds along a ray from the eye. `offset` from 0 to 1 staggers the steps. */
    march: (ray: d.v3f, pixel: number, offset: number) => {
      'use gpu';
      const h = air.eye();
      // Under the deck the rays just below the horizon repeat it, for a smooth edge when scaled up
      const lowest = std.select(d.f32(-1), horizonOf(h) + 1e-4, h * 1000 < BASE);
      const direction = d.vec3f(ray.x, std.max(ray.y, lowest), ray.z);
      const mu = direction.y;
      const low = crossing(h, mu, d.f32(BASE));
      const high = crossing(h, mu, d.f32(CEILING));
      let start = d.f32(0);
      let end = d.f32(-1);
      if (h * 1000 < BASE) {
        if (ray.y > -0.02) {
          start = low.y;
          end = high.y;
        }
      } else if (h * 1000 > CEILING) {
        if (high.x > 0) {
          start = high.x;
          end = std.select(high.y, low.x, low.x > 0);
        }
      } else {
        end = std.select(high.y, low.x, low.x > 0);
      }
      if (end <= start) {
        return Veil({ light: d.vec3f(), through: 1 });
      }

      const flatShare = std.smoothstep(NEAR / 1000, FAR / 1000, start);
      let far = Veil({ light: d.vec3f(), through: 1 });
      if (flatShare > 0) {
        const middle = std.select(low.y, high.x, h * 1000 > CEILING);
        const flat = sheet(direction, middle, pixel);
        const haze = air.between(direction, middle);
        far = Veil({
          light: flat.light * haze.kept + haze.added * (1 - flat.through),
          through: flat.through,
        });
        if (flatShare >= 1) {
          return far;
        }
      }

      const sun = air.sun();
      const cosine = std.dot(direction, sun);
      const forward = lobe(cosine, d.f32(0.62)) * 0.65 + lobe(cosine, d.f32(-0.15)) * 0.35;
      const wide = lobe(cosine, d.f32(0.2));
      const above = air.lightAt(d.f32(CEILING / 1000));
      const last = std.min(end, FAR / 1000) * 1000;
      const systems = systemsAt(direction.xz * ((start + last / 1000) * 500), d.f32(1000));
      let through = d.f32(1);
      let light = d.vec3f();
      let depth = d.f32(0);
      let weight = d.f32(0);
      let t = start * 1000;
      let step = std.max(d.f32(STRIDE.least), t * STRIDE.share);
      let close = d.i32(0);
      t += step * offset;
      for (let i = 0; i < STEPS; i++) {
        if (t > last || through < 0.02) {
          break;
        }
        const fall = (t * t * (1 - mu * mu)) / (2 * GROUND * 1000);
        const height = h * 1000 + mu * t + fall;
        const metres = direction.xz * t;
        const footprint = t * pixel * 2;
        const dense = thickness(metres, height, footprint, systems, t);
        if (dense > 0.005 && close === 0) {
          // Goes back to where the cloud may begin, and looks closer
          t = std.max(t - step * 0.85, start * 1000);
          close = PATIENT;
          step = std.max(d.f32(CLOSE.least), t * CLOSE.share);
          t += step * offset;
          continue;
        }
        if (dense > 0.005) {
          close = PATIENT;
          let shade = d.f32(0);
          let reach = d.f32(38);
          let gone = d.f32(0);
          for (let k = 0; k < LIGHT_STEPS; k++) {
            gone += reach;
            shade +=
              thickness(
                metres + sun.xz * gone,
                height + sun.y * gone,
                footprint,
                systems,
                d.f32(FAR),
              ) * reach;
            reach *= 1.85;
          }
          const optical = shade * EXTINCTION;
          const share = (height - BASE) / (CEILING - BASE);
          const direct =
            std.exp(-optical) * forward +
            std.exp(-optical * 0.22) * 0.62 * wide +
            std.exp(-optical * 0.03) * 0.16 * wide;
          const powder = 1 - 0.55 * std.exp(-dense * 5);
          const ambient = std.mix(
            above.down * 0.7 + above.side * 0.3,
            above.up * 1.15,
            0.2 + 0.8 * std.saturate(share),
          );
          const source = above.sun * (direct * powder * 1.9) + ambient * (0.95 + 0.25 * share);
          const kept = std.exp(-dense * EXTINCTION * step);
          light += source * (through * (1 - kept));
          depth += t * through * (1 - kept);
          weight += through * (1 - kept);
          through *= kept;
        }
        if (dense <= 0.005 && close > 0) {
          close -= 1;
        }
        t += step;
        if (close > 0) {
          step = std.max(d.f32(CLOSE.least), t * CLOSE.share);
        } else {
          step = std.max(d.f32(STRIDE.least), t * STRIDE.share);
        }
      }
      // What the last step left over would show the sun and the horizon through thick cloud
      through = std.max(through - 0.02, 0) / 0.98;
      const shown = 1 - through;
      if (shown > 0.001) {
        const middle = depth / std.max(weight, 1e-4) / 1000;
        const haze = air.between(direction, middle);
        const hazed = light * haze.kept + haze.added * (1 - through);
        // The table of the sky is too coarse to tell what little air lies before a near cloud
        light = std.mix(light, hazed, std.smoothstep(0.2, 1.4, middle));
      }
      // The camera opens up in the dim inside of a cloud
      const eye = h * 1000;
      const inside =
        std.smoothstep(BASE - 60, BASE + 160, eye) *
        std.smoothstep(CEILING + 40, CEILING - 220, eye);
      light *= 1 + 1.1 * inside;
      return Veil({
        light: std.mix(light, far.light, flatShare),
        through: std.mix(through, far.through, flatShare),
      });
    },
  };
}
