import { cameras, passes, pipelines } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Air } from './air.ts';
import { ITEMS, type Items } from './props.ts';
import type { Weather } from './weather.ts';

/** Seconds that the milk takes over the page, and when it hides all of it. */
export const WAVE = 1.4;
export const COVERED = 0.37;

const Wind = d.struct({
  time: d.f32,
  /** How hot the fall is, 0 to 1. */
  heat: d.f32,
  /** How much a burnt cookie smokes, 0 to 1. */
  smoke: d.f32,
  /** Screens a second that the page falls, up as positive. */
  speed: d.f32,
  aspect: d.f32,
  /** Seconds since the milk began to cover the page, below 0 before. */
  milk: d.f32,
  /** Where the glass stands across the picture, in heights of it from the middle. */
  glass: d.f32,
});
const Spot = d.struct({ position: d.vec4f, local: d.vec2f });

/** What the fall does to the air: glowing gas round the cookie, streaks, and milk over it all. */
export function createFire(root: TgpuRoot, air: Air, items: Items, weather: Weather) {
  const wind = root.createUniform(Wind);
  const values = { time: 0, heat: 0, smoke: 0, speed: 0, aspect: 1, milk: -1, glass: 0 };
  let first = true;

  const plasma = passes.drawing({
    label: 'fire and smoke',
    Vertex: Spot,
    primitive: { topology: 'triangle-strip' },
    blend: pipelines.blend.over,
    draw(pass) {
      if (first || values.heat + values.smoke > 0.01) pass.draw(4);
    },
    at: (vertex) => {
      'use gpu';
      const item = items.uniform.$[ITEMS.cookie];
      const local =
        d.vec2f(d.f32(vertex & 1) * 2 - 1, d.f32(vertex >>> 1)) * d.vec2f(3.4, 13) -
        d.vec2f(0, 3.4);
      const world = item.position + d.vec3f(local * item.scale, 0);
      return Spot({ position: cameras.toClip(world), local });
    },
    pixelOf: ({ local }) => {
      'use gpu';
      const heat = wind.$.heat;
      const time = wind.$.time;
      // Gas flows round the front and closes behind into a tail
      const up = local.y;
      const flow = weather.at(d.vec2f(local.x * 0.9, up * 0.34 - time * 3.1), d.f32(9), d.f32(0)).x;
      const fine = weather.at(
        d.vec2f(local.x * 2.4 + 3, up * 0.5 - time * 5.3),
        d.f32(9),
        d.f32(0),
      ).w;
      const bent = local.x + (flow - 0.5) * 0.55 * std.saturate(up * 0.4 + 0.3);
      const front = std.length(d.vec2f(bent, up * std.select(d.f32(1), d.f32(0.8), up < 0)));
      const shock = std.exp(-std.abs(front - 1.17) * 5.5) * std.smoothstep(0.7, -0.9, up);
      const halo = std.exp(-std.max(front - 1, 0) * 1.9) * 0.4;
      const wide = std.mix(1.16, 0.12, std.saturate((up - 0.2) / 8.2));
      const inside = std.exp(-std.pow(std.abs(bent) / wide, 2) * 1.7);
      const streaks = std.smoothstep(0.3, 0.75, fine * 0.65 + flow * 0.42);
      const body =
        inside * streaks * std.smoothstep(-0.4, 0.8, up) * std.exp(-std.max(up, 0) * 0.27) * 1.7;
      const edge =
        std.smoothstep(3.4, 2.2, std.abs(local.x)) *
        std.smoothstep(9.6, 6.5, up) *
        std.smoothstep(-3.4, -1.9, up);
      const fire = (shock * 1.7 + halo + body) * heat * edge;
      const hot = std.saturate(fire * 0.55);
      const color = std.mix(d.vec3f(1, 0.16, 0.03), d.vec3f(1, 0.72, 0.42), hot);
      // What the flames leave behind once the air is thick
      const puffs = std.smoothstep(0.38, 0.72, flow * 0.75 + fine * 0.3);
      const trail =
        std.exp(-std.pow(std.abs(bent) / std.mix(0.5, 1.5, std.saturate(up / 7)), 2) * 1.6) *
        std.smoothstep(0, 1.2, up) *
        std.smoothstep(9.4, 3, up);
      const smoke = wind.$.smoke * puffs * trail * 0.8;
      const light = air.lightAt(items.uniform.$[ITEMS.cookie].height);
      const lit = light.side + light.sun * 0.08;
      const pale = std.mix(lit, d.vec3f(std.dot(lit, d.vec3f(0.3, 0.6, 0.1))), 0.7);
      const grey = pale * (air.exposure() * std.mix(0.3, 0.8, flow));
      // Fire adds its light, and smoke covers what is behind it
      return d.vec4f(grey * smoke + color * (fire * 1.35), smoke);
    },
  });

  /** Air that rushes past, glowing where it is hot. */
  const streaks = passes.drawing({
    ...passes.fullScreen,
    label: 'streaks',
    blend: pipelines.blend.add,
    draw(pass) {
      if (first || Math.abs(values.speed) > 1.2) pass.draw(3);
    },
    pixelOf: ({ uv }) => {
      'use gpu';
      const speed = std.abs(wind.$.speed);
      const x = (uv.x - 0.5) * wind.$.aspect;
      let light = d.f32(0);
      for (let k = 0; k < 2; k++) {
        const lane = std.floor(x * (46 + d.f32(k) * 34));
        const across = std.fract(x * (46 + d.f32(k) * 34)) - 0.5;
        randf.seed2(d.vec2f(lane, d.f32(k) + 0.5));
        randf.sample();
        const pace = 0.55 + randf.sample() * 0.6;
        const run =
          uv.y * 0.42 + wind.$.time * std.sign(wind.$.speed) * -pace * 2.1 + randf.sample() * 9;
        const cell = std.floor(run);
        const along = std.fract(run);
        randf.seed3(d.vec3f(lane, cell, d.f32(k)));
        randf.sample();
        const shown = std.step(0.8, randf.sample());
        const tail = std.smoothstep(0, 0.1, along) * std.smoothstep(0.5, 0.1, along);
        light += shown * tail * std.exp(-across * across * std.mix(9, 40, randf.sample())) * 0.8;
      }
      const side = std.smoothstep(0.1, 0.75, std.abs(x) / (wind.$.aspect * 0.5));
      const heat = wind.$.heat;
      const rim = std.pow(std.abs(uv.x - 0.5) * 2, 5) * 0.35;
      const color = std.mix(
        d.vec3f(0.5, 0.62, 0.8),
        d.vec3f(1.3, 0.4, 0.1),
        std.saturate(heat * 1.6),
      );
      const seen =
        color * (light * (0.25 + 0.75 * side) * std.saturate((speed - 1.2) * 0.16) * (0.35 + heat));
      return d.vec4f(seen + d.vec3f(1, 0.24, 0.05) * (rim * heat * heat * 0.8), 0);
    },
  });

  /** A wave of milk that covers the page from below and runs off it again. */
  const wave = passes.drawing({
    ...passes.fullScreen,
    label: 'milk over the page',
    blend: pipelines.blend.over,
    draw(pass) {
      if (first || (values.milk >= 0 && values.milk < WAVE)) pass.draw(3);
    },
    pixelOf: ({ uv }) => {
      'use gpu';
      const t = wind.$.milk;
      const x = (uv.x - 0.5) * wind.$.aspect;
      const lobes =
        0.2 * std.sin(x * 2.9 + 0.6 + t) +
        0.13 * std.sin(x * 6.3 + 2.1 - t * 2) +
        0.05 * std.sin(x * 13 + t * 5);
      const drips =
        0.17 * std.sin(x * 4.1 + 1.3) + 0.12 * std.sin(x * 9.7 + 0.4) + 0.05 * std.sin(x * 17 + 2);
      // The top edge flies up and overshoots; then the bottom edge follows it out, or drips hang
      const rise = 1 - std.pow(std.saturate(t / 0.34), 0.6) * 1.75;
      // It wells up over the glass first
      const spread =
        std.min(std.length(d.vec2f(x - wind.$.glass, 0.12)) * 1.2, 1) * std.saturate(1 - t * 2.9);
      const top = rise + spread + lobes * std.saturate(1.4 - t * 2) + 0.05 * std.sin(x * 9 + t * 7);
      const gone = std.max(t - 0.5, 0);
      const fall = gone * gone * 3.6;
      const hem = -0.3 + fall * (1 + drips) + drips * 0.8 * std.saturate(gone * 3);
      const above = uv.y - std.max(top, hem);
      const soft = std.max(std.fwidth(above), 0.0015);
      const share = std.saturate(above / soft + 0.5) * std.step(0, t);
      // Rounded at its edge, where it shines
      const round = std.saturate(above * 11);
      const slope = 1 - std.sqrt(1 - (1 - round) * (1 - round));
      const shine = std.smoothstep(0.32, 0.4, round) * std.smoothstep(0.56, 0.46, round);
      // Folds run down it, as they do in paint
      const bend = x * 5.2 + 0.9 * std.sin(uv.y * 3.1 + t * 5 + x * 2);
      const fold = std.sin(bend) * 0.5 + 0.3 * std.sin(bend * 2.3 + uv.y * 2 - t * 4);
      const color =
        std.mix(
          d.vec3f(0.95, 0.93, 0.88),
          d.vec3f(0.5, 0.55, 0.66),
          std.saturate(slope * 0.6 + 0.24 - fold * 0.36),
        ) +
        shine * 0.35;
      return d.vec4f(color * share, share);
    },
  });

  return {
    plasma,
    streaks,
    wave,
    values,
    write() {
      wind.write(values);
    },
    drawn() {
      first = false;
    },
  };
}
