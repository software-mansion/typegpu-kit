import { tone } from '@typegpu/kit';
import { linearToSrgb } from '@typegpu/color';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { AirTables } from './air.ts';
import { HORIZON, ramp, riseOf, STRIPS, SWATCHES, turnOf } from './layout.ts';

// Everything the sheet takes from the sky, mixed once a frame: the exposure, the five colours,
// the picked colour, the strips, and the light on the paper and the ink that reads on it

const DEGREE = Math.PI / 180;
/** Samples along each strip. */
export const CELLS = 32;
/**
 * The colour given to what is left of the sun's last rim once its red has set, linear. Its red is
 * under the horizon by then, and its blue was scattered out on the way.
 */
export const GREEN = d.vec3f(0.011, 0.74, 0.15);
/** Inks: on the panel, the poster's top and its foot. */
export const INKS = 3;

export const Asked = d.struct({
  /** The sun and the dropper in the field, from 0 to 1. */
  sun: d.vec2f,
  dropper: d.vec2f,
  /** How far the exposure moves this frame, from 0 to 1. */
  adapt: d.f32,
  /** The same for the inks. */
  follow: d.f32,
  /** Swatches filled from beads: linear colour, and 1 when filled. */
  pins: d.arrayOf(d.vec4f, SWATCHES),
  /** The ranges the strips preview. */
  most: d.vec3f,
});

export const Mixed = d.struct({
  exposure: d.f32,
  sun: d.vec3f,
  paper: d.vec3f,
  shade: d.vec3f,
  panel: d.vec3f,
  inks: d.arrayOf(d.vec4f, INKS),
  palette: d.arrayOf(d.vec4f, SWATCHES),
});

const BESIDE = 3;
/** Where the five colours come from: compass from the sun and angle over the horizon, in degrees. */
const FROM = tgpu.const(d.arrayOf(d.vec2f, SWATCHES), [
  d.vec2f(60, 50),
  d.vec2f(180, 7),
  d.vec2f(24, 15),
  d.vec2f(7, 0),
  d.vec2f(30, 34),
]);

/**
 * Radiance as film shows it: each channel saturates by itself, so a hot red goes to gold, held back
 * halfway by the light's own hue, which keeps gold from going to lemon.
 */
export const develop = tgpu.fn(
  [d.vec3f, d.f32],
  d.vec3f,
)((light, exposure) => {
  'use gpu';
  const most = std.max(std.max(light.x, std.max(light.y, light.z)), 1e-9);
  const kept = (light / most) * (1 - std.exp(-most * exposure));
  const shown = std.mix(1 - std.exp(light * -exposure), kept, 0.5);
  return std.saturate(std.mix(d.vec3f(tone.luminance(shown)), shown, 1.2));
});

/**
 * The ink on `ground` after `last`: the nearest to its wish with a contrast of 4.8, or white or
 * black on a middle grey, where neither reaches it. It is light on grounds up to `bar`, and moves
 * by `soon`, but turns from dark to light at once, as it could not be read on the way. `w` is the
 * contrast it has to spare.
 */
const inkOn = (
  ground: d.v3f,
  dark: d.v3f,
  light: d.v3f,
  last: d.v4f,
  bar: number,
  soon: number,
) => {
  'use gpu';
  const level = tone.luminance(ground);
  const under = level + 0.05;
  const was = tone.luminance(last.xyz) > level;
  const is = level < bar + std.select(d.f32(-0.01), 0.01, was);
  const wish = std.select(dark, light, is);
  const end = std.select(d.vec3f(0.002), d.vec3f(1), is);
  const pace = std.select(d.f32(1), soon, was === is);
  for (let i = 0; i < 9; i++) {
    const ink = std.mix(wish, end, d.f32(i) / 8);
    const over = tone.luminance(ink) + 0.05;
    const contrast = std.max(over, under) / std.min(over, under);
    if (contrast >= 4.8) {
      return std.mix(last, d.vec4f(ink, ramp(5, 9, contrast)), pace);
    }
  }
  return std.mix(last, d.vec4f(end, 0), pace);
};

export function createMix(root: TgpuRoot, tables: AirTables) {
  const asked = root.createUniform(Asked);
  const mixing = root.createBuffer(Mixed).$usage('storage');
  const mixed = mixing.as('mutable');
  const cells = root.createBuffer(d.arrayOf(d.vec4f, STRIPS * CELLS)).$usage('storage');
  const strips = cells.as('mutable');

  /** The light at a point of the field, with its sea as a still mirror. */
  const lightAt = (at: d.v2f) => {
    'use gpu';
    const rise = riseOf(at.y);
    const away = turnOf(at.x) - turnOf(asked.$.sun.x);
    if (at.y > HORIZON) {
      return tables.sky(away, 0.04 - rise) * 0.5;
    }
    return tables.sky(away, rise);
  };

  const mixAll = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    let sum = d.f32(0);
    for (let i = 0; i < 48; i++) {
      const at = d.vec2f((d.f32(i % 8) + 0.5) / 8, ((std.floor(d.f32(i) / 8) + 0.5) / 6) * HORIZON);
      sum += std.log(tone.luminance(lightAt(at)) + 1e-6);
    }
    // The eye follows most of the way, so dusk is dim and not dark
    const key = std.mix(d.f32(0.5), 0.66, ramp(0.1, 0.45, riseOf(asked.$.sun.y)));
    const wanted = key * std.exp((sum / 48) * -0.9);
    const last = mixed.$.exposure;
    const exposure = std.select(std.mix(last, wanted, asked.$.adapt), wanted, last <= 0);
    mixed.$.exposure = exposure;

    const seen = tables.sunSeen();
    const hot = seen / std.max(std.max(seen.x, std.max(seen.y, seen.z)), 1e-6);
    // Brighter than anything the film holds, so it burns to white from its middle colour
    mixed.$.sun = 1 - std.exp((hot + d.vec3f(0, 0.02, 0.035)) * -11);

    for (let i = 0; i < SWATCHES; i++) {
      const from = FROM.$[i] * DEGREE;
      // One of them stays beside the sun
      const over = std.select(from.y, std.max(riseOf(asked.$.sun.y), 0.035), i === BESIDE);
      let light = tables.sky(from.x, over);
      if (i === 4) {
        // The sea takes the high sky and gives back a little of it
        light *= d.vec3f(0.13, 0.17, 0.2);
      }
      let color = develop(light, exposure);
      if (i === BESIDE) {
        // The glare of a high sun bleaches it
        color = std.mix(color, mixed.$.sun, 0.66 * ramp(0.02, 0.3, riseOf(asked.$.sun.y)));
      }
      const pin = asked.$.pins[i];
      mixed.$.palette[i] = d.vec4f(std.mix(color, pin.xyz, pin.w), 1);
    }

    const rise = riseOf(asked.$.sun.y);
    const up = std.smoothstep(-0.8 * DEGREE, 0.9 * DEGREE, rise);
    const beam = seen * (up * std.max(std.sin(rise), 0.2));
    const around =
      (tables.sky(d.f32(0.4), d.f32(0.35)) +
        tables.sky(d.f32(1.6), d.f32(0.6)) +
        tables.sky(d.f32(2.8), d.f32(0.35)) +
        tables.sky(d.f32(1.6), d.f32(1.4))) *
      (Math.PI / 4);
    const whole = beam + around;
    const tint = whole / tone.luminance(whole);
    const cool = around / tone.luminance(around);
    const angle = rise / DEGREE;
    const day = std.smoothstep(-1.2, 9, angle);
    const dusk = std.smoothstep(-4.4, -2.4, angle);
    const level = std.mix(std.mix(d.f32(0.011), 0.5, dusk), d.f32(0.84), day);
    const paper = std.min(
      std.mix(d.vec3f(1), tint, std.mix(0.45, 0.26, day)) * level,
      d.vec3f(0.96),
    );
    const share = std.clamp(tone.luminance(around) / tone.luminance(whole), 0.3, 1);
    mixed.$.paper = d.vec3f(paper);
    mixed.$.shade = std.mix(d.vec3f(1), cool, 0.35) * (level * std.mix(d.f32(1), share, 0.62 * up));
    const card = std.min(paper * std.mix(d.f32(1.75), 1.13, dusk), d.vec3f(0.98));
    mixed.$.panel = d.vec3f(card);

    const top = mixed.$.palette[0].xyz;
    const foot = mixed.$.palette[4].xyz;
    const bright = std.mix(mixed.$.palette[BESIDE].xyz, d.vec3f(1), 0.3);
    const soon = asked.$.follow;
    mixed.$.inks[0] = inkOn(card, card * 0.02, d.vec3f(0.8), mixed.$.inks[0], d.f32(0.18), soon);
    // The title is large enough to stay light on a paler sky, at 3 to 1
    mixed.$.inks[1] = inkOn(top, foot * 0.3, bright, mixed.$.inks[1], d.f32(0.28), soon);
    mixed.$.inks[2] = inkOn(foot, foot * 0.1, bright, mixed.$.inks[2], d.f32(0.18), soon);
  });

  const previewing = tgpu.computeFn({
    workgroupSize: [CELLS],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const t = (d.f32(gid.x) + 0.5) / CELLS;
    const now = tables.air.$;
    const at = asked.$.dropper;
    const away = turnOf(at.x) - turnOf(asked.$.sun.x);
    let dust = now.dust;
    let ozone = now.ozone;
    let height = now.height;
    if (gid.y === 0) {
      dust = t * t * asked.$.most.x;
    } else if (gid.y === 1) {
      ozone = t * asked.$.most.y;
    } else {
      height = t * t * asked.$.most.z;
    }
    const light = tables.preview(away, std.abs(riseOf(at.y)), dust, ozone, height);
    strips.$[gid.y * CELLS + gid.x] = d.vec4f(develop(light, mixed.$.exposure), 1);
  });

  const mixer = root.createComputePipeline({ compute: mixAll });
  const previewer = root.createComputePipeline({ compute: previewing });

  return {
    asked,
    buffer: mixing,
    mixed: mixing.as('readonly'),
    strips: cells.as('readonly'),
    record(pass: TgpuComputePass) {
      mixer.with(pass).dispatchWorkgroups(1);
      previewer.with(pass).dispatchWorkgroups(1, STRIPS);
    },
  };
}

export type Mix = ReturnType<typeof createMix>;

const two = (share: number) =>
  Math.round(Math.min(Math.max(share, 0), 1) * 255)
    .toString(16)
    .padStart(2, '0');

/** A linear colour as designers write it. */
export function hexOf(color: d.v3f) {
  const { x, y, z } = linearToSrgb(color);
  return `#${two(x)}${two(y)}${two(z)}`.toUpperCase();
}
