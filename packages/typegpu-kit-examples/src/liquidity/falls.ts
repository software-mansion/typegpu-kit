import { passes, pipelines, type Pass } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Ground } from './ground.ts';
import type { Skin } from './skin.ts';
import { AMBER, LAYER, type StageView, WIDTH } from './stage.ts';
import type { Water } from './water.ts';

const COLUMNS = 768;
const ROWS = 320;
/** Heights the falls span, from over the candles to under the screen. */
const HIGH = 5;
const LOW = -4.6;
const SPAN = HIGH - LOW;
const FORMAT = 'rgba16float';
const PULL = 15;
/** Speed a fall reaches, in world units a second. */
const FASTEST = 8.5;
const LIGHT = d.vec3f(0.62, 0.95, 1.0);

const Keys = d.struct({
  /** Top of the keys and the height of their ledge, and how far keys reach along the chart. */
  top: d.f32,
  start: d.f32,
  end: d.f32,
  dt: d.f32,
  /** Height the wall of water has fallen since the dam broke, or 0. */
  burst: d.f32,
});

const Rim = d.struct({
  /** Height the water leaves a column at, how much does, and how much of the rim there is wet. */
  crest: d.f32,
  out: d.f32,
  wet: d.f32,
});

const uvOf = (at: d.v2f) => {
  'use gpu';
  return d.vec2f(at.x / WIDTH + 0.5, (HIGH - at.y) / SPAN);
};

/**
 * What leaves the relief runs down the glass of the app. Each frame takes what the solver let over
 * the rim, column by column, and carries it down: it speeds up, thins, gathers into strands and
 * breaks on the keys.
 */
export function createFalls(
  root: TgpuRoot,
  stage: StageView,
  ground: Ground,
  water: Water,
  skin: Skin,
  behind: { readonly $: d.texture2d<d.F32> },
) {
  const { uniform } = stage;
  const keys = root.createUniform(Keys);
  const texture = () =>
    root.createTexture({ size: [COLUMNS, ROWS], format: FORMAT }).$usage('storage', 'sampled');
  const sheets = [texture(), texture()] as const;
  const now = sheets[0].createView(d.texture2d(d.f32));
  const next = sheets[1].createView(d.texture2d(d.f32));
  const nowOut = sheets[0].createView(d.textureStorage2d(FORMAT, 'write-only'));
  const nextOut = sheets[1].createView(d.textureStorage2d(FORMAT, 'write-only'));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const brims = root.createBuffer(d.arrayOf(Rim, COLUMNS)).$usage('storage');
  const rims = brims.as('readonly');
  const rimsOut = brims.as('mutable');
  const flux = water.flux.createView(d.texture2d(d.f32));

  /** Thickness, speed, foam and drift of the sheet at a point of the glass. */
  const sheetAt = (at: d.v2f) => {
    'use gpu';
    return std.textureSampleLevel(now.$, smooth.$, uvOf(at), 0);
  };

  /** What comes over the rim, from the solver's front row. */
  const brim = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const column = d.i32(((d.f32(gid.x) + 0.5) / COLUMNS) * ground.columns);
    const field = skin.load(d.vec2i(column, 0));
    // A sheet joins what comes through the gaps between candles
    let out = d.f32(0);
    let wet = d.f32(0);
    let level = field.x + field.y;
    for (let i = -4; i <= 4; i++) {
      const beside = std.clamp(column + i * 5, 0, ground.columns - 1);
      const other = skin.load(d.vec2i(beside, 0));
      const deep = std.step(0.02, other.y);
      out += std.textureLoad(flux.$, d.vec2i(beside, 0), 0).z / 9;
      wet += deep / 9;
      level = std.max(level, (other.x + other.y) * deep);
    }
    const rim = std.max(field.x, std.mix(uniform.$.support, 0, uniform.$.broken));
    rimsOut.$[gid.x] = Rim({ crest: std.max(level, rim), out, wet });
  });

  const run = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const dt = keys.$.dt;
    const top = keys.$.top;
    const start = keys.$.start;
    const end = keys.$.end;
    const uv = (d.vec2f(gid.xy) + 0.5) / d.vec2f(COLUMNS, ROWS);
    const at = d.vec2f((uv.x - 0.5) * WIDTH, HIGH - uv.y * SPAN);
    const here = std.textureLoad(now.$, d.vec2i(gid.xy), 0);
    const grain = ground.grainLevel(at * d.vec2f(0.3, 0.11), 1);

    // Strands pull the thinner sheet beside them in, and wander
    const wide = sheetAt(at + d.vec2f(0.09, 0)).x - sheetAt(at - d.vec2f(0.09, 0)).x;
    const close = sheetAt(at + d.vec2f(0.03, 0)).x - sheetAt(at - d.vec2f(0.03, 0)).x;
    const drift = std.clamp(wide * 7 - close * 9, -0.9, 0.9) + grain.y * 0.05;
    // The edge of a fall is as fast as what presses on it
    const pace = std.max(here.y, sheetAt(at + d.vec2f(0, 0.1)).y);
    const source = at + d.vec2f(-drift * dt, pace * dt);
    const before = sheetAt(source);

    // The keys stand out of the glass and break the fall
    const onKey = std.step(start, at.x) * std.step(at.x, end);
    const ledge = std.exp(-std.abs(at.y - top - 0.03) * 22) * onKey;
    const target = std.mix(FASTEST, 1.4, ledge) * std.saturate(0.3 + before.x * 22);
    const speed = std.min(before.y + PULL * dt, std.max(target, before.y - 40 * dt));
    const thinned = before.x * std.clamp((before.y + 0.6) / (speed + 0.6), 0.9, 1.06);
    let thick = std.max(thinned - (0.0035 + before.x * 0.35) * dt, 0);
    let foam = before.z * std.exp(-dt * 1.1) + ledge * before.x * dt * 90;
    foam += std.saturate(speed * 0.22 - 0.5) * std.abs(close) * dt * 60;

    const over = rims.$[gid.x];
    const crest = over.crest;
    const out = over.out;
    let fresh = speed;
    const burst = keys.$.burst;
    const front = crest - burst * (0.75 + 0.35 * grain.x + 0.25 * grain.w);
    if (burst > 0 && at.y <= crest + 0.02 && at.y > front && over.wet > 0.5) {
      // The whole lake comes at once
      thick = std.max(thick, 0.2 + grain.x * 0.36);
      fresh = std.max(speed, FASTEST * 0.7);
      foam = std.max(foam, 0.3 + grain.x * 0.75);
    } else if (at.y <= crest + 0.02 && at.y >= crest - 0.16 && out > 0.0004) {
      const started = 0.9 + std.min(out, 3) * 0.6;
      thick = std.max(thick, std.min(out / started, 0.5) * (0.8 + grain.x * 0.9));
      fresh = started;
      foam = std.max(foam, std.saturate(out * 0.35 - 0.2) * 0.6);
    } else if (at.y > crest + 0.03) {
      thick = d.f32(0);
      foam = d.f32(0);
    }
    if (thick < 0.0004) {
      thick = d.f32(0);
      fresh = d.f32(0.2);
    }
    std.textureStore(nextOut.$, gid.xy, d.vec4f(thick, fresh, std.saturate(foam), drift));
  });

  const settle = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const at = d.vec2i(gid.xy);
    const last = d.vec2i(COLUMNS - 1, ROWS - 1);
    const here = std.textureLoad(next.$, at, 0);
    const beside =
      std.textureLoad(next.$, std.min(at + d.vec2i(1, 0), last), 0) +
      std.textureLoad(next.$, std.max(at - d.vec2i(1, 0), d.vec2i()), 0);
    std.textureStore(nowOut.$, gid.xy, std.mix(here, beside / 2, 0.16));
  });
  const brimming = root.createComputePipeline({ compute: brim });
  const running = root.createComputePipeline({ compute: run });
  const settling = root.createComputePipeline({ compute: settle });

  /** The sheet in front of the app: it bends what is behind it and catches the light. */
  const drawing = passes.drawing({
    ...passes.fullScreen,
    label: 'falls',
    only: 'color',
    depthStencil: LAYER,
    blend: pipelines.blend.over,
    pixelOf: ({ uv }) => {
      'use gpu';
      const size = uniform.$.size;
      const origin = uniform.$.origin;
      const scale = uniform.$.scale;
      const pixelRatio = uniform.$.pixelRatio;
      const time = uniform.$.time;
      const spot = uv * size;
      const at = (spot - origin) * d.vec2f(scale, -scale);
      let sheet = sheetAt(at);
      // Where it runs thin it parts into rivulets
      const thread = ground.grainAt(d.vec2f(at.x * 0.42 + 0.2, at.y * 0.045 + time * 0.09));
      const parted = std.smoothstep(0.16, -0.12, thread.x) * 0.03;
      sheet = d.vec4f(std.max(sheet.x - parted, 0), sheet.yzw);
      const grain = ground.grainAt(d.vec2f(at.x * 0.95, at.y * 0.24 + time * 0.55));
      const fine = ground.grainAt(d.vec2f(at.x * 2.3, at.y * 0.42 + time * 1.15));
      if (sheet.x < 0.0008) {
        return d.vec4f();
      }
      const e = 0.022;
      const slope =
        d.vec2f(
          sheetAt(at + d.vec2f(e, 0)).x - sheetAt(at - d.vec2f(e, 0)).x,
          sheetAt(at + d.vec2f(0, e)).x - sheetAt(at - d.vec2f(0, e)).x,
        ) /
        (2 * e);
      const strong = std.saturate(sheet.x * 9);
      const streaks =
        d.vec2f(grain.y, grain.z * 0.3) * 0.085 + d.vec2f(fine.y, fine.z * 0.3) * 0.03;
      const bank = std.smoothstep(0.05, 0.0, sheet.x);
      const tilt = slope * 1.5 + streaks * (0.25 + strong) + d.vec2f(thread.y * 0.16 * bank, 0);
      const n = std.normalize(d.vec3f(tilt * -1, 1));
      const edge = std.smoothstep(0.0008, 0.004, sheet.x);

      // Moonlight from behind lights the sheet; a lamp in front catches its bulges
      const lamp = std.normalize(d.vec3f(-0.35, 0.75, 0.6));
      const glint = std.saturate(std.dot(n, std.normalize(lamp + d.vec3f(0, 0, 1))));
      const deep = 1 - std.exp(-sheet.x * 7);
      let body = std.mix(d.vec3f(0.02, 0.5, 0.56), d.vec3f(0.01, 0.2, 0.34), deep);
      body *= 0.75 + n.y * 0.9 + grain.x * 0.5;
      const lace = std.smoothstep(
        0.1,
        0.62,
        sheet.z * 1.05 + strong * 0.12 + grain.x * 0.6 - fine.w * 1.1 - 0.1,
      );
      const white = std.saturate(lace * (0.25 + strong));
      const light = LIGHT * (glint ** 60 * 2.4 + glint ** 9 * 0.1 + (1 - n.z) * 1.1);

      let colour = d.vec3f(body);
      let alpha = std.saturate(0.05 + deep * 0.8);
      if (at.y < 0) {
        const bent = spot - d.vec2f(tilt.x, -tilt.y) * (17 / scale / 80);
        const under = std.textureLoad(
          behind.$,
          d.vec2i(std.clamp(bent, d.vec2f(), size - 1) * pixelRatio),
          0,
        );
        const kept = std.exp(d.vec3f(-7, -1.6, -1.2) * sheet.x * 2.2);
        colour =
          under.xyz * kept * (1.05 + std.max(-tilt.y, 0) * 0.8) +
          body * (1 - std.exp(-sheet.x * 4)) * 0.7;
        alpha = d.f32(1);
      }
      colour = std.mix(colour, d.vec3f(0.78, 0.94, 1.0) * (0.72 + fine.x * 0.5), white);
      alpha = std.max(alpha, white);
      colour += light;
      colour +=
        AMBER * std.exp(-std.abs(at.y - uniform.$.support) * 10) * 0.12 * (1 - uniform.$.broken);
      return d.vec4f(colour * alpha * edge, alpha * edge);
    },
  });

  return {
    drawing: drawing as (pass: Pass) => ReturnType<typeof drawing>,
    sheetAt,
    fit() {
      const { buy, sell, origin, scale } = stage.layout;
      keys.patch({
        top: (origin[1] - buy[1]) * scale,
        start: (buy[0] - origin[0]) * scale,
        end: (sell[0] + sell[2] - origin[0]) * scale,
      });
    },
    /** `burst` is how far a wall of water has fallen since the dam broke, or 0. */
    record(pass: TgpuComputePass, dt: number, burst: number) {
      keys.patch({ dt: Math.min(dt, 1 / 20), burst });
      brimming.with(pass).dispatchWorkgroups(COLUMNS / 64);
      running.with(pass).dispatchWorkgroups(COLUMNS / 8, ROWS / 8);
      settling.with(pass).dispatchWorkgroups(COLUMNS / 8, ROWS / 8);
    },
  };
}

export type Falls = ReturnType<typeof createFalls>;
