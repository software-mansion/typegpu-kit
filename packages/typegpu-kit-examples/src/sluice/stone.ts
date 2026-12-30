// The slab: a page carved into one block of sandstone. A bake turns the plan and the written
// labels into heights, slopes, occlusion and masks, and into the bed the water runs over

import { mipmaps, passes, targets, text, type Font } from '@typegpu/kit';
import { randf, perlin2d } from '@typegpu/noise';
import * as sdf from '@typegpu/sdf';
import { d, std, tgpu, type TgpuCommandEncoder, type TgpuRoot } from 'typegpu';
import {
  Channel,
  CHANNELS,
  DROP,
  MOST,
  Page,
  ROWS,
  TILT,
  TOP,
  Trough,
  TROUGHS,
  type Plan,
} from './layout.ts';
import { symbolOf } from './symbols.ts';

/** Texels of the baked stone per simulation cell, along each side. */
const FINE = 3;
const SHEET = { width: MOST.columns * FINE, height: MOST.rows * FINE };
/** Height of a trench wall seen from above, in texels. */
const WALL = 3.5;
/** Rounding of the slab's corners. */
export const CORNER = 0.42;
/** Depth of the title's letters and of the labels'. */
const DEEP = 0.22;
const SHALLOW = 0.225;
const LETTERS = 32;

export const gridKernel = tgpu.computeFn({
  workgroupSize: [8, 8],
  in: { gid: d.builtin.globalInvocationId },
});

/** Distance to the slab's outline seen from above, below 0 inside. */
export const outlineOf = (p: d.v2f, size: d.v2f) => {
  'use gpu';
  return sdf.sdRoundedBox2d(p - size / 2, size / 2, CORNER);
};

/** Distance to the nearest crack of dry ground at `p`, in cells of the crack pattern. */
const crackAt = (p: d.v2f) => {
  'use gpu';
  const home = std.floor(p);
  let first = d.f32(8);
  let second = d.f32(8);
  for (let y = -1; y <= 1; y++) {
    for (let x = -1; x <= 1; x++) {
      const cell = home + d.vec2f(d.f32(x), d.f32(y));
      randf.seed2(cell + 71.3);
      const away = std.distance(p, cell + d.vec2f(randf.sample(), randf.sample()));
      second = std.min(second, std.max(first, away));
      first = std.min(first, away);
    }
  }
  return second - first;
};

export function createStone(root: TgpuRoot, font: Font) {
  const page = root.createUniform(Page);
  /** Texels per page unit. */
  const texels = () => {
    'use gpu';
    return page.$.cells * FINE;
  };
  const channels = root.createReadonly(d.arrayOf(Channel, CHANNELS));
  const troughs = root.createReadonly(d.arrayOf(Trough, TROUGHS));

  // Labels, as distance to their edges: cut ones in red, raised ones in green
  const ink = targets.create(root, SHEET, { page: { format: 'rgba8unorm', sampled: true } });
  const labels = text.create(root, font, {
    capacity: 12,
    length: LETTERS,
    place: text.screen,
    shade: (fragment) => {
      'use gpu';
      const inside = std.saturate(0.5 + fragment.distance / (2 * WALL));
      return fragment.color * inside;
    },
    blend: {
      color: { operation: 'max', srcFactor: 'one', dstFactor: 'one' },
      alpha: { operation: 'max', srcFactor: 'one', dstFactor: 'one' },
    },
  });
  const written = ink.page.output.createView();
  const writing = passes.create(root, { color: ink.page });
  writing.add(labels.drawing);

  const heights = root.createMutable(d.arrayOf(d.f32, MOST.cells * FINE * FINE));
  /** Per cell, the height the water runs over, the one that shows, and whether it is uncut stone. */
  const rock = root.createMutable(d.arrayOf(d.vec3f, MOST.cells));

  const FULL = [SHEET.width, SHEET.height] as const;
  const formed = root
    .createTexture({ size: FULL, format: 'rgba16float', mipLevelCount: 4 })
    .$usage('storage', 'sampled');
  const marked = root
    .createTexture({ size: FULL, format: 'rgba8unorm', mipLevelCount: 4 })
    .$usage('storage', 'sampled');
  /** Slopes in x and y, the share of sky seen, and the height. */
  const form = {
    writing: formed.createView(d.textureStorage2d('rgba16float'), { mipLevelCount: 1 }),
    reading: formed.createView(d.texture2d(d.f32)),
  };
  /** The icon tiles, their symbols, what is cut into the stone, and cracks. */
  const marks = {
    writing: marked.createView(d.textureStorage2d('rgba8unorm'), { mipLevelCount: 1 }),
    reading: marked.createView(d.texture2d(d.f32)),
  };
  const levels = [formed, marked].map((output) =>
    mipmaps.create(root, { output }, { combine: mipmaps.mean }),
  );
  const smooth = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
  });

  const inkAt = (at: d.v2u) => {
    'use gpu';
    return std.textureLoad(written.$, d.vec2i(at), 0);
  };

  /** Height of the bare terraces: a step down at each row, rounded off at the slab's rim. */
  const terrace = (p: d.v2f) => {
    'use gpu';
    const wander = perlin2d.sample(p * 0.9 + 3.7) * 0.05;
    let height = d.f32(TOP);
    for (let k = 0; k < ROWS; k++) {
      const lip = page.$.header + d.f32(k) * page.$.row + wander;
      height -= (DROP - TILT) * std.smoothstep(lip - 0.045, lip + 0.045, p.y);
      height -= TILT * std.saturate((p.y - lip) / page.$.row);
    }
    const rim = 1 - std.saturate(-outlineOf(p, page.$.size) / 0.11);
    return height - 0.075 * rim * rim;
  };

  /** Row under a height across the page, from 0, also for the header above them. */
  const rowAt = (y: number) => {
    'use gpu';
    return std.clamp(std.floor((y - page.$.header) / page.$.row), 0, ROWS - 1);
  };

  /** Distance to the box of the nearest words in the row of `p`, or of the title. */
  const wordsAway = (p: d.v2f) => {
    'use gpu';
    const row = d.i32(std.floor((p.y - page.$.header) / page.$.row));
    const box = page.$.words[std.clamp(row + 1, 0, ROWS)]!;
    return std.max(std.max(box.x - p.x, p.x - box.y), std.max(box.z - p.y, p.y - box.w));
  };

  /** Place across the icon tile of the row under `p`, from -1 to 1. */
  const onTile = (p: d.v2f) => {
    'use gpu';
    const icon = page.$.icon;
    const top = page.$.header + rowAt(p.y) * page.$.row;
    return (p - d.vec2f(icon.x, top + icon.y)) / icon.z;
  };

  const tileAt = (p: d.v2f) => {
    'use gpu';
    const away = sdf.sdRoundedBox2d(onTile(p), d.vec2f(1), 0.42) * page.$.icon.z;
    return std.smoothstep(0.012, -0.012, away);
  };

  const symbolAt = (p: d.v2f) => {
    'use gpu';
    const away = symbolOf(onTile(p), d.i32(rowAt(p.y))) * page.$.icon.z;
    return std.smoothstep(0.012, -0.012, away) * tileAt(p);
  };

  /** Carved depth of the channels at `p`, the ones under the stone when `hidden` is 1. */
  const channelAt = (p: d.v2f, hidden: number) => {
    'use gpu';
    const wander = d.vec2f(perlin2d.sample(p * 1.3), perlin2d.sample(p * 1.3 + 17.1)) * 0.05;
    let cut = d.f32();
    for (let i = d.u32(); i < page.$.channels; i++) {
      const channel = Channel(channels.$[i]);
      if (channel.hidden !== hidden) {
        continue;
      }
      const at = p + wander * (1 - hidden);
      const away = sdf.sdLine(at, channel.a, channel.b);
      const wall = std.min(channel.half, 0.035);
      cut = std.max(
        cut,
        channel.depth * std.smoothstep(channel.half + wall, channel.half - wall, away),
      );
    }
    return cut;
  };

  /** Troughs in x, plaques in y, and in z the raised rims of the troughs. */
  const troughAt = (p: d.v2f) => {
    'use gpu';
    let both = d.vec3f();
    for (let i = d.u32(); i < page.$.troughs; i++) {
      const trough = Trough(troughs.$[i]);
      const away = sdf.sdRoundedBox2d(p - trough.center, trough.half, trough.radius);
      const inside = std.smoothstep(0.022, -0.022, away);
      const rim = std.smoothstep(0.075, 0.045, std.abs(away - 0.03)) * std.step(0, trough.depth);
      both = std.max(both, d.vec3f(trough.depth * inside, -trough.depth * inside, rim));
    }
    return both;
  };

  /** The pieces of the page's height at a texel: stone, then what is cut out. */
  const carvedAt = (at: d.v2u, p: d.v2f) => {
    'use gpu';
    const letter = inkAt(at);
    const trough = troughAt(p);
    const letters = std.select(d.f32(SHALLOW), d.f32(DEEP), p.y < page.$.header - 0.1);
    // What is written on a plaque is only engraved
    const depth = std.mix(letters, 0.035, std.saturate(trough.y / 0.05));
    // The title's descender stops short of the first lip
    const kept = std.smoothstep(0.03, 0.09, std.abs(p.y - page.$.header));
    const cut = std.max(channelAt(p, d.f32(0)), trough.x) * (1 - letter.y * 0.85);
    const rim = 0.038 * trough.z * std.smoothstep(0.06, 0, cut);
    return std.max(cut, letter.x * kept * depth) - trough.y - rim;
  };

  const raise = gridKernel(function raise({ gid }) {
    'use gpu';
    const grid = page.$.grid * FINE;
    if (gid.x >= grid.x || gid.y >= grid.y) {
      return;
    }
    const p = (d.vec2f(gid.xy) + 0.5) / texels();
    const cut = carvedAt(gid.xy, p);
    const tile = tileAt(p);
    const bare = 1 - std.saturate(std.abs(cut) / 0.05);
    const worn = perlin2d.sample(p * 2.1) * 0.012 + perlin2d.sample(p * 11 + 5) * 0.0035;
    const height = terrace(p) - cut + worn * bare * (1 - tile) + 0.05 * tile - 0.018 * symbolAt(p);
    heights.$[gid.y * grid.x + gid.x] = height;
  });

  const heightAt = (at: d.v2i) => {
    'use gpu';
    const grid = page.$.grid * FINE;
    const inside = d.vec2u(std.clamp(at, d.vec2i(0), d.vec2i(grid) - 1));
    return heights.$[inside.y * grid.x + inside.x];
  };

  const SPOKES = 12;
  const REACHES = [0.05, 0.12, 0.26, 0.55];

  const finishStone = gridKernel(function finishStone({ gid }) {
    'use gpu';
    const grid = page.$.grid * FINE;
    if (gid.x >= grid.x || gid.y >= grid.y) {
      return;
    }
    const at = d.vec2i(gid.xy);
    const p = (d.vec2f(gid.xy) + 0.5) / texels();
    const here = heightAt(at);
    const slope =
      d.vec2f(
        heightAt(at + d.vec2i(1, 0)) - heightAt(at - d.vec2i(1, 0)),
        heightAt(at + d.vec2i(0, 1)) - heightAt(at - d.vec2i(0, 1)),
      ) *
      (texels() / 2);

    let hidden = d.f32();
    for (let i = 0; i < SPOKES; i++) {
      const angle = (d.f32(i) + 0.5) * ((Math.PI * 2) / SPOKES);
      const way = d.vec2f(std.cos(angle), std.sin(angle));
      let steepest = d.f32();
      for (const reach of tgpu.unroll(REACHES)) {
        const there = heightAt(at + d.vec2i(way * (reach * texels())));
        steepest = std.max(steepest, (there - here) / reach);
      }
      hidden += steepest / std.sqrt(1 + steepest * steepest);
    }
    const open = 1 - hidden / SPOKES;

    std.textureStore(form.writing.$, gid.xy, d.vec4f(slope, open, here));
    const trough = troughAt(p);
    const carved = carvedAt(gid.xy, p);
    const engraved = inkAt(gid.xy).x * std.step(0.01, trough.y);
    const cut = std.max(std.saturate(carved / 0.1), engraved);
    // What stands pale: symbols, raised letters and the rims of the troughs
    const rims = trough.z * std.smoothstep(0.02, -0.02, carved);
    const pale = std.max(symbolAt(p), std.max(inkAt(gid.xy).y, rims * 0.75));
    const bend = d.vec2f(perlin2d.sample(p * 3), perlin2d.sample(p * 3 + 9.2)) * 0.35;
    const crack = std.min(crackAt(p * 3.1 + bend), 0.6 * crackAt(p * 7.3 + bend * 2) + 0.035);
    std.textureStore(marks.writing.$, gid.xy, d.vec4f(tileAt(p), pale, cut, crack));
  });

  const settle = gridKernel(function settle({ gid }) {
    'use gpu';
    if (gid.x >= page.$.grid.x || gid.y >= page.$.grid.y) {
      return;
    }
    const at = d.vec2i(gid.xy) * FINE;
    let shown = d.f32();
    for (let i = 0; i < FINE * FINE; i++) {
      shown += heightAt(at + d.vec2i(i % FINE, std.intdiv(i, FINE))) / (FINE * FINE);
    }
    const p = (d.vec2f(gid.xy) + 0.5) / page.$.cells;
    const piped = std.min(shown, terrace(p) - channelAt(p, d.f32(1)));
    rock.$[gid.y * page.$.grid.x + gid.x] = d.vec3f(
      piped,
      shown,
      std.step(terrace(p) - 0.03, piped),
    );
  });

  const noise = perlin2d.staticCache({ root, size: d.vec2u(256, 256) });
  const quiet = root.pipe(noise.inject());
  const kernels = [raise, finishStone, settle].map((compute) =>
    quiet.createComputePipeline({ compute }),
  );
  const threads = [FINE, FINE, 1];

  /** Samples a baked sheet at a place on the page, from the mip level its `footprint` needs. */
  const sampleForm = (p: d.v2f, level: number) => {
    'use gpu';
    return std.textureSampleLevel(
      form.reading.$,
      smooth.$,
      (p * texels()) / SHEET_SIZE,
      d.f32(level),
    );
  };
  const sampleMarks = (p: d.v2f, level: number) => {
    'use gpu';
    return std.textureSampleLevel(
      marks.reading.$,
      smooth.$,
      (p * texels()) / SHEET_SIZE,
      d.f32(level),
    );
  };

  return {
    page,
    rock,
    noise,
    rowAt,
    wordsAway,
    form: sampleForm,
    marks: sampleMarks,
    /** Records the passes that carve `plan`, once for each. */
    record(encoder: TgpuCommandEncoder, plan: Plan) {
      page.write(plan.page);
      channels.patch(Object.fromEntries(plan.channels.map((channel, i) => [i, channel])));
      troughs.patch(Object.fromEntries(plan.troughs.map((trough, i) => [i, trough])));
      for (let i = 0; i < labels.capacity; i++) labels.write(i, '', { em: 1 });
      plan.texts.forEach((label, i) => {
        labels.write(i, label.text, {
          em: label.em * plan.cells * FINE,
          align: label.align,
          baseline: 'alphabetic',
        });
        labels.labels.patch({
          [i]: {
            position: [label.x * plan.cells * FINE, label.y * plan.cells * FINE, 0.5],
            color: label.raised ? [0, 1, 0, 1] : [1, 0, 0, 1],
          },
        });
      });

      writing.record(encoder);
      const pass = encoder.beginComputePass();
      kernels.forEach((kernel, i) => {
        kernel
          .with(pass)
          .dispatchWorkgroups(
            Math.ceil((plan.grid[0] * threads[i]!) / 8),
            Math.ceil((plan.grid[1] * threads[i]!) / 8),
          );
      });
      pass.end();
      for (const sheet of levels) sheet.record(encoder);
    },
  };
}

const SHEET_SIZE = d.vec2f(SHEET.width, SHEET.height);

export type Stone = ReturnType<typeof createStone>;
