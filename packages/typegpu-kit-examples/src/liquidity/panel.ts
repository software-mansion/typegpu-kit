import { passes, pipelines, text, type Font, type Pass } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Ground } from './ground.ts';
import { quote, type Market } from './market.ts';
import { Card, corner, toScreen } from './card.ts';
import { AMBER, type Box, cover, DOWN, hex, LAYER, NIGHT, type StageView, UP } from './stage.ts';

const PANEL = hex('#10141d');
const EDGE = hex('#232a38');
const INK = hex('#eef2f8');
const ON_AMBER = hex('#2b1500');
const QUIET = hex('#7f8ba3');
const FIELD = hex('#181e2a');
/** Rows of each side of the order book. */
const DEEP = 8;
const LENGTH = 42;

const Plan = d.struct({
  buy: d.vec4f,
  sell: d.vec4f,
  field: d.vec4f,
  volume: d.vec2f,
  header: d.f32,
  /** How far each key is pressed. */
  pressed: d.vec2f,
  /** The tag of the support line: left, top, width, height. */
  tag: d.vec4f,
  /** The banner: middle, half size, and how plainly it shows. */
  banner: d.vec4f,
  alarm: d.f32,
  shown: d.f32,
  /** Sizes in the order book, asks from the top, then bids. */
  sizes: d.arrayOf(d.vec4f, 4),
  /** Top of the book's rows and their height. */
  book: d.vec2f,
});

/** The labels, by what they say. */
const L = {
  logo: 0,
  pair: 1,
  price: 2,
  change: 3,
  liquidity: 4,
  liquidityName: 5,
  bookName: 6,
  buy: 7,
  buySays: 8,
  sell: 9,
  sellSays: 10,
  amount: 11,
  amountName: 12,
  tag: 13,
  tagPrice: 14,
  banner: 15,
  advice: 16,
  middle: 17,
  tabs: 18,
  legend: 19,
  times: 20,
  hero: 25,
  stats: 26,
  axis: 28,
  rows: 34,
} as const;
/** Hours named along the chart. */
const TIMES = L.hero - L.times;
const LABELS = L.rows + DEEP * 4;

export interface Says {
  readonly banner: string;
  readonly alarm: number;
  readonly shown: number;
  readonly pressed: readonly [number, number];
  readonly litres: number;
}

/** A whole number, its thousands apart. */
const grouped = (value: number) => String(Math.round(value)).replace(/\B(?=(\d{3})+$)/g, ' ');

const inBox = (p: d.v2f, box: d.v4f, round: number) => {
  'use gpu';
  return sdRoundedBox2d(p - box.xy - box.zw / 2, box.zw / 2, round);
};

const middleOf = ([x, y, w, h]: Box): [number, number] => [x + w / 2, y + h / 2];

/** The trading terminal round the chart, drawn flat into a picture that the falls bend. */
export function createPanel(
  root: TgpuRoot,
  stage: StageView,
  ground: Ground,
  font: Font,
  target: Pass,
) {
  const { uniform } = stage;
  const plan = root.createUniform(Plan);
  let opened = 0;
  /** How plainly the flat chart's own words show. */
  let plain = -1;
  let clock = 0;
  const said = new Map<number, string>();

  const shapes = passes.drawing({
    ...passes.fullScreen,
    label: 'terminal',
    blend: pipelines.blend.over,
    pixelOf: ({ uv }) => {
      'use gpu';
      const size = uniform.$.size;
      const unit = uniform.$.unit;
      const origin = uniform.$.origin;
      const scale = uniform.$.scale;
      const pixelRatio = uniform.$.pixelRatio;
      const book = uniform.$.book;
      const gone = uniform.$.gone;
      const time = uniform.$.time;
      const p = uv * size;
      const thin = 1 / pixelRatio;
      let colour = d.vec3f();
      let alpha = d.f32(0);

      // The header, clear as glass over the mountains
      if (p.y < plan.$.header + 1) {
        const lifted = uniform.$.lift;
        colour = d.vec3f(PANEL);
        alpha = std.mix(d.f32(1), 0.0, lifted);
        const line = cover(std.abs(p.y - plan.$.header) - 0.5, thin) * (1 - lifted);
        colour = std.mix(colour, EDGE, line);
        const drop = p - d.vec2f(27 * unit, plan.$.header / 2 + 2 * unit);
        const tip = std.max(-drop.y / (9 * unit), 0);
        const mark = std.length(d.vec2f(drop.x * (1 + tip * 1.15), drop.y * 0.86)) - 8.5 * unit;
        const inked = cover(mark, thin);
        const wave = std.sin((drop.x / unit) * 0.5 + time * 2.5) * 1.6 * unit;
        const filled = std.mix(
          d.vec3f(0.55, 0.9, 1),
          d.vec3f(0.05, 0.62, 0.85),
          std.step(wave, drop.y),
        );
        colour = std.mix(colour, filled, inked);
        alpha = std.max(alpha, inked);
      }

      // The order book slides off to the right
      const left = size.x - book * (1 - gone);
      if (book > 0 && p.x > left && p.y > plan.$.header && p.y < plan.$.volume.x) {
        colour = d.vec3f(PANEL);
        colour = std.mix(colour, EDGE, cover(p.x - left - 1, thin));
        const row = (p.y - plan.$.book.x) / plan.$.book.y;
        const asks = row >= 0 && row < DEEP;
        const bids = row >= DEEP + 1.5 && row < DEEP * 2 + 1.5;
        if (asks || bids) {
          const line = d.u32(std.select(row - 1.5, row, asks));
          const share = plan.$.sizes[std.intdiv(line, 4)][line % 4];
          const side = std.select(UP, DOWN, asks);
          const filled = std.step(size.x + book * gone - share * book * 0.9, p.x);
          const gap = std.step(0.08, std.fract(row));
          colour = std.mix(colour, side, filled * gap * 0.07);
        }
        alpha = d.f32(1);
      }

      // Under the chart: volume, then the keys
      if (p.y > plan.$.volume.x) {
        colour = std.mix(NIGHT, PANEL, std.smoothstep(plan.$.volume.x, plan.$.volume.y, p.y) * 0.6);
        colour = std.mix(colour, EDGE, cover(std.abs(p.y - plan.$.volume.x - 0.5) - 0.5, thin));
        const x = (p.x - origin.x) * scale;
        const found = ground.candleAt(x);
        if (found.index >= 0 && p.y < plan.$.volume.y) {
          const candle = ground.candles.$[found.index];
          const high = (plan.$.volume.y - plan.$.volume.x) * 0.62 * candle.volume;
          const bar = std.max(plan.$.volume.y - high - p.y, -found.inside / scale);
          colour = std.mix(colour, std.select(DOWN, UP, candle.way > 0) * 0.42, cover(bar, thin));
        }
        alpha = d.f32(1);

        const field = inBox(p, plan.$.field, 10 * unit);
        if (plan.$.field.z > 0) {
          colour = std.mix(colour, FIELD, cover(field, thin));
          colour = std.mix(colour, EDGE, cover(std.abs(field + 0.5) - 0.5, thin));
          // What was bought lights up
          const flash = std.exp(std.min(field, 0) * 0.08) * plan.$.pressed.x;
          colour += UP * flash * 0.55 * cover(field, thin);
        }
        for (let i = 0; i < 2; i++) {
          let box = d.vec4f(plan.$.buy);
          let paint = d.vec3f(UP * 0.8);
          let down = plan.$.pressed.x;
          if (i === 1) {
            box = d.vec4f(plan.$.sell);
            paint = d.vec3f(DOWN * 0.86);
            down = plan.$.pressed.y;
          }
          const sunk = p - d.vec2f(0, down * 3 * unit);
          const key = inBox(sunk, box, 14 * unit);
          const foot = inBox(p - d.vec2f(0, 4 * unit), box, 14 * unit);
          colour = std.mix(colour, paint * 0.3, cover(foot, thin));
          const shade = 1.12 - ((sunk.y - box.y) / box.w) * 0.32;
          const bright =
            std.exp(-std.abs(key + 1.5 * unit) / unit) * std.step(sunk.y, box.y + box.w * 0.4);
          colour = std.mix(colour, paint * (shade + down * 0.35) + bright * 0.16, cover(key, thin));
        }
      }

      // The support line's tag, which hangs on it
      const tag = plan.$.tag;
      const hold = inBox(p, tag, 7 * unit);
      const hot = uniform.$.hot;
      const kept = 1 - uniform.$.broken;
      const shadow = std.saturate(1 - (hold - 2 * unit) / (9 * unit)) * 0.4 * kept;
      alpha = std.max(alpha, shadow * std.step(0, hold));
      const held = cover(hold - hot * 1.5 * unit, thin) * kept;
      colour = std.mix(colour, AMBER * (0.92 + hot * 0.3), held);
      alpha = std.max(alpha, held);
      const ridges =
        std.abs(std.fract((p.y - tag.y - tag.w / 2) / (5 * unit) + 0.5) - 0.5) * 5 * unit;
      const grip = std.max(
        std.max(ridges - 0.9 * unit, std.abs(p.x - tag.x - 14 * unit) - 5 * unit),
        std.abs(p.y - tag.y - tag.w / 2) - 7 * unit,
      );
      colour = std.mix(colour, d.vec3f(0.16, 0.08, 0.005), cover(grip, thin) * held);

      // The banner
      const pill = sdRoundedBox2d(p - plan.$.banner.xy, plan.$.banner.zw, 9 * unit);
      const flash = 0.86 + 0.14 * std.sin(time * 16);
      const loud = std.mix(UP * 0.72, DOWN * 0.95, plan.$.alarm) * flash;
      const spoken = cover(pill, thin) * plan.$.shown;
      colour = std.mix(colour, loud, spoken);
      alpha = std.max(alpha, spoken);
      return d.vec4f(colour * alpha, alpha);
    },
  });

  const words = text.create(root, font, {
    capacity: LABELS,
    length: LENGTH,
    // Labels of the book slide away with it
    place: (position, offset, glyph) => {
      'use gpu';
      const slides =
        glyph.label === L.bookName || glyph.label === L.middle || glyph.label >= L.rows;
      const book = uniform.$.book;
      const gone = uniform.$.gone;
      const pixelRatio = uniform.$.pixelRatio;
      const far = std.select(d.f32(0), book * gone * 1.35, slides) * pixelRatio;
      return text.screen(position + d.vec3f(far, 0, 0), offset);
    },
    label: 'terminal words',
  });
  target.add(shapes, words.drawing);

  /** The banner again, from `picture`, for what is not to be splashed. */
  const notice = (picture: { readonly $: d.texture2d<d.F32> }) =>
    passes.drawing({
      label: 'banner',
      Vertex: Card,
      blend: pipelines.blend.over,
      depthStencil: LAYER,
      draw: (pass) => pass.draw(6),
      at: (vertex) => {
        'use gpu';
        const box = plan.$.banner;
        const local = corner(vertex) * (box.zw + 1) * plan.$.shown;
        return Card({ position: toScreen(uniform.$.size, box.xy + local), local });
      },
      pixelOf: ({ position }) => {
        'use gpu';
        return std.textureLoad(picture.$, d.vec2i(position.xy), 0);
      },
    });

  const say = (
    label: number,
    line: string,
    em: number,
    options?: Partial<Parameters<text.TextSet['write']>[2]>,
  ) => {
    const key = `${line}|${em}`;
    if (said.get(label) === key) return;
    said.set(label, key);
    words.write(label, line, { em, align: 'left', baseline: 'middle', ...options });
  };
  const put = (label: number, x: number, y: number, colour: d.v3f, alpha = 1) => {
    const pixelRatio = stage.ratio;
    words.labels.patch({
      [label]: { position: [x * pixelRatio, y * pixelRatio, 0], color: d.vec4f(colour, alpha) },
    });
  };
  const fit = () => {
    const { layout } = stage;
    const { unit, header, width, volume, buy, sell, field, book, tall } = layout;
    said.clear();
    const row = (volume[0] - header - 34 * unit) / (DEEP * 2 + 2.2);
    plan.patch({
      buy: [...buy],
      sell: [...sell],
      field: field ? [...field] : [0, 0, 0, 0],
      volume: [...volume],
      header,
      book: [header + 34 * unit, row],
    });
    const mid = header / 2;
    say(L.logo, 'soggybank', 19 * unit, { tracking: -0.02 });
    put(L.logo, 44 * unit, mid, INK);
    const second = tall ? header + 16 * unit : mid;
    const start = tall ? 16 * unit : 178 * unit;
    say(L.pair, 'PUDL / DRIP', 16 * unit);
    put(L.pair, start, second, hex('#aab6cc'));
    put(L.price, start + 108 * unit, second, INK);
    put(L.change, start + 108 * unit + 98 * unit, second, UP);
    say(L.liquidityName, 'Liquidity', 12 * unit, { align: 'right' });
    put(L.liquidityName, width - 16 * unit, mid - 16 * unit, hex('#9fb2c9'));
    put(L.liquidity, width - 16 * unit, mid + 8 * unit, hex('#8ff0ff'));
    say(L.tabs, '1m     5m     1h     1d     1w', 12.5 * unit);
    say(L.legend, 'PUDL perpetual puddle · 1h · mean of 3', 12.5 * unit);
    for (let i = 0; i < TIMES; i++) say(L.times + i, `${9 + i * 3}:00`.padStart(5, '0'), 11 * unit);
    say(L.stats, '24h high 0.07639    low 0.02014', 13.5 * unit);
    say(L.stats + 1, 'volume 4 810 220 L    mood damp', 13.5 * unit);
    plain = -1;

    const [bx, by] = middleOf(buy);
    const [sx, sy] = middleOf(sell);
    const big = (tall ? 21 : 25) * unit;
    say(L.buy, 'Buy PUDL', big, { align: 'center' });
    put(L.buy, bx, by - 8 * unit, hex('#02150e'));
    say(L.buySays, 'adds liquidity', 13 * unit, { align: 'center' });
    put(L.buySays, bx, by + 17 * unit, hex('#064730'));
    say(L.sell, 'Sell PUDL', big, { align: 'center' });
    put(L.sell, sx, sy - 8 * unit, hex('#ffffff'));
    say(L.sellSays, 'pulls the plug', 13 * unit, { align: 'center' });
    put(L.sellSays, sx, sy + 17 * unit, hex('#ffc9d0'));
    const [fx, fy] = field ?? [0, 0];
    say(L.amountName, 'Amount', 12 * unit);
    put(L.amountName, fx + 16 * unit, fy + 21 * unit, QUIET, field ? 1 : 0);
    say(L.amount, '700 000 litres', 20 * unit);
    put(L.amount, fx + 16 * unit, fy + 48 * unit, INK, field ? 1 : 0);
    say(L.advice, 'Not financial advice. Barely plumbing.', 11 * unit);
    put(L.advice, 16 * unit, volume[0] + 14 * unit, QUIET, tall ? 0 : 0.9);
    const shown = book > 0 ? 1 : 0;
    const edge = width - book;
    say(L.bookName, 'Order book', 13 * unit);
    put(L.bookName, edge + 10 * unit, header + 18 * unit, QUIET, shown);
    for (let i = 0; i < DEEP * 2; i++) {
      const y = header + 34 * unit + row * (i + (i < DEEP ? 0.5 : 2));
      put(L.rows + i * 2, edge + 10 * unit, y, i < DEEP ? DOWN : UP, shown);
      put(L.rows + i * 2 + 1, width - 10 * unit, y, QUIET, shown);
    }
    put(L.middle, edge + 10 * unit, header + 34 * unit + row * (DEEP + 0.75), INK, shown);
    for (let i = 0; i < L.rows - L.axis; i++) {
      const y = 0.8 * (i + 1);
      say(L.axis + i, quote(y), 11 * unit, { align: 'right' });
    }
    put(L.banner, width / 2, bannerY(), INK);
    clock = 9;
    banner = '';
  };
  const bannerY = () => {
    const { header, unit, tall } = stage.layout;
    return header + (tall ? 66 : 40) * unit;
  };

  /** What only a flat chart says goes as it tilts. */
  const fade = () => {
    const shown = Math.max(1 - stage.state.lift * 5, 0);
    if (shown === plain) return;
    plain = shown;
    const { layout } = stage;
    const { unit, header, tall } = layout;
    const top = header + (tall ? 44 : 20) * unit;
    put(L.tabs, 16 * unit, top, INK, shown * 0.75);
    put(L.legend, 16 * unit, top + 24 * unit, QUIET, shown);
    // A phone has the room to say the price out loud
    const loud = tall ? shown : 0;
    put(L.hero, 14 * unit, top + 78 * unit, INK, loud);
    put(L.stats, 16 * unit, top + 126 * unit, QUIET, loud);
    put(L.stats + 1, 16 * unit, top + 148 * unit, QUIET, loud);
    for (let i = 0; i < L.rows - L.axis; i++) {
      const alpha = layout.book > 0 ? shown * 0.8 : 0;
      put(
        L.axis + i,
        layout.width - layout.book - 5 * unit,
        layout.origin[1] - (0.8 * (i + 1)) / layout.scale,
        QUIET,
        alpha,
      );
    }
    for (let i = 0; i < TIMES; i++) {
      const x = layout.origin[0] + (-6.6 + i * 3) / layout.scale;
      put(L.times + i, x, layout.origin[1] - 10 * unit, QUIET, shown * 0.8);
    }
  };

  /** The tag of the support line, as a box in points. */
  const tagAt = (support: number): Box => {
    const { origin, scale, unit } = stage.layout;
    return [16 * unit, origin[1] - support / scale - 17 * unit, 158 * unit, 34 * unit];
  };

  let banner = '';
  let bannerWidth = 0;
  return {
    fit,
    tagAt,
    notice,
    update(dt: number, market: Market, support: number, says: Says) {
      const { unit, width, tall } = stage.layout;
      fade();
      const { price } = market;
      if (opened === 0) opened = market.candles[0]!.open;
      const tag = tagAt(support);
      const alpha = says.shown > 0 ? 1 : 0;
      if (says.banner !== banner) {
        banner = says.banner;
        const em = 23 * unit;
        const set = words.write(L.banner, banner, {
          em,
          align: 'center',
          baseline: 'middle',
          tracking: 0.04,
        });
        bannerWidth = set.width;
      }
      plan.patch({
        pressed: [...says.pressed],
        tag: [...tag],
        banner: [width / 2, bannerY(), bannerWidth / 2 + 20 * unit, 21 * unit],
        alarm: says.alarm,
        shown: alpha,
      });
      put(L.banner, width / 2, bannerY(), INK, alpha);
      const held = Math.max(1 - stage.state.broken * 4, 0);
      say(L.tag, 'SUPPORT', 12 * unit, { tracking: 0.05 });
      put(L.tag, tag[0] + 27 * unit, tag[1] + 17 * unit, ON_AMBER, held);
      say(L.tagPrice, quote(support), 14 * unit, { align: 'right' });
      put(L.tagPrice, tag[0] + tag[2] - 9 * unit, tag[1] + 17 * unit, ON_AMBER, held);

      // Prices tick a few times a second, as they do
      clock += dt;
      if (clock < 0.12) return;
      clock = 0;
      const change = (price + 1.2) / (opened + 1.2) - 1;
      say(L.price, quote(price), 21 * unit);
      say(L.hero, quote(price), 66 * unit, { tracking: -0.03 });
      say(L.change, `${change < 0 ? '-' : '+'}${Math.abs(change * 100).toFixed(1)}%`, 15 * unit);
      words.labels.patch({ [L.change]: { color: d.vec4f(change < 0 ? DOWN : UP, 1) } });
      say(L.liquidity, `${grouped(says.litres)} L`, (tall ? 25 : 29) * unit, {
        align: 'right',
      });
      if (stage.layout.book === 0 || stage.state.gone > 0.98) return;
      say(L.middle, quote(price), 18 * unit);
      const sizes: number[] = [];
      for (let i = 0; i < DEEP * 2; i++) {
        const asks = i < DEEP;
        const away = asks ? DEEP - i : i - DEEP + 1;
        const wave = Math.sin(i * 7.3 + Math.floor(price * 40) * 1.7 + i * price);
        const share = Math.min(0.12 + away * 0.075 + (wave * 0.5 + 0.5) * 0.34, 1);
        sizes.push(share);
        say(L.rows + i * 2, quote(price + (asks ? away : -away) * 0.021), 12.5 * unit);
        say(L.rows + i * 2 + 1, (share * 9400).toFixed(0), 12.5 * unit, { align: 'right' });
      }
      plan.patch({
        sizes: [0, 4, 8, 12].map((i) =>
          d.vec4f(...(sizes.slice(i, i + 4) as [number, number, number, number])),
        ),
      });
    },
  };
}

export type Panel = ReturnType<typeof createPanel>;
