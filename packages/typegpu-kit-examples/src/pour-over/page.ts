import { passes, pipelines, text, type Font } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { HASTE, type Brew, type Shot } from './brew.ts';
import { hex } from './relief.ts';

const INK = d.vec4f(hex(0x2b1810), 1);
const FAINT = d.vec4f(hex(0x8d7660), 1);
const ACCENT = d.vec4f(hex(0xd8391c), 1);

/** Samples of the flow curve, and seconds of the brew it spans. */
const SAMPLES = 96;
const SPAN = 11;
const CAPTIONS = { man: 'He knows.', house: 'That was his house.' } satisfies Partial<
  Record<Shot, string>
>;
/** Glyphs in the longest line. */
const LENGTH = 96;

/** The labels. The timer's digits stand in cells of their own, so that they never shift. */
const LABELS = [
  'caption',
  'name',
  'status',
  'm',
  'colon',
  's',
  't',
  'grams',
  'line',
  'flow',
  'rate',
] as const;
type Label = (typeof LABELS)[number];

/** The curve's box in pixels, where it has got to, and its line's width in pixels. */
const Chart = d.struct({
  corner: d.vec2f,
  size: d.vec2f,
  screen: d.vec2f,
  head: d.f32,
  width: d.f32,
  /** From 0 to 1. */
  shown: d.f32,
  flows: d.arrayOf(d.vec4f, SAMPLES / 4),
});
const Corner = d.struct({ position: d.vec4f, at: d.vec2f });

/**
 * Sizes in pixels of the page for a screen: a column on wide ones, and a band above the filter on
 * tall ones.
 */
export const layoutOf = (width: number, height: number) => {
  const tall = height > width;
  const u = tall ? Math.min(width / 390, height / 780) : Math.min(height / 800, width / 1280);
  const left = (tall ? 28 : 56) * u;
  return tall
    ? {
        tall,
        u,
        left,
        wide: width - left * 2,
        name: 40 * u,
        knows: 62 * u,
        shout: 58 * u,
        note: { title: 38 * u, line: 22 * u },
        status: 84 * u,
        timer: 134 * u,
        digits: 92 * u,
        grams: 196 * u,
        line: 224 * u,
        chart: { x: width - 134 * u, wide: 106 * u, y: 106 * u, height: 58 * u },
        rate: 84 * u,
      }
    : {
        tall,
        u,
        left,
        wide: 268 * u,
        name: 64 * u,
        knows: 90 * u,
        shout: 68 * u,
        note: { title: 44 * u, line: 24 * u },
        status: height / 2 - 132 * u,
        timer: height / 2 - 58 * u,
        digits: 124 * u,
        grams: height / 2 + 32 * u,
        line: height / 2 + 66 * u,
        chart: { x: left + 3 * u, wide: 233 * u, y: height - 172 * u, height: 108 * u },
        rate: height - 196 * u,
      };
};

/** The app's type and its flow curve, printed over the finished picture. */
export function createPage(root: TgpuRoot, font: Font) {
  const labels = text.create(root, font, {
    capacity: LABELS.length,
    length: LENGTH,
    place: text.screen,
    label: 'pour-over type',
  });
  const blank = {
    corner: d.vec2f(),
    size: d.vec2f(1),
    screen: d.vec2f(1),
    head: 0,
    width: 1,
    shown: 0,
  };
  const flows = new Float32Array(SAMPLES);
  /** Seconds that the chart spans, twice as many whenever a brew outgrows it. */
  let span = SPAN;
  const chart = root.createUniform(Chart, {
    ...blank,
    flows: Array.from({ length: SAMPLES / 4 }, () => d.vec4f()),
  });

  const flowAt = (i: number) => {
    'use gpu';
    const k = d.u32(std.clamp(i, 0, SAMPLES - 1));
    return chart.$.flows[std.intdiv(k, 4)][k % 4];
  };
  /** A sample's place in the box, in pixels from its lower left. */
  const pointAt = (i: number) => {
    'use gpu';
    const k = std.min(i, chart.$.head);
    const from = std.floor(k);
    const flow = std.mix(flowAt(from), flowAt(from + 1), k - from);
    return d.vec2f(k / (SAMPLES - 1), flow) * chart.$.size;
  };

  const curve = passes.drawing({
    label: 'flow curve',
    Vertex: Corner,
    at: (vertexIndex: number, _instanceIndex: number) => {
      'use gpu';
      const uv = d.vec2f(d.f32(vertexIndex & 1), d.f32((vertexIndex >>> 1) & 1));
      const margin = chart.$.width * 6;
      const local = uv * (chart.$.size + margin * 2) - margin;
      const pixel = chart.$.corner + d.vec2f(local.x, -local.y);
      const clip = (pixel / chart.$.screen) * d.vec2f(2, -2) + d.vec2f(-1, 1);
      return Corner({ position: d.vec4f(clip, 0, 1), at: local });
    },
    pixelOf: (corner) => {
      'use gpu';
      const at = corner.at;
      const width = chart.$.width;
      const size = chart.$.size;
      const head = chart.$.head;
      const middle = std.floor((at.x / size.x) * (SAMPLES - 1));
      let away = d.f32(1e4);
      for (let k = -4; k <= 4; k++) {
        const a = pointAt(std.max(0, middle + d.f32(k)));
        const b = pointAt(std.max(0, middle + d.f32(k) + 1));
        const along = b - a;
        const t = std.saturate(std.dot(at - a, along) / std.max(std.dot(along, along), 1e-4));
        away = std.min(away, std.length(at - a - along * t));
      }
      const line = std.saturate(width * 0.5 - away + 0.5);
      const top = pointAt(std.saturate(at.x / size.x) * (SAMPLES - 1)).y;
      const done = std.step(at.x, (head / (SAMPLES - 1)) * size.x) * std.step(0, at.x);
      const under = done * std.step(0, at.y) * std.saturate(top - at.y + 0.5);
      const fill = under * (0.08 + (0.26 * at.y) / size.y);
      const base =
        std.saturate(1 - std.abs(at.y)) * 0.3 * std.step(0, at.x) * std.step(at.x, size.x);
      const dot = std.saturate(width * 2.1 - std.length(at - pointAt(head)) + 0.5);
      const accent = std.max(std.max(line, dot), fill);
      const alpha = std.max(accent, base) * chart.$.shown;
      return d.vec4f(std.mix(FAINT.xyz, ACCENT.xyz, accent / std.max(alpha, 1e-3)) * alpha, alpha);
    },
    primitive: { topology: 'triangle-strip' },
    blend: pipelines.blend.over,
    draw(pass) {
      pass.draw(4);
    },
  });

  const written = new Map<Label, string>();
  const placed = new Map<Label, string>();
  let size = '';
  /** How much of the page shows, from 0 while the lens is close on the boatman to 1. */
  let shown = 0;
  /** How much of the caption to a close shot shows, and what it says. */
  let called = 1;
  let caption = '';
  /** Writes a label when it changed. */
  const print = (
    label: Label,
    words: string,
    x: number,
    y: number,
    pixels: number,
    ratio: number,
    color: d.v4f,
    options: Partial<Parameters<typeof labels.write>[2]> = {},
  ) => {
    const k = LABELS.indexOf(label);
    const key = `${words}|${pixels}|${ratio}`;
    if (written.get(label) !== key) {
      written.set(label, key);
      labels.write(k, words, { em: pixels / ratio, align: 'left', baseline: 'middle', ...options });
    }
    const alpha = label === 'name' ? 1 : label === 'caption' ? called : shown;
    const place = `${x}|${y}|${color.x}|${alpha}`;
    if (placed.get(label) === place) return;
    placed.set(label, place);
    labels.labels.patch({
      [k]: { position: d.vec3f(x, y, 0), color: d.vec4f(color.x, color.y, color.z, alpha) },
    });
  };

  return {
    drawings: [curve, labels.drawing],

    /**
     * Follows the brew onto a screen of these pixels, `ratio` of them to a point. The page makes
     * way while the lens is `near` the boatman, from 0 to 1.
     */
    update({ now }: Brew, near: number, width: number, height: number, ratio: number) {
      const from = (start: number, end: number) =>
        Math.round(Math.min(1, Math.max(0, (near - start) / (end - start))) * 64) / 64;
      shown = from(0.35, 0.12);
      called = from(0.42, 0.62);
      if (now.shot !== 'wide') caption = CAPTIONS[now.shot];
      const page = layoutOf(width, height);
      const { u, left } = page;
      const served = now.stage === 'served' ? now.note : undefined;
      const fresh = now.stage === 'dosing';
      const counted = fresh ? 0 : Math.floor(now.seconds * HASTE);
      const status =
        now.stage === 'waiting'
          ? 'Ready'
          : fresh
            ? 'Fresh grounds'
            : served
              ? `${Math.floor(counted / 60)}:${`${counted % 60}`.padStart(2, '0')}, ${Math.round(now.grams)} g`
              : now.seconds < 2.6
                ? 'Bloom'
                : now.landing > 0
                  ? 'Pour'
                  : 'Drawdown';
      const clock = [Math.floor(counted / 60) % 10, Math.floor((counted % 60) / 10), counted % 10];
      const tight = { tracking: -0.01 };
      print('name', 'Lower Grounds', left, page.name, 19 * u, ratio, INK, tight);
      print('caption', caption, left, page.knows, page.shout, ratio, INK, {
        tracking: -0.03,
        baseline: 'top',
        wrap: (page.shout * 4.7) / ratio,
        leading: 1.02,
      });
      print('status', status, left + 3 * u, page.status, 19 * u, ratio, FAINT);
      // The timer, or the score in its place
      const digit = page.digits * 0.61;
      const middle = { align: 'center' } as const;
      const x = left + digit * 0.44;
      const score = `${served?.score ?? ''}`.padStart(2, '0');
      const big = served ? ACCENT : INK;
      const [m, s, t] = served ? [score[0], '', ''] : clock;
      print('m', `${m}`, x, page.timer, page.digits, ratio, big, middle);
      const second = served ? 1.02 : 0.7;
      const colon = page.timer - (served ? 0 : page.digits * 0.05);
      print(
        'colon',
        served ? `${score[1]}` : ':',
        x + digit * second,
        colon,
        page.digits,
        ratio,
        big,
        middle,
      );
      if (served) {
        print('s', '/100', x + digit * 1.72, colon + page.digits * 0.24, 26 * u, ratio, ACCENT);
      } else {
        print('s', `${s}`, x + digit * 1.4, page.timer, page.digits, ratio, INK, middle);
      }
      print('t', `${t}`, x + digit * 2.42, page.timer, page.digits, ratio, INK, middle);
      const grams = fresh ? 0 : Math.round(now.grams);
      print(
        'grams',
        served ? served.title : `${grams} g`,
        left + 3 * u,
        page.grams,
        served ? page.note.title : 30 * u,
        ratio,
        INK,
        tight,
      );
      print(
        'line',
        served?.line ?? 'of 240 g, 15 g dose',
        left + 3 * u,
        page.line,
        served ? page.note.line : 17 * u,
        ratio,
        served ? INK : FAINT,
        { baseline: 'top', wrap: page.wide / ratio, leading: 1.35 },
      );
      print('flow', 'Flow', page.chart.x, page.rate, 14 * u, ratio, FAINT);
      print(
        'rate',
        `${now.rate.toFixed(1)} g/s`,
        page.chart.x + page.chart.wide,
        page.rate,
        14 * u,
        ratio,
        INK,
        {
          align: 'right',
        },
      );

      if (now.seconds === 0) span = SPAN;
      if (now.seconds > span) {
        span *= 2;
        for (let k = 0; k < SAMPLES; k++) flows[k] = flows[k * 2] ?? 0;
      }
      const head = fresh ? 0 : Math.min(SAMPLES - 1, (now.seconds / span) * (SAMPLES - 1));
      const at = Math.floor(head);
      if (now.seconds === 0 || fresh) flows.fill(0);
      if (now.stage === 'brewing') {
        flows[at] = now.landing * 0.94;
        flows[Math.min(SAMPLES - 1, at + 1)] = flows[at] ?? 0;
      }
      const key = `${head}|${width}|${height}|${shown}`;
      if (key === size) return;
      size = key;
      chart.write({
        corner: d.vec2f(page.chart.x, page.chart.y + page.chart.height),
        size: d.vec2f(page.chart.wide, page.chart.height),
        screen: d.vec2f(width, height),
        head,
        shown,
        width: (page.tall ? 2 : 3) * u,
        flows: Array.from({ length: SAMPLES / 4 }, (_, k) =>
          d.vec4f(
            flows[k * 4] ?? 0,
            flows[k * 4 + 1] ?? 0,
            flows[k * 4 + 2] ?? 0,
            flows[k * 4 + 3] ?? 0,
          ),
        ),
      });
    },
  };
}
