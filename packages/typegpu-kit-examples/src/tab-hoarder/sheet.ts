import { passes, pipelines, scope, targets, text, type Font, type Scope } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std } from 'typegpu';
import { PAGE, pages } from './pages.ts';

const COLUMNS = 6;
const LEVELS = 9;
const { width, height } = PAGE;

const Shape = d.struct({
  middle: d.vec2f,
  half: d.vec2f,
  upper: d.vec4f,
  lower: d.vec4f,
  /** The top left of the shape's page on the sheet, which cuts the shape off at its edges. */
  page: d.vec2f,
  radius: d.f32,
  angle: d.f32,
  peak: d.u32,
});

const Corner = d.struct({
  position: d.vec4f,
  local: d.vec2f,
  sheet: d.vec2f,
  index: d.u32,
});

/** `#rrggbb` as linear colour. */
export function linear(hex: string): d.v4f {
  const channel = (at: number) => {
    const c = Number.parseInt(hex.slice(at, at + 2), 16) / 255;
    return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  };
  return d.vec4f(channel(1), channel(3), channel(5), 1);
}

/** Draws every page once, at load, into the layers of a texture with mip levels. */
export async function printPages(root: Scope, font: Font) {
  const layers = root
    .createTexture({
      size: [width, height, pages.length],
      format: 'rgba8unorm-srgb',
      mipLevelCount: LEVELS,
    })
    .$usage('sampled', 'render');

  const bench = scope(root);
  const size = d.vec2f(COLUMNS * width, Math.ceil(pages.length / COLUMNS) * height);
  const cornerOf = (page: number) =>
    d.vec2f((page % COLUMNS) * width, Math.floor(page / COLUMNS) * height);
  const paper = targets.create(
    bench,
    { width: size.x, height: size.y },
    { color: { format: 'rgba8unorm-srgb', sampled: true } },
  );

  const rows = pages.flatMap((page, i) =>
    page.shapes.map((s) => ({
      middle: d.vec2f(cornerOf(i).x + s.x + s.w / 2, cornerOf(i).y + s.y + s.h / 2),
      half: d.vec2f(s.w / 2, s.h / 2),
      upper: linear(s.from),
      lower: linear(s.to),
      page: cornerOf(i),
      radius: s.radius,
      angle: s.angle,
      peak: s.peak ? 1 : 0,
    })),
  );
  const shapes = bench.createReadonly(d.arrayOf(Shape, rows.length), rows);
  const drawing = passes.drawing({
    label: 'page shapes',
    Vertex: Corner,
    at: (vertex, index) => {
      'use gpu';
      const shape = shapes.$[index];
      const corner = d.vec2f(d.f32(vertex & 1), d.f32(vertex >>> 1)) * 2 - 1;
      const local = corner * (shape.half + 1);
      const c = std.cos(shape.angle);
      const s = std.sin(shape.angle);
      const at = shape.middle + d.vec2f(local.x * c - local.y * s, local.x * s + local.y * c);
      const clip = (at / size) * 2 - 1;
      return Corner({ position: d.vec4f(clip.x, -clip.y, 0, 1), local, sheet: at, index });
    },
    pixelOf: ({ local, sheet, index }) => {
      'use gpu';
      const shape = shapes.$[index];
      let distance = sdRoundedBox2d(local, shape.half, shape.radius);
      if (shape.peak === 1) {
        const slope = std.normalize(d.vec2f(shape.half.y * 2, shape.half.x));
        const side = std.dot(
          d.vec2f(std.abs(local.x), local.y + shape.half.y),
          d.vec2f(slope.x, -slope.y),
        );
        distance = std.max(side, local.y - shape.half.y);
      }
      const inside = sheet - shape.page;
      const kept =
        std.all(std.ge(inside, d.vec2f(0))) && std.all(std.lt(inside, d.vec2f(width, height)));
      const share = std.saturate(local.y / (shape.half.y * 2) + 0.5);
      const alpha = std.select(0, std.saturate(0.5 - distance), kept);
      return d.vec4f(std.mix(shape.upper.xyz, shape.lower.xyz, share) * alpha, alpha);
    },
    blend: pipelines.blend.over,
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => pass.draw(4, rows.length),
  });

  const words = pages.flatMap((page, i) => page.words.map((word) => ({ ...word, page: i })));
  const set = text.create(bench, font, {
    capacity: words.length,
    length: Math.max(...words.map((word) => word.text.length)),
    place: text.screen,
    // A little heavier than the shipped weight, to read small
    shade: ({ color, distance }) => {
      'use gpu';
      const alpha = color.w * std.saturate(distance + 1.1);
      return d.vec4f(color.xyz * alpha, alpha);
    },
  });
  words.forEach((word, i) => {
    const corner = cornerOf(word.page);
    set.write(i, word.text, { em: word.em, align: word.align });
    set.labels.patch({
      [i]: {
        position: d.vec3f(corner.x + word.x, corner.y + word.y, 0),
        color: linear(word.color),
      },
    });
  });

  const print = passes.create(bench, { color: paper.color });
  print.add(drawing, set.drawing);
  await bench.compile();
  const encoder = root.createCommandEncoder();
  print.record(encoder);
  encoder.submit();
  for (let i = 0; i < pages.length; i++) {
    const { x, y } = cornerOf(i);
    layers.copyFrom(paper.color.output, {
      sourceOrigin: [x, y],
      origin: [0, 0, i],
      size: [width, height, 1],
    });
  }
  layers.generateMipmaps();
  bench.destroy();
  return layers;
}
