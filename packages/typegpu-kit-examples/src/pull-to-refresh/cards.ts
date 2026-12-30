import { passes, targets, text, pipelines, type Font } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import { ANIMALS, hex, paintAnimal, TEXELS } from './animals.ts';
import { POST } from './layout.ts';

const SIZE = { width: TEXELS, height: Math.round((TEXELS * POST.height) / 32) * 32 };
const FORMAT = 'rgba8unorm-srgb';
/** Linear colour of the cloth between the posts. */
export const PAGE = hex('#f8f6f1');
const INK = hex('#17131f');
const QUIET = hex('#8a8494');
const SATIN = hex('#ffffff');
const HEART = hex('#ff3b5c');
/** A portrait's corner, in post widths. */
const CORNER = 0.055;
/** Baselines of the name and the line under it, from the post's top, and their size. */
const NAME = { y: 0.99, em: 0.066 };
const SAYS = { y: 1.062, em: 0.047 };
/** Labels of a post: its name, its line and its hearts. */
const LABELS = 3;
/** The care label sewn to the page's back, one layer after the posts, in post widths. */
export const LABEL = {
  layer: ANIMALS.length,
  middle: d.vec2f(0.5, 0.29),
  half: d.vec2f(0.33, 0.185),
  lines: [
    { line: '100% XPBD', y: 0.235, em: 0.095 },
    { line: 'made in TypeGPU', y: 0.325, em: 0.056 },
    { line: 'do not pull', y: 0.415, em: 0.056 },
  ],
};

/** Prints a post for each animal, once, into the layers of a texture with mip levels. */
export function createCards(root: TgpuRoot, font: Font) {
  const count: number = ANIMALS.length + 1;
  const press = targets.create(root, SIZE, {
    posts: { format: FORMAT, layers: count, sampled: true },
  });
  const printing = passes.create(root, { color: press.posts, label: 'print posts' });

  const paint = passes.drawing({
    ...passes.fullScreen,
    pixelOf: ({ uv }) => {
      'use gpu';
      if (passes.layer.$ === LABEL.layer) {
        return d.vec4f(SATIN, 1);
      }
      const at = uv * d.vec2f(1, POST.height);
      const p = d.vec2f(at.x * 2 - 1, POST.portrait - at.y * 2);
      const pixel = 1 / TEXELS;
      const half = d.vec2f(0.5, POST.portrait / 2);
      const frame = sdRoundedBox2d(at - half, half, CORNER);
      let color = std.mix(PAGE, paintAnimal(p, passes.layer.$), std.saturate(0.5 - frame / pixel));
      // A heart by the count, from a circle and a corner
      const h = d.vec2f(std.abs(at.x - 0.955), at.y - 0.972);
      const heart = std.min(
        std.length(h - d.vec2f(0.0125, -0.006)) - 0.0145,
        std.max(h.x * 0.76 + h.y * 0.65 - 0.0145, -h.y - 0.004),
      );
      color = std.mix(color, HEART, std.saturate(0.5 - heart / pixel));
      return d.vec4f(color, 1);
    },
  });

  const words = text.create(root, font, {
    capacity: count * LABELS,
    length: 26,
    blend: pipelines.blend.over,
    // A label goes to the layer of its post, in post widths from the top left
    place: (position, offset, glyph) => {
      'use gpu';
      const layer = std.intdiv(glyph.label, LABELS);
      const at = d.vec2f(position.x + offset.x, position.y - offset.y);
      const clip = d.vec2f(at.x * 2 - 1, 1 - (at.y / POST.height) * 2);
      return d.vec4f(clip, std.select(d.f32(-9), d.f32(0.5), layer === passes.layer.$), 1);
    },
  });
  const labels: Record<number, { position: d.v3f; color: d.v4f }> = {};
  ANIMALS.forEach(({ name, says, likes }, which) => {
    const first = which * LABELS;
    const left = { align: 'left', baseline: 'alphabetic' } as const;
    words.write(first, name, { em: NAME.em, ...left });
    words.write(first + 1, says, { em: SAYS.em, ...left });
    words.write(first + 2, likes, { em: SAYS.em, align: 'right', baseline: 'alphabetic' });
    labels[first] = { position: d.vec3f(0.012, NAME.y, 0), color: d.vec4f(INK, 1) };
    labels[first + 1] = { position: d.vec3f(0.012, SAYS.y, 0), color: d.vec4f(QUIET, 1) };
    labels[first + 2] = { position: d.vec3f(0.915, NAME.y, 0), color: d.vec4f(INK, 1) };
  });
  LABEL.lines.forEach(({ line, y, em }, i) => {
    const label = LABEL.layer * LABELS + i;
    words.write(label, line, { em, baseline: 'alphabetic' });
    labels[label] = { position: d.vec3f(0.5, y, 0), color: d.vec4f(INK, 1) };
  });
  words.labels.patch(labels);
  printing.add(paint, words.drawing);

  const prints = root
    .createTexture({
      size: [SIZE.width, SIZE.height, count],
      format: FORMAT,
      mipLevelCount: 6,
    })
    .$usage('sampled', 'render');
  const view = prints.createView(d.texture2dArray(d.f32));
  const sampler = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    maxAnisotropy: 8,
  });

  return {
    /** Prints the posts. Call it once, after compiling. */
    bake() {
      const encoder = root.createCommandEncoder();
      printing.record(encoder);
      encoder.submit();
      prints.copyFrom(press.posts.output);
      prints.generateMipmaps();
      press.destroy();
    },
    /** Linear colour of post `which` at `at`, from its top left in post widths. */
    sample: (which: number, at: d.v2f, dx: d.v2f, dy: d.v2f) => {
      'use gpu';
      const scale = d.vec2f(1, 1 / POST.height);
      return std.textureSampleGrad(view.$, sampler.$, at * scale, which, dx * scale, dy * scale)
        .xyz;
    },
  };
}
export type Cards = ReturnType<typeof createCards>;
