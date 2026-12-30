import { text, type Font, type SizeSource } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { linear } from './sheet.ts';

const [COUNT, OPEN, ASK, LOG] = [0, 1, 2, 3];
/** The widest count, `4 294 967 296`, in em. */
const COUNT_WIDTH = 6.5;

/** Where the disk and the words stand, in pixels and points, for a surface's shape. */
export function layoutOf({ width, height, pixelRatio = 1 }: SizeSource) {
  const wide = width / height > 1.2;
  if (wide) {
    const radius = Math.min(height * 0.462, width * 0.3);
    const middle = [width - radius - Math.min(height * 0.045, width * 0.03), height / 2] as const;
    const left = width * 0.04;
    const em = (middle[0] - radius - left - width * 0.025) / COUNT_WIDTH;
    return {
      wide,
      radius,
      middle,
      left: left / pixelRatio,
      top: height / 2 / pixelRatio,
      em: em / pixelRatio,
    };
  }
  const em = Math.min((width * 0.88) / COUNT_WIDTH, height * 0.09);
  const top = Math.max(height * 0.035, (height - width) * 0.12);
  const room = height - top - em * 3.75;
  const radius = Math.min(width * 0.475, room * 0.485);
  const middle = [width / 2, top + em * 3.75 + Math.min(room / 2, radius * 1.22)] as const;
  return {
    wide,
    radius,
    middle,
    left: width / 2 / pixelRatio,
    top: top / pixelRatio,
    em: em / pixelRatio,
  };
}

const spaced = (value: number) => String(value).replace(/\B(?=(\d{3})+$)/g, ' ');

/** The count of open tabs and the question under it. */
export function createHeadline(root: TgpuRoot, font: Font, format: GPUTextureFormat) {
  const encoded = !format.endsWith('-srgb');
  const heavy = root.createUniform(d.f32);
  const set = text.create(root, font, {
    capacity: 4,
    length: 48,
    place: text.screen,
    // Bolder than the shipped weight, by the rounded distance, which stays smooth away from the edge
    shade: ({ color, distance, round, label, reach }) => {
      'use gpu';
      const weight = std.min(std.select(heavy.$ * 0.35, heavy.$, label <= OPEN), reach - 1);
      const alpha = color.w * std.saturate(std.max(distance, round + weight) + 0.5);
      return d.vec4f(color.xyz * alpha, alpha);
    },
  });
  const tint = (hex: string) => {
    if (!encoded) return linear(hex);
    const at = (i: number) => Number.parseInt(hex.slice(i, i + 2), 16) / 255;
    return d.vec4f(at(1), at(3), at(5), 1);
  };
  const colors = [tint('#1b1730'), tint('#1b1730'), tint('#e2431d'), tint('#6f6257')];
  let written = '';

  return {
    drawing: set.drawing,
    /** Writes what changed. */
    update(size: SizeSource, open: number, flash: number, ask: string, log: string) {
      const key = `${size.width} ${size.height} ${open} ${flash.toFixed(2)} ${ask} ${log}`;
      if (key === written) return;
      written = key;
      const { wide, left, top, em } = layoutOf(size);
      const align = wide ? 'left' : 'center';
      const small = wide ? em * 0.4 : em * 0.36;
      const y = wide ? top - em * 1.6 : top;
      heavy.write(em * (size.pixelRatio ?? 1) * 0.021);
      const place = (label: number, line: string, points: number, at: number) => {
        set.write(label, line, {
          em: points,
          align,
          baseline: 'cap',
          tracking: label <= OPEN ? -0.025 : 0,
        });
        set.labels.patch({ [label]: { position: d.vec3f(left, at, 0), color: colors[label]! } });
      };
      // The count jumps and turns red as it changes
      place(COUNT, spaced(open), em * (1 + flash * 0.07), y - em * flash * 0.05);
      const [ink, red] = [colors[COUNT]!, colors[ASK]!];
      const hot = Math.min(1, flash * 2.2);
      const mixed = (i: 'x' | 'y' | 'z') => ink[i] + (red[i] - ink[i]) * hot;
      set.labels.patch({ [COUNT]: { color: d.vec4f(mixed('x'), mixed('y'), mixed('z'), 1) } });
      place(OPEN, 'tabs open', em, y + em * 1.08);
      place(ASK, ask, small, y + em * 2.24);
      place(LOG, log, small * 0.82, y + em * 2.24 + small * 1.7);
    },
  };
}
