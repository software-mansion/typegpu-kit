// Where each tile lies on the page: one large and the rest beside or below it, or all alike

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface Layout {
  readonly tiles: readonly Rect[];
  /** Points to pixels, for type and gaps. */
  readonly unit: number;
  /** The heights of the bars over and under the tiles. */
  readonly top: number;
  readonly foot: number;
  readonly wide: boolean;
}

/** Splits `area` into rows of `counts` tiles. */
const rows = (area: Rect, counts: readonly number[], gap: number): Rect[] => {
  const h = (area.h - gap * (counts.length - 1)) / counts.length;
  return counts.flatMap((count, row) => {
    const w = (area.w - gap * (count - 1)) / count;
    return Array.from({ length: count }, (_, i) => ({
      x: area.x + i * (w + gap),
      y: area.y + row * (h + gap),
      w,
      h,
    }));
  });
};

/** Lays out `count` tiles, `hero` the largest, or alike when it is -1. */
export function layOut(
  count: number,
  hero: number,
  width: number,
  height: number,
  pixelRatio: number,
): Layout {
  const wide = width > height * 0.95;
  const points = Math.min(width, height) / pixelRatio;
  const unit = pixelRatio * Math.min(Math.max(points / 800, wide ? 0.4 : 0.52), 1.8);
  const gap = 12 * unit;
  const top = height < 260 * pixelRatio ? gap : 52 * unit;
  const foot = height < 260 * pixelRatio ? gap : (wide ? 76 : 132) * unit;
  const area = { x: gap, y: top, w: width - gap * 2, h: height - top - foot };

  if (hero < 0) {
    const across = wide ? Math.ceil(count / 2) : 2;
    const counts = Array.from({ length: Math.ceil(count / across) }, () => across);
    return { tiles: rows(area, counts, gap), unit, top, foot, wide };
  }

  const others = Array.from({ length: count }, (_, i) => i).filter((i) => i !== hero);
  const share = wide ? 0.63 : 0.52;
  const main = wide
    ? { ...area, w: area.w * share - gap / 2 }
    : { ...area, h: area.h * share - gap / 2 };
  const rest = wide
    ? { ...area, x: area.x + area.w * share + gap / 2, w: area.w * (1 - share) - gap / 2 }
    : { ...area, y: area.y + area.h * share + gap / 2, h: area.h * (1 - share) - gap / 2 };
  const split = rows(rest, wide && rest.w > rest.h * 1.4 ? [3, 2] : wide ? [2, 2, 1] : [3, 2], gap);
  const tiles: Rect[] = Array.from({ length: count }, () => main);
  others.forEach((member, i) => (tiles[member] = split[i]!));
  return { tiles, unit, top, foot, wide };
}
