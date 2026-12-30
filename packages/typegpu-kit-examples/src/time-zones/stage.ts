// Where everything on the page goes, in pixels from the top left, for any shape of screen

import { CAST } from './cast.ts';
import { COUNT, VIEW } from './window.ts';

export interface Box {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

export interface Stage {
  /** Pixels per point of the design, which is 1280 by 800 or 390 by 844. */
  readonly scale: number;
  readonly wide: boolean;
  readonly panes: readonly (Box & { readonly unit: number; readonly side: number })[];
  /** The caption plate's height. */
  readonly plate: number;
  /** The nine rows of the calendar. */
  readonly bar: Box;
  readonly button: Box;
  readonly title: {
    readonly x: number;
    readonly y: number;
    readonly em: number;
    readonly wrap: number;
  };
  readonly count: { readonly x: number; readonly y: number; readonly em: number };
  readonly note: {
    readonly x: number;
    readonly y: number;
    readonly em: number;
    readonly wrap: number;
  };
}

export function stageOf(width: number, height: number): Stage {
  const wide = width > height * 1.05;
  const scale = wide ? Math.min(width / 1280, height / 800) : Math.min(width / 390, height / 700);
  const s = (n: number) => n * scale;
  const margin = s(wide ? 28 : 14);
  const column = wide ? s(236) : 0;
  const barHeight = s(wide ? 92 : 84);
  const bar: Box = {
    x: margin + s(wide ? 82 : 26),
    y: height - margin - barHeight - s(wide ? 2 : 4),
    width: width - margin * 2 - s(wide ? 82 : 26),
    height: barHeight,
  };
  const top = wide ? margin : margin + s(118);
  const left = margin + (wide ? column + s(22) : 0);
  const gap = s(wide ? 10 : 6);
  const across = (width - margin - left - gap * 2) / 3;
  const down = (bar.y - s(wide ? 30 : 34) - top - gap * 2) / 3;
  const plate = s(wide ? 32 : 36);
  // The person fits the pane whichever way it is short
  const unit = Math.min(down / VIEW.tall, across / 2.05);
  // A narrow pane has no room beside its person
  const lean = across > unit * 3.2 ? Math.min(0.62, (across / unit / 2) * 0.27) : 0.1;
  const panes = Array.from({ length: COUNT }, (_, i) => ({
    x: left + (i % 3) * (across + gap),
    y: top + Math.floor(i / 3) * (down + gap),
    width: across,
    height: down,
    unit,
    side: CAST[i]!.sits === 'right' ? lean : -lean,
  }));
  if (wide) {
    const foot = bar.y - s(30);
    return {
      scale,
      wide,
      panes,
      plate,
      bar,
      button: { x: margin, y: foot - s(46), width: column, height: s(46) },
      title: { x: margin, y: margin + s(2), em: s(40), wrap: column + s(12) },
      count: { x: margin - s(8), y: margin + s(372), em: s(212) },
      note: { x: margin, y: foot - s(112), em: s(16), wrap: column },
    };
  }
  return {
    scale,
    wide,
    panes,
    plate,
    bar,
    button: { x: margin, y: margin + s(70), width: s(168), height: s(36) },
    title: { x: margin, y: margin, em: s(25), wrap: s(235) },
    count: { x: width - margin - s(108), y: margin + s(72), em: s(98) },
    note: { x: margin + s(178), y: margin + s(82), em: s(12), wrap: s(80) },
  };
}
