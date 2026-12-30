// How the page of tiles leans: after the pointer, and aside for a shared screen

import type { Call } from './call.ts';
import type { Layout, Rect } from './layout.ts';
import type { Placing } from './page.ts';

/** The page while a screen is shared: its turn in radians, its zoom, and where it stands. */
const SHARED = {
  wide: { turn: 0.82, zoom: 0.46, at: 0.405, across: 0.575, down: 0.6 },
  tall: { turn: 0.8, zoom: 0.48, at: 0.452, across: 0.74, down: 0.4 },
};
/** From the page to a shared screen, in points. */
const GAP = 30;

export function createLean() {
  const lean = { yaw: 0, pitch: 0 };
  let placing: Placing = { yaw: 0, pitch: 0, zoom: 1, pivot: [0, 0], shift: [0, 0], eye: 1 };

  return {
    get placing() {
      return placing;
    },

    /** Leans the page on by `dt` toward `pointer`, given in pixels, or lets it drift. */
    update(
      dt: number,
      call: Call,
      { wide: across }: Layout,
      [width, height]: readonly [number, number],
      pointer: { readonly x: number; readonly y: number } | undefined,
    ) {
      const [px, py] = pointer ? [pointer.x / width - 0.5, pointer.y / height - 0.5] : [0, 0];
      const still = 1 - Math.exp(-5 * dt);
      const drift = pointer ? 0 : Math.sin((call.time * Math.PI) / 4) * 0.035;
      lean.yaw += (px * 0.26 + drift - lean.yaw) * still;
      lean.pitch += (py * 0.18 - lean.pitch) * still;
      const s = call.sharing;
      const { turn, zoom, at } = across ? SHARED.wide : SHARED.tall;
      const shake = call.shake * Math.sin(call.time * 47);
      const aside = 0.5 + 0.5 * s;
      const moved = 0.5 + (at - 0.5) * s;
      placing = {
        yaw: lean.yaw * (1 - s * 0.6) + (across ? turn * s : 0),
        pitch: lean.pitch * (1 - s * 0.6) + shake * 0.05 - (across ? 0 : turn * s),
        zoom:
          (1 - (Math.abs(lean.yaw) + Math.abs(lean.pitch)) * 0.25) * (1 + (zoom - 1) * s) +
          shake * 0.012,
        pivot: across ? [width * aside, height / 2] : [width / 2, height * aside],
        shift: across ? [width * moved, height / 2] : [width / 2, height * moved],
        eye: Math.max(width, height) * 1.6,
      };
    },

    /** Where a shared screen stands at the page's edge, sloped to face the viewer all the same. */
    screen(
      { wide: across, unit }: Layout,
      [width, height]: readonly [number, number],
    ): { readonly rect: Rect; readonly slope: readonly [number, number] } {
      const shared = across ? SHARED.wide : SHARED.tall;
      const turn = across ? placing.yaw : -placing.pitch;
      const w = (shared.across * width * (across ? Math.cos(turn) : 1)) / shared.zoom;
      const h = (shared.down * height * (across ? 1 : Math.cos(turn))) / shared.zoom;
      const gap = GAP * unit;
      return across
        ? { rect: { x: width + gap, y: (height - h) / 2, w, h }, slope: [Math.tan(turn), 0] }
        : { rect: { x: (width - w) / 2, y: height + gap, w, h }, slope: [0, Math.tan(turn)] };
    },
  };
}
