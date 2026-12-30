// What a pointer touches: the storm, the marks on the plateau, the river, or the chat round them

import type { cameras, Surface } from '@typegpu/kit';
import type { Pointing } from '../contract.ts';
import type { Audio } from './audio.ts';
import { PLATEAU, riverAt } from './layout.ts';
import { cloudAt, type Show } from './show.ts';

/** How far a stroke moves, in shares of the shorter side, before it is more than a tap. */
const SLOP = 0.012;

export function createHands(options: {
  view: Pick<cameras.CpuView, 'rayAt'>;
  surface: Surface;
  show: Show;
  audio: Audio;
  /** Whether the storm is there to be touched. */
  stormy: () => boolean;
  /** Lightning, from a tap on the storm. */
  strike: () => void;
}): Pointing {
  const { view, surface, show, audio, stormy, strike } = options;
  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };

  /** Where the pointer passes `height`, which rises with the canyon. */
  const touch = (x: number, y: number, height: number) => {
    view.rayAt(x, y, ray);
    const t = (height * show.open - ray.origin[1]!) / ray.direction[1]!;
    return [
      ray.origin[0]! + ray.direction[0]! * t,
      ray.origin[2]! + ray.direction[2]! * t,
    ] as const;
  };
  /** Where it meets the river, which drops along the way. */
  const wade = (x: number, y: number) => {
    let at = touch(x, y, riverAt(0).lip);
    for (let i = 0; i < 4; i++) at = touch(x, y, riverAt(at[0]).lip + 0.1);
    return at;
  };
  const storm = (time = 0) => cloudAt(show.share, time);
  const onStorm = (x: number, y: number) => {
    const [headX, height, headZ] = storm();
    const [atX, atZ] = touch(x, y, height);
    return stormy() && Math.abs(atX - headX) < 1.2 && Math.abs(atZ - headZ) < 0.9;
  };

  /** A stroke scrubs once it has moved, as every tap begins as one, and not from a button. */
  const stroke = { x: 0, y: 0, storm: false, off: 0, scrubs: false, moved: false };

  return {
    press(x, y) {
      audio.wake();
      if (onStorm(x, y)) strike();
      else show.press(touch(x, y, PLATEAU), touch(x, y, 0), wade(x, y));
    },
    drag(x, y, start) {
      audio.wake();
      if (start) {
        const held = onStorm(x, y);
        const [headX, height] = storm();
        const off = held ? headX - touch(x, y, height)[0] : 0;
        const scrubs = held || !show.buttonAt(touch(x, y, PLATEAU), touch(x, y, 0));
        Object.assign(stroke, { x, y, storm: held, off, scrubs, moved: false });
      }
      const far = Math.hypot((x - stroke.x) * surface.width, (y - stroke.y) * surface.height);
      stroke.moved ||= far > SLOP * Math.min(surface.width, surface.height);
      if (!stroke.moved || !stroke.scrubs) return;
      show.drag((stroke.storm ? touch(x, y, storm()[1]) : wade(x, y))[0] + stroke.off);
    },
    end() {
      // A finger's first touch may only sound once it lifts
      audio.wake();
      show.release();
    },
  };
}
