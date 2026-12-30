import { readback } from '@typegpu/kit';
import { d, type TgpuRoot } from 'typegpu';
import { Body, HERE } from './bodies.ts';
import type { Meetings } from './meetings.ts';
import { COUNT } from './week.ts';

const HZ = 20;
/** The 32-bit words of a body, and where the ones read here are among them. */
const WORDS = d.sizeOf(Body) / 4;
const AFLOAT = d.memoryLayoutOf(Body, (body) => body.afloat).offset / 4;
const LIFE = d.memoryLayoutOf(Body, (body) => body.life).offset / 4;
const HEIGHT = d.memoryLayoutOf(Body, (body) => body.at.y).offset / 4;

export interface Event {
  readonly kind: 'loose' | 'gone' | 'landed';
  readonly meeting: number;
}

/** Hears from the GPU which meetings float and which are gone, for the board and the sounds. */
export function createNews(root: TgpuRoot, meetings: Meetings) {
  const states = readback.create(root, meetings.buffer, {
    bytes: true,
    hz: HZ,
    decode: (bytes) => {
      const floats = new Float32Array(bytes);
      const whole = new Uint32Array(bytes);
      return Array.from({ length: COUNT }, (_, i) => ({
        afloat: floats[i * WORDS + AFLOAT]! > 0.5,
        here: whole[i * WORDS + LIFE] === HERE,
        aloft: floats[i * WORDS + HEIGHT]! > 0.9,
      }));
    },
  });
  let known: ReturnType<typeof states.take>;
  let latest = { afloat: 0, here: COUNT };

  return {
    get latest() {
      return latest;
    },
    /** What happened since the last frame. */
    take(): Event[] {
      const now = states.take();
      if (!now) return [];
      const events: Event[] = [];
      now.forEach((state, meeting) => {
        const before = known?.[meeting];
        if (!before) return;
        if (state.here && state.afloat && !before.afloat) events.push({ kind: 'loose', meeting });
        if (!state.here && before.here) events.push({ kind: 'gone', meeting });
        if (before.aloft && !state.aloft && !state.afloat) events.push({ kind: 'landed', meeting });
      });
      known = now;
      latest = {
        afloat: now.filter(({ afloat, here }) => afloat && here).length,
        here: now.filter(({ here }) => here).length,
      };
      return events;
    },
    capture: states.capture,
  };
}
