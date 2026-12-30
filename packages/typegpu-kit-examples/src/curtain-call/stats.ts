import { cameras, clock, passes, text, type Font } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { HOOKS } from './hooks.ts';
import { SOLVER } from './rig.ts';
import { COUNT, type Layout } from './layout.ts';
import { box } from './light.ts';

const NAMES = 0;
const FIGURES = 1;
/** Half the panel's size in world units, and its place from the window's upper left corner. */
const HALF = d.vec2f(0.64, 0.305);
const INSET = 0.07;
/** Height of a line of its text, in ems. */
const LEADING = 1.5;
/** Seconds between the counts the panel shows, so they can be read. */
const PATIENCE = 0.5;

const Panel = d.struct({ middle: d.vec3f, shown: d.f32 });
const Corner = d.struct({ position: d.vec4f, local: d.vec2f });

/** A number as the docs write it, with spaces between thousands. */
const spaced = (value: number) => String(value).replace(/\B(?=(\d{3})+$)/g, ' ');

/** What the panel tells of a frame. */
interface Now {
  readonly buffering: boolean;
  /** Whether it came later than the cloth can catch up with at once. */
  readonly late: boolean;
  /** Share of the hooks that hold. */
  readonly hooked: number;
}

/** The panel every video player hides: what the solver does, and what it has dropped. */
export function createStats(root: TgpuRoot, font: Font, batches: number) {
  const panel = root.createUniform(Panel);
  const lines = text.create(root, font, {
    capacity: 2,
    length: 160,
    place: (position, offset) => {
      'use gpu';
      return cameras.toClip(position + d.vec3f(offset, 0));
    },
    shade: (fragment) => {
      'use gpu';
      const fill = std.saturate(fragment.distance + 0.5) * fragment.color.w * panel.$.shown;
      return d.vec4f(fragment.color.xyz * fill, fill);
    },
    label: 'stats',
  });

  const card = passes.drawing({
    label: 'stats panel',
    draw: (pass) => pass.draw(6),
    Vertex: Corner,
    at: (vertex) => {
      'use gpu';
      const x = std.select(d.f32(-1), d.f32(1), vertex === 1 || vertex === 2 || vertex === 4);
      const y = std.select(d.f32(-1), d.f32(1), vertex === 2 || vertex === 4 || vertex === 5);
      const local = d.vec2f(x, y) * HALF * std.step(0.01, panel.$.shown);
      return Corner({
        position: cameras.toClip(panel.$.middle + d.vec3f(local, 0)),
        local,
      });
    },
    blend: {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    },
    depthStencil: { depthWriteEnabled: false, depthCompare: 'always' },
    pixelOf: ({ local }) => {
      'use gpu';
      const far = box(local, HALF, 0.03);
      const cover = std.saturate(0.5 - far / std.fwidth(local.x)) * panel.$.shown * 0.86;
      return d.vec4f(d.vec3f(0.006, 0.004, 0.007) * cover, cover);
    },
  });

  let shown = 0;
  let waited = PATIENCE;
  let frames = 0;
  /** Frames later than the cloth can catch up with at once. */
  let late = 0;
  const style = { em: 0.054, leading: LEADING, align: 'left', baseline: 'middle' } as const;

  return {
    drawings: [card, (pass: passes.Pass) => lines.drawing(pass)] as const,

    fit(layout: Layout) {
      const left = -layout.window[0] + INSET;
      const middle = d.vec3f(left + HALF.x, layout.window[1] - INSET - HALF.y, 0.3);
      panel.patch({ middle });
      lines.labels.patch({
        [NAMES]: {
          position: d.vec3f(left + 0.05, middle.y, 0.3),
          color: d.vec4f(0.62, 0.55, 0.5, 1),
        },
        [FIGURES]: {
          position: d.vec3f(left + 0.36, middle.y, 0.3),
          color: d.vec4f(0.95, 0.89, 0.78, 1),
        },
      });
      lines.write(NAMES, 'Velvet\nHeld\nSolver\nStrain\nHooks\nFrames\nBuffering', style);
    },

    /** Shows or hides the panel, and counts what it says. */
    update(open: boolean, dt: number, dye: string, now: Now) {
      shown += ((open ? 1 : 0) - shown) * clock.ease(dt, 14);
      if (shown < 0.01) {
        shown = 0;
        waited = PATIENCE;
        frames = 0;
      }
      panel.patch({ shown });
      if (!open) return;
      frames++;
      if (now.late) late++;
      waited += dt;
      if (waited < PATIENCE) return;
      // Opened just now, it has only this frame to go by
      const rate = frames > 1 ? Math.round(frames / waited) : Math.round(1 / Math.max(dt, 1e-3));
      waited = frames = 0;
      lines.write(
        FIGURES,
        [
          `${spaced(COUNT)} ${dye} threads`,
          `${spaced(SOLVER.constraints)} ways`,
          `XPBD, ${batches} batches x ${SOLVER.substeps} x ${SOLVER.rate} Hz`,
          now.hooked < 1 ? 'white: too much' : 'blue to white, as it pulls',
          `${Math.round(now.hooked * HOOKS * 2)} of ${HOOKS * 2}`,
          `${rate} a second, ${late} late`,
          now.buffering ? 'someone is moving a table' : 'none',
        ].join('\n'),
        style,
      );
    },
  };
}
