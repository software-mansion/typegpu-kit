// Finds the keys under the pointer on the GPU, against the heights that the caps have, so a finger
// on a raised key presses that key and not the one behind it

import { cameras } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { Board, CAP, cellAt } from './board.ts';
import type { Cells } from './cells.ts';

const Pointer = d.struct({
  origin: d.vec3f,
  way: d.vec3f,
  /** 0 with no pointer over the board, 1 for one that hovers and 2 for one that is down. */
  state: d.u32,
  /** Whether this is the first frame of a stroke, or of a hover. */
  fresh: d.u32,
});

/** What the pointer does to the board. */
export const Stroke = d.struct({
  /** Where it was in the last frame and is now, across the board and down it. */
  last: d.vec2f,
  here: d.vec2f,
  state: d.u32,
  /** Where strokes began, how long ago in seconds, and whether they still count. */
  began: d.vec2f,
  age: d.f32,
});

const STEPS = 28;
/** The highest any cap may stand. */
const HIGHEST = 5;

export function createTouch(
  root: TgpuRoot,
  options: {
    readonly board: TgpuUniform<typeof Board>;
    readonly cells: Cells;
  },
) {
  const { board, cells } = options;
  const { heights, slotOf } = cells;
  const pointer = root.createUniform(Pointer);
  const stroke = root.createMutable(Stroke, {
    last: d.vec2f(),
    here: d.vec2f(),
    state: 0,
    began: d.vec2f(),
    age: 100,
  });

  const find = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const ray = pointer.$;
    const before = Stroke(stroke.$);
    stroke.$.age = before.age + board.$.dt;
    stroke.$.state = ray.state;
    if (ray.state === 0) return;

    // Down through the caps in even steps of height, then to the plane of the key it met
    const slope = ray.way.xz / ray.way.y;
    const over = ray.origin.xz - slope * ray.origin.y;
    let level = d.f32(CAP);
    for (let i = d.u32(0); i < STEPS; i++) {
      const y = std.mix(d.f32(HIGHEST), 0, d.f32(i) / STEPS);
      if (heights.$[slotOf(cellAt(over + slope * y))] + CAP > y) {
        level = y;
        break;
      }
    }
    const at = over + slope * level;
    if (ray.fresh === 1) {
      stroke.$.last = d.vec2f(at);
      if (ray.state === 2) {
        stroke.$.began = d.vec2f(at);
        stroke.$.age = 0;
      }
    } else {
      stroke.$.last = d.vec2f(before.here);
    }
    stroke.$.here = d.vec2f(at);
  });
  const finding = root.createComputePipeline({ compute: find });

  const ray = { origin: [0, 0, 0], direction: [0, 0, 1] };
  const written = { origin: d.vec3f(), way: d.vec3f(), state: 0, fresh: 0 };
  let place: readonly [number, number] | undefined;
  let down = false;
  let fresh = true;

  return {
    stroke: stroke.buffer.as('readonly'),
    /** Whether a finger or a button is down. */
    get down() {
      return down;
    },

    /** Moves the pointer to a point of the surface. */
    move(x: number, y: number, pressed: boolean, start = false) {
      if (!place || start || pressed !== down) fresh = true;
      place = [x, y];
      down = pressed;
    },
    lift() {
      down = false;
      place = undefined;
    },

    /** Finds the keys for this frame, as `view` sees them. */
    record(pass: TgpuComputePass, view: cameras.CpuView) {
      written.state = place ? (down ? 2 : 1) : 0;
      written.fresh = fresh ? 1 : 0;
      if (place) {
        view.rayAt(place[0], place[1], ray);
        written.origin = d.vec3f(...(ray.origin as [number, number, number]));
        written.way = d.vec3f(...(ray.direction as [number, number, number]));
        fresh = false;
      }
      pointer.write(written);
      finding.with(pass).dispatchWorkgroups(1);
    },
  };
}

export type Touch = ReturnType<typeof createTouch>;
