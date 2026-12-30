// Finds the keys under the pointer on the GPU, against the heights that the caps have, so a finger
// on a raised key presses that key and not the one behind it

import { cameras } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { Board, CAP, cellAt, TEXELS } from './board.ts';
import type { Cells } from './cells.ts';
import type { Picture } from './picture.ts';

const Pointer = d.struct({
  origin: d.vec3f,
  way: d.vec3f,
  /**
   * 0 with no pointer over the board, 1 for one that hovers, 2 for one that is down, and 3 for
   * something in the picture that types at `origin`.
   */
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
  /** What lies under it. */
  matter: d.u32,
  /** Where strokes began, how long ago in seconds, and whether they still count. */
  began: d.vec2f,
  age: d.f32,
});

/** Something in the picture that types: whether it does, and where on the board. */
export interface Typist {
  types: boolean;
  x: number;
  z: number;
}

type V3 = [number, number, number];

const STEPS = 64;
/** The highest any cap may stand. */
const HIGHEST = 14;

export function createTouch(
  root: TgpuRoot,
  options: {
    readonly board: TgpuUniform<typeof Board>;
    readonly cells: Cells;
    readonly picture: Picture;
  },
) {
  const { board, cells, picture } = options;
  const { heights, slotOf } = cells;
  const pointer = root.createUniform(Pointer);
  const stroke = root.createMutable(Stroke, {
    last: d.vec2f(),
    here: d.vec2f(),
    state: 0,
    matter: 0,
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
    for (let i = d.u32(0); i < STEPS && ray.state < 3; i++) {
      const y = std.mix(d.f32(HIGHEST), 0, d.f32(i) / STEPS);
      if (heights.$[slotOf(cellAt(over + slope * y))] + CAP > y) {
        level = y;
        break;
      }
    }
    const at = std.select(over + slope * level, ray.origin.xz, ray.state === 3);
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
    const texel = std.clamp(
      d.vec2i((at - d.vec2f(board.$.origin)) * TEXELS),
      d.vec2i(),
      board.$.size * TEXELS - 1,
    );
    stroke.$.matter = d.u32(std.textureLoad(picture.view.$, texel, 0).x + 0.5);
  });
  const finding = root.createComputePipeline({ compute: find });

  const ray: { origin: V3; direction: V3 } = { origin: [0, 0, 0], direction: [0, -1, 0] };
  const written = { origin: ray.origin, way: ray.direction, state: 0, fresh: 0 };
  let place: readonly [number, number] | undefined;
  let down = false;
  let fresh = true;

  return {
    stroke: stroke.buffer.as('readonly'),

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

    /**
     * Finds the keys for this frame, as `view` sees them. While nobody draws, `typist` is what in
     * the picture types, if anything does.
     */
    step(pass: TgpuComputePass, view: cameras.CpuView, typist: Typist) {
      const types = !down && typist.types;
      const before = written.state;
      written.state = types ? 3 : place ? (down ? 2 : 1) : 0;
      // The pointer and the typist never carry on each other's strokes
      written.fresh = fresh || before === 0 || (before === 3) !== types ? 1 : 0;
      fresh = false;
      if (types) {
        ray.origin[0] = typist.x;
        ray.origin[2] = typist.z;
      } else if (place) {
        view.rayAt(place[0], place[1], ray);
      }
      pointer.write(written);
      finding.with(pass).dispatchWorkgroups(1);
    },
  };
}

export type Touch = ReturnType<typeof createTouch>;
