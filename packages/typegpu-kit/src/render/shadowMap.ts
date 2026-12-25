import type { Part } from '../bindings.ts';
import * as cameras from '../cameras.ts';
import { onSettle, type Frame, type Outcome } from '../frames.ts';
import type { Inject } from '../inject.ts';
import * as passes from '../passes.ts';
import type { Drawn } from '../passes.ts';
import * as pipelines from '../pipelines.ts';
import { untimedFrame } from '../profiler.ts';
import type { RowId } from '../table.ts';
import * as targets from '../targets.ts';
import { d, type TgpuCommandEncoder, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { mat4 } from 'wgpu-matrix';
import { shadowMap } from './shared.ts';

/** Configures the depth map of any shadow. */
export interface MapOptions {
  /** Allows `setSize` when you share the map through `part`. Default false. */
  readonly resizable?: boolean;
  /**
   * Sets the number of comparisons per shaded point to 1, 4 or 9. Each comparison filters four
   * texels. Default 4.
   */
  readonly filter?: 1 | 4 | 9;
  /** Sets the depth format of the map. Default `'depth16unorm'`. */
  readonly format?: 'depth16unorm' | 'depth24plus' | 'depth32float';
  /**
   * Offsets depth written by caster pipelines to prevent self-shadowing. `constant` uses steps
   * of the depth format, and `slope` scales the depth slope. Default `{ constant: 2, slope: 2
   * }`.
   */
  readonly bias?: { readonly constant?: number; readonly slope?: number };
  /**
   * Moves a shaded point along its normal before comparison, in texels there. This prevents shadow
   * acne on surfaces facing away from the light. Default 1.
   */
  readonly lift?: number;
  /**
   * Turns the shadow on or off, read at every `record`. While off, it records no depth pass and
   * every point is lit. The map and pipelines stay allocated. Default always on.
   * @cpu
   */
  readonly enabled?: () => boolean;
}

interface Resizable {
  readonly part: Part;
  setSize(size: number): void;
}
/** Adds `part` and `setSize` to a shadow whose options set `resizable`. */
export type Sized<O> = O extends { resizable: true } ? Resizable : {};

/**
 * The members shadows share: they draw depth from a light into layers of a map, with casters that
 * `add` builds with depth bias.
 */
export interface ShadowPasses extends Disposable {
  /** Builds a caster's depth pipeline with the shadow's bias and returns its draw methods. */
  add<V extends passes.Drawing['Vertex'], S>(drawing: passes.Drawing<V, S>): Drawn;
  add<S, X>(drawing: passes.Compound<S, X>): Drawn;
  /** Reports whether `record` draws this frame, from the `enabled` option. */
  readonly enabled: boolean;
  /** Reports how many layers the map has. */
  readonly layers: number;
  /** Gives the width and height of each layer of the map in texels. */
  readonly size: number;
  /** Fills the shadow readers for a pipeline that samples this map. */
  inject(): Inject;
  /** Compiles the casters' pipelines. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /** Destroys the casters `add` built and frees their map. */
  destroy(): void;
}

/** Chooses what draws this frame, a cascade of the sun's shadow or a light, for `prepare` or `record`. */
export interface Redraw<T> {
  /**
   * Chooses which cascades or lights draw their layers this frame. One it skips keeps the layers it
   * drew last, so still casters under a still light can skip. It still draws until a frame with it
   * submits, when its place changes, and after a frame with `enabled` false, so `() => false` draws
   * casters that never move once. A bare encoder counts as submitted. Default all of them.
   * @cpu
   */
  readonly redraw?: ((which: T) => boolean) | undefined;
}

/** Configures one frame's `record` of a shadow. */
export interface RecordOptions<T> extends Omit<passes.BeginOptions<never>, 'layer'>, Redraw<T> {}

/** What `place` fills for every group of layers. */
export interface Placing {
  /** The uniform's memory, as floats and as words. */
  readonly floats: Float32Array;
  readonly words: Uint32Array;
  /** Holds the view of each layer. */
  readonly views: cameras.LayeredCamera;
  /** Takes how many of its layers each group draws, 0 for none. */
  readonly used: Uint8Array;
  readonly size: number;
}

interface ShadowMapOptions<S extends d.AnyWgslData, T> extends Omit<MapOptions, 'lift' | 'filter'> {
  readonly size: number;
  /** Throws for a size the filter can't work with. */
  readonly fits?: (size: number) => void;
  /** Names the pass and the map. */
  readonly label: string;
  /** Counts the cascades or lights, whose layers draw together. */
  readonly groups: number;
  /** Counts the most layers a group draws. */
  readonly each: number;
  /** Holds what shading reads: `head` floats for all, then `stride` for each group. */
  readonly uniform: TgpuUniform<S>;
  readonly head?: number;
  readonly stride: number;
  /** Returns what `redraw` knows a group as. */
  readonly nameOf: (group: number) => T;
  /** Fills `into` for this frame, with nothing in use unless `on`. */
  place(into: Placing, on: boolean): void;
}

const IDENTITY = /* @__PURE__ */ mat4.identity();
/** Puts every point behind the eye, so culling keeps nothing in an unused layer. */
const NOWHERE = /* @__PURE__ */ new Float32Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1]);
const ALL: RecordOptions<unknown> = Object.freeze({});

const checkSize = (root: TgpuRoot, size: number) => {
  const largest = root.device.limits.maxTextureDimension2D;
  if (!Number.isInteger(size) || size < 1 || size > largest) {
    throw new RangeError(
      `A shadow's size is a whole number of texels up to ${largest}, got ${size}.`,
    );
  }
};

export const checkFilter = (filter: number, lift: number) => {
  if (![1, 4, 9].includes(filter)) {
    throw new RangeError(`A shadow's filter is 1, 4 or 9 comparisons, got ${filter}.`);
  }
  if (!(lift >= 0 && Number.isFinite(lift))) {
    throw new RangeError(`A shadow's lift is 0 or more texels, got ${lift}.`);
  }
};

export function comparison(root: TgpuRoot) {
  const sampler = root
    .createComparisonSampler({ compare: 'less', magFilter: 'linear', minFilter: 'linear' })
    .$name('shadowSampler');
  root.unwrap(sampler);
  return sampler;
}

/**
 * Makes the square depth map that a light draws casters into, one layer per view, and a uniform that
 * places the layers. Layers draw in groups, a cascade of the sun or all the sides of one lamp, and
 * a group whose place and casters stay still can keep what it drew.
 */
export function createShadowMap<S extends d.AnyWgslData, T>(
  root: TgpuRoot,
  options: ShadowMapOptions<S, T>,
) {
  const {
    uniform,
    groups,
    each,
    label,
    head = 0,
    stride,
    nameOf,
    place,
    fits,
    bias = {},
  } = options;
  const { format = 'depth16unorm', enabled = () => true } = options;
  let { size } = options;
  fits?.(size);
  checkSize(root, size);

  const layers = groups * each;
  const map = targets.create(
    root,
    {
      get width() {
        return size;
      },
      get height() {
        return size;
      },
    },
    { depth: { format, sampled: true, layers } },
  );
  map.fit();
  const sampled = () => map.depth.output.createView(d.textureDepth2dArray()).$name(label);
  const texture = { output: sampled() };
  const part = options.resizable ? shadowMap.bind({ map: texture }) : undefined;

  /**
   * The layers that draw, which culling and recording follow while `selected`: picked by `prepare`
   * for the next `record`, or by `record` itself. Culling covers every layer otherwise.
   */
  const picked = new Uint8Array(layers);
  let selected = false;
  /** Set when a group moves after `prepare`, so culling followed layers that `record` picks anew. */
  let stale = false;
  /** Counts the places each group has had, and which one its layers and the open frame drew. */
  const places = new Uint32Array(groups).fill(1);
  const drawn = new Uint32Array(groups);
  const recorded = new Uint32Array(groups);

  const views = cameras.layered(root, layers);
  const into = passes.create(root, {
    depth: map.depth,
    camera: views,
    bias: { constant: bias.constant ?? 2, slope: bias.slope ?? 2 },
    enabled,
    active: (layer) => !selected || picked[layer] === 1,
    label,
  });

  const memory = new ArrayBuffer(d.sizeOf(uniform.buffer.dataType));
  const words = new Uint32Array(memory);
  const written = new Uint32Array(words.length);
  const placing: Placing = {
    floats: new Float32Array(memory),
    words,
    views,
    used: new Uint8Array(groups),
    get size() {
      return size;
    },
  };

  const moved = (group: number) => {
    places[group]++;
    stale ||= selected;
    selected = false;
  };

  /** Places every group and uploads the places when any changed. */
  const update = () => {
    const on = enabled();
    placing.used.fill(0);
    place(placing, on);
    for (let k = 0; k < groups; k++) {
      // Casters may move while nothing draws them
      if (!on) moved(k);
      for (let f = placing.used[k]; f < each; f++) views.write(k * each + f, IDENTITY, NOWHERE);
    }
    let same = true;
    for (let i = 0; i < words.length; i++) {
      if (words[i] === written[i]) continue;
      written[i] = words[i];
      same = false;
      for (let k = 0; k < groups; k++) {
        if (i < head || Math.floor((i - head) / stride) === k) moved(k);
      }
    }
    if (!same) uniform.buffer.write(memory);
  };

  const choose = (redraw: Redraw<T>['redraw']) => {
    update();
    for (let k = 0; k < groups; k++) {
      const used = placing.used[k];
      const draws = used > 0 && (drawn[k] !== places[k] || !redraw || redraw(nameOf(k)));
      for (let f = 0; f < each; f++) picked[k * each + f] = draws && f < used ? 1 : 0;
    }
  };

  const settle = (outcome: Outcome) => {
    for (let k = 0; k < groups; k++) {
      if (outcome === 'submitted' && recorded[k]) drawn[k] = recorded[k];
      recorded[k] = 0;
    }
  };

  const destroy = () => {
    into.destroy();
    map.destroy();
  };
  update();

  return {
    uniform,
    used: placing.used,
    update,
    /** Holds the map, for shaders. */
    depth: {
      get $() {
        return part ? part.$.map : texture.output.$;
      },
    },

    handle: {
      add: (drawing: never): Drawn => into.add(drawing),

      get size() {
        return size;
      },

      get enabled() {
        return enabled();
      },

      layers,

      prepare(given: Redraw<T> = ALL) {
        choose(given.redraw);
        selected = true;
        stale = false;
      },

      /** Returns whether a layer drew, and so whether it wrote the start of `timestampWrites`. */
      record(
        frame: Frame | TgpuCommandEncoder,
        casters: Drawn | readonly Drawn[],
        given: RecordOptions<T> = ALL,
      ) {
        if (selected) update();
        if (!selected) choose(given.redraw);
        const draws = picked.includes(1);
        if (draws) {
          for (let k = 0; k < groups; k++) {
            if (!picked[k * each]) continue;
            drawn[k] = 0;
            recorded[k] = stale ? 0 : places[k];
          }
          onSettle(frame, settle);
          selected = true;
          try {
            into.record(frame, casters, given);
          } finally {
            selected = false;
          }
        } else if (given.timestampWrites) untimedFrame(frame, given.timestampWrites);
        selected = false;
        stale = false;
        return draws;
      },

      ...(part && {
        part,
        setSize(next: number) {
          if (next === size) return;
          fits?.(next);
          checkSize(root, next);
          size = next;
          map.fit();
          texture.output = sampled();
          for (let k = 0; k < groups; k++) moved(k);
          update();
        },
      }),

      initAsync: (compile: pipelines.Compile = pipelines.compile) => into.initAsync(compile),

      destroy,
      [Symbol.dispose]: destroy,
    },
  };
}

/** Marks a shadow cast by no light. */
export const NO_SLOT = 0xffffffff;

interface LightShadowsOptions<S extends d.WgslStruct<{ slot: d.U32 }>> extends Omit<
  ShadowMapOptions<S, RowId>,
  'groups' | 'uniform' | 'head' | 'stride' | 'nameOf' | 'place'
> {
  /** Sets how many lights cast at once, each with `each` layers. */
  readonly count: number;
  /** Describes one light's shadow in the uniform array, with a `slot` written here. */
  readonly Shadow: S;
  readonly lights: { has(id: RowId): boolean; slotOf(id: RowId): number };
  /**
   * Places the shadow of `id`, writing all of its uniform but the slot from word `at` and a view per
   * layer from `first`. Returns how many layers it uses, or 0 for a light that lights nothing.
   */
  place(id: RowId, at: number, first: number, into: Placing): number;
}

/** Makes the shadows that `cast` gives to lights of a table, for lamps and area lights. */
export function createLightShadows<S extends d.WgslStruct<{ slot: d.U32 }>>(
  root: TgpuRoot,
  options: LightShadowsOptions<S>,
) {
  const { count, each, Shadow, lights, place, label } = options;
  const casting: (RowId | undefined)[] = Array.from({ length: count }, () => undefined);
  const stride = d.sizeOf(Shadow) / 4;
  const slotAt = d.memoryLayoutOf(Shadow, (shadow) => shadow.slot).offset / 4;

  const map = createShadowMap(root, {
    ...options,
    groups: count,
    uniform: root.createUniform(d.arrayOf(Shadow, count)),
    stride,
    nameOf: (k): RowId => casting[k]!,
    place(into, on) {
      for (let k = 0; k < count; k++) {
        const held = casting[k];
        if (held === undefined || !lights.has(held)) casting[k] = undefined;
        else if (on) into.used[k] = place(held, k * stride, k * each, into);
        into.words[k * stride + slotAt] = into.used[k] > 0 ? lights.slotOf(held!) : NO_SLOT;
      }
    },
  });

  const handle = Object.assign(map.handle, {
    count,

    cast(ids: readonly RowId[]) {
      if (ids.length > count) {
        throw new RangeError(
          `There are ${count} ${label}s, so ${ids.length} lights can't cast at once.`,
        );
      }
      // Indexed loops keep a call each frame free of allocations
      for (let i = 0; i < ids.length; i++) lights.slotOf(ids[i]);
      for (let k = 0; k < count; k++) {
        const held = casting[k];
        if (held !== undefined && !ids.includes(held)) casting[k] = undefined;
      }
      for (let i = 0; i < ids.length; i++) {
        if (!casting.includes(ids[i])) casting[casting.indexOf(undefined)] = ids[i];
      }
    },
  });
  return { ...map, handle };
}
