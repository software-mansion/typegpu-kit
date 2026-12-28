/**
 * This module animates skinned models by computing pose joints on the GPU each frame. It bakes
 * skin clips into a buffer. Each pose plays a clip or a line of clips on its base, blends from the
 * preceding one, and plays up to three layers over it, each masked to some joints and replacing or
 * adding. Vertices follow those joints through `skinned`, in an instance kind's `deform` or a vertex
 * function of your own, and read last frame's in code compiled with `history.previously`.
 *
 * @module
 * @injects definition every pose's joints, which `skinned` reads, and the
 * plays the verbs write, for a pipeline piped `figures.inject()`
 * @binds 1 storage, 2 uniform: a skinned vertex, every pose's joints, the poses' slots and the
 * clock that says which half of the joints to read
 * @binds 2 storage, 2 uniform: `jointPosition` or `jointMatrix`, every pose's joints, the joints'
 * binds, the poses' slots and the clock
 * @binds 2 storage, 2 uniform: a kernel calling `play`, `once`, `stop`, `mix`, `weigh`, `pace`
 * or `seconds`, the plays, the clips, the clock and the poses' slots
 * @owns a table, 4 buffers, a uniform, a pipeline: the plays, the clips' keys and spans, the joints'
 * parents, binds, inverse binds and masks, every pose's joints in two halves, the clock, and the
 * kernel that finds them
 * @records `animate(target, time)` once a frame in a compute pass, after the kernels that call the
 * verbs and before the passes that draw the poses: it uploads what changed and finds every pose's
 * joints.
 */

import * as pipelines from '../pipelines.ts';
import * as table from '../table.ts';
import { encoderOf, type Frame } from '../frames.ts';
import { temporal } from '../history.ts';
import { unfilled, type Inject } from '../inject.ts';
import { type RowId } from '../table.ts';
import {
  d,
  std,
  tgpu,
  type TgpuCommandEncoder,
  type TgpuComputePass,
  type TgpuRoot,
} from 'typegpu';
import { mat4d, quatd } from 'wgpu-matrix';
import { gapsOf, valueAt, type ClipData } from './clips.ts';
import { Placement, Sphere } from './meshPool.ts';
import { PoseTime, jointCount, jointHalf, Playing, Pose, poseJoints, Track } from './skinning.ts';
import { inverted, jointNamed, type SkinData } from './skins.ts';

export { Placement } from './meshPool.ts';
export { around, posed, skinMatrix, skinned, skinnedPosition } from './skinning.ts';

/** These options describe a layer played over the base. */
export interface LayerOptions {
  /**
   * Names the joints whose subtrees the layer moves, such as `['spine_02']` for the upper body.
   * Throws for a name the skin lacks. Default every joint.
   */
  readonly joints?: readonly string[];
  /**
   * Adds how the layer's clip differs from its first key to the pose beneath, rather than
   * replacing it. Default `false`.
   */
  readonly add?: boolean;
}

export interface Options<L extends string = string> {
  /** Limits the pose count to an integer from 1 to 65 535. */
  readonly capacity: number;
  /**
   * Sets a finite, positive number of baked keys per second. Poses blend the two keys around
   * their playback time. Default the spacing of each clip's own keys.
   */
  readonly hz?: number;
  /**
   * Names up to three layers over the base, applied in this order. `base` names the base and
   * can't name a layer. Default none.
   */
  readonly layers?: Readonly<Record<L, LayerOptions>>;
  /**
   * Returns a joint transform in parent space after clip playback and layers. The callback
   * receives the played transform, joint index and pose slot. Use it to aim a head, reach towards
   * a target or read a simulation buffer indexed by `slotOf`. Default the clip transform.
   * @gpu
   */
  readonly local?: (played: Placement, joint: number, slot: number) => Placement;
  /**
   * Moves joints once every joint of a pose has its `local` transform, reading them with
   * `poses.placed` and moving them with `poses.place`, parents before children. The callback
   * receives the pose slot and runs once per pose on one thread. Use it for inverse kinematics.
   * Default none.
   * @gpu
   */
  readonly solve?: (slot: number) => void;
}

/** These options control clip playback. `L` names the layers besides the base, none by default. */
export interface Play<L extends string = never> {
  /** Names the layer that plays the clip. Default `'base'`. */
  readonly layer?: L | 'base';
  /**
   * Scales playback speed. A value of 1 uses the original speed, 0 pauses and negative values
   * play backwards. Default 1.
   */
  readonly speed?: number;
  /**
   * Controls whether playback repeats. A value of `false` holds the final key at the end.
   * Default `true`.
   */
  readonly loop?: boolean;
  /** Sets the starting offset within the clip or cycle in seconds. Default 0. */
  readonly from?: number;
  /**
   * Sets the blend duration from the preceding clip in seconds. A layer that shows only in part,
   * fading in or out, fades the clip in from the share it shows. `add` ignores it. Default 0.
   */
  readonly fade?: number;
  /**
   * Sets how much of the layer shows, from 0 to 1, as `weigh` does. The base ignores it. Default
   * the layer's weight, which starts at 1.
   */
  readonly weight?: number;
  /**
   * Places a line between its clips: 0 plays the first, 1 the second and 1.5 halfway between the
   * second and third. A clip ignores it. Default 0.
   */
  readonly mix?: number;
}

/** These options control how a layer stops. `L` names the layers besides the base. */
export interface Stop<L extends string = never> {
  /** Names the layer that stops. The base doesn't stop, so stopping it throws. Default `'base'`. */
  readonly layer?: L | 'base';
  /**
   * Sets the fade back to the pose beneath in seconds. A layer still fading in fades out from the
   * share it shows. Default 0.
   */
  readonly fade?: number;
}

/**
 * This id identifies a pose for an instance `pose` field. Removing the pose makes the id stale.
 */
export type Id = RowId<typeof Pose>;

/**
 * This set holds poses of one skin. Each pose plays an entry named by `C` on its base and on the
 * layers named by `L`.
 */
export interface Poses<C extends string = string, L extends string = string> extends Disposable {
  /** Gives the maximum pose count. */
  readonly capacity: number;
  /** Gives the live pose count. */
  readonly count: number;
  /** Gives the number of joints placed by each pose. */
  readonly joints: number;
  /** Gives each clip's or line's index, for kernels calling `poses.play` and `poses.once`. */
  readonly clips: Readonly<Record<C, number>>;
  /** Gives each layer's index, with the base at 0, for kernels calling the verbs. */
  readonly layers: Readonly<Record<L | 'base', number>>;
  /**
   * Returns how many seconds one cycle of `clip` lasts at speed 1. A line's cycle lasts between its
   * clips' at `mix`, as `Play.mix` places it. Throws for a clip the poses lack.
   */
  duration(clip: C, mix?: number): number;
  /**
   * Adds a pose playing `clip` on its base from `time` on the clock passed to `animate`. Its
   * layers play nothing. Ignores `layer`, `weight` and `fade`. Throws if the set is full or the
   * clip was not supplied at creation, listing the clips it has.
   */
  add(clip: C, time: number, play?: Play<L>): Id;
  /**
   * Starts `clip` at `time` on the base or `play.layer`, and blends from the preceding clip over
   * `fade` seconds. An interrupted blend starts from the last selected clip. Throws for a clip or
   * layer the poses lack.
   */
  play(id: Id, clip: C, time: number, play?: Play<L>): void;
  /**
   * Places the line playing on the base or `on.layer` at `value` from `time`, keeping its phase. A
   * call with the value it has writes nothing.
   */
  mix(id: Id, value: number, time: number, on?: Pick<Play<L>, 'layer'>): void;
  /**
   * Sets how much of `on.layer` shows, from 0 to 1, at once. The base always shows whole, so
   * weighing it throws.
   */
  weigh(id: Id, weight: number, on?: Pick<Play<L>, 'layer'>): void;
  /**
   * Plays the clip on the base or `on.layer` at `speed` from `time`, going on from where it is. 0
   * holds it there, and negative speeds play backwards. A fade in progress goes on, from a clip that
   * keeps its own speed. A call with the speed it has writes nothing.
   */
  pace(id: Id, speed: number, time: number, on?: Pick<Play<L>, 'layer'>): void;
  /** Fades `stop.layer` out over `stop.fade` seconds from `time`, back to the pose beneath. */
  stop(id: Id, time: number, stop?: Stop<L>): void;
  /** Returns how many seconds into its clip or cycle the base or `on.layer` is at `time`. */
  seconds(id: Id, time: number, on?: Pick<Play<L>, 'layer'>): number;
  /**
   * Returns where `joint` of pose `id` is at `time`, as `animate` places it: a column-major matrix
   * from the joint's space to the model's, with the joint's position in its last column. It plays
   * the clips, lines, layers, fades and weights set through these methods on the CPU, and leaves
   * out `local`, `solve` and plays from kernels. Throws for a joint the skin lacks or a name two
   * joints share.
   */
  jointAt(id: Id, joint: string, time: number): d.m4x4f;
  /** Frees pose `id`, making the id stale. */
  remove(id: Id): void;
  /** Tells whether `id` names a live pose. */
  has(id: Id): boolean;
  /** Returns the pose slot passed to `local` and `solve`. Throws for a stale id. */
  slotOf(id: Id): number;
  /**
   * Uploads changes and computes every pose joint at `time`, with one workgroup per pose and one
   * thread per joint. Record once per frame before drawing, even while paused. Submit a bare encoder or the pass's encoder yourself.
   */
  animate(target: Frame | TgpuCommandEncoder | TgpuComputePass, time: number): void;
  /**
   * Fills joint and play resources for pipelines created from the configuration you pipe it
   * into: a renderer of posed instances, a pipeline of your own, or a kernel calling the verbs.
   */
  inject(): Inject;
  /** Compiles the kernel that finds the joints. Calling it is optional. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /** Destroys the table and the key, span, rig and joint buffers. */
  destroy(): void;
}

const Key = Placement;
const KEY = 12;
/**
 * The first entries name each clip or line, at the index of its first clip's span and with the
 * count of its clips. Each clip's span follows, at its first key and with its key intervals.
 */
const Span = d.struct({ first: d.u32, count: d.u32, duration: d.f32 });
const Joint = d.struct({ inverseBind: d.mat4x4f, bind: d.mat4x4f, mask: d.vec4f, parent: d.i32 });
const NONE = 0xffffffff;
const LAYERS = 3;
const TRACKS = ['track0', 'track1', 'track2', 'track3'] as const;

const missing = unfilled('the poses', 'figures', 'a `poses.create`');
const spans = tgpu.accessor(d.arrayOf(Span), missing);
const rigged = tgpu.accessor(d.arrayOf(Joint), missing);
const clock = tgpu.accessor(PoseTime, missing);

/** Reads and moves the joints of the pose a kernel is finding. */
interface Skeleton {
  readonly placed: (joint: number) => d.m4x4f;
  readonly place: (joint: number, matrix: d.m4x4f) => void;
}

const skeleton = /* @__PURE__ */ tgpu.slot<Skeleton | null>(null);
const solving = /* @__PURE__ */ tgpu.comptime((): Skeleton => {
  if (skeleton.$ === null) {
    throw new Error(
      '`poses.placed` and `poses.place` work only in the `solve` hook given to `poses.create`.',
    );
  }
  return skeleton.$;
});

const nlerp = (a: d.v4f, b: d.v4f, t: number) => {
  'use gpu';
  const near = std.select(b * -1, b, std.dot(a, b) >= 0);
  return std.normalize(std.mix(a, near, t));
};

const blend = (a: d.Infer<typeof Key>, b: d.Infer<typeof Key>, t: number) => {
  'use gpu';
  return Key({
    rotation: nlerp(a.rotation, b.rotation, t),
    position: std.mix(a.position, b.position, t),
    scale: std.mix(a.scale, b.scale, t),
  });
};

/** The product of two quaternions, `a` after `b`. */
const turned = (a: d.v4f, b: d.v4f) => {
  'use gpu';
  return d.vec4f(
    a.w * b.xyz + b.w * a.xyz + std.cross(a.xyz, b.xyz),
    a.w * b.w - std.dot(a.xyz, b.xyz),
  );
};

/** Adds `delta`, a difference from a first key, onto `key` by `weight`. */
const onto = (key: d.Infer<typeof Key>, delta: d.Infer<typeof Key>, weight: number) => {
  'use gpu';
  return Key({
    rotation: std.normalize(
      turned(nlerp(d.vec4f(0, 0, 0, 1), delta.rotation, weight), key.rotation),
    ),
    position: key.position + delta.position * weight,
    scale: key.scale * std.mix(d.vec3f(1), delta.scale, weight),
  });
};

/** How `key` differs from `first`, the difference `onto` adds. */
const differenceOf = (key: d.Infer<typeof Key>, first: d.Infer<typeof Key>) => {
  'use gpu';
  const back = first.rotation * d.vec4f(-1, -1, -1, 1);
  return Key({
    rotation: turned(key.rotation, back),
    position: key.position - first.position,
    scale: key.scale / first.scale,
  });
};

const Around = d.struct({ a: Span, b: Span, t: d.f32, duration: d.f32 });

/** The two clips of an entry around `mix`, the share of the second, and the cycle's length. */
const aroundOf = (playing: d.Infer<typeof Playing>) => {
  'use gpu';
  const entry = spans.$[playing.clip];
  const last = entry.count - 1;
  const mix = std.clamp(playing.mix, 0, d.f32(last));
  const k = std.min(d.u32(mix), std.max(last, 1) - 1);
  const a = Span(spans.$[entry.first + k]);
  const b = Span(spans.$[entry.first + std.min(k + 1, last)]);
  const t = mix - d.f32(k);
  return Around({ a, b, t, duration: std.max(std.mix(a.duration, b.duration, t), 1e-6) });
};

const phaseOf = (playing: d.Infer<typeof Playing>, now: number, duration: number) => {
  'use gpu';
  return playing.offset + (now * playing.speed) / duration;
};

const cycleOf = (playing: d.Infer<typeof Playing>, phase: number) => {
  'use gpu';
  return std.select(std.saturate(phase), std.fract(phase), playing.loops === 1);
};

const shareOf = (track: d.Infer<typeof Track>, now: number) => {
  'use gpu';
  if (track.fade <= 0) return d.f32(1);
  return std.saturate((now - track.fadeStart) / track.fade);
};

const slotTrack = (slot: number, layer: number) => {
  'use gpu';
  if (layer === 1) return Pose.track1(slot);
  if (layer === 2) return Pose.track2(slot);
  if (layer === 3) return Pose.track3(slot);
  return Pose.track0(slot);
};

const store = (slot: number, layer: number, track: d.Infer<typeof Track>) => {
  'use gpu';
  const row = Pose.device.$[slot];
  if (layer === 1) row.track1 = Track(track);
  else if (layer === 2) row.track2 = Track(track);
  else if (layer === 3) row.track3 = Track(track);
  else row.track0 = Track(track);
};

type Track = d.Infer<typeof Track>;
type Playing = d.Infer<typeof Playing>;

/** Plays nothing, for tracks built on the CPU. */
const STILL: Playing = { clip: NONE, loops: 0, offset: 0, speed: 0, mix: 0 };

const nothing = () => {
  'use gpu';
  return Playing({ clip: NONE, loops: 0, offset: 0, speed: 0, mix: 0 });
};

/** How much of a track shows at `now`, before its weight and mask: 0 stopped, 1 whole. */
const shownOf = (track: Track, now: number) => {
  'use gpu';
  const share = shareOf(track, now);
  const fading = track.previous.clip !== NONE && share < 1;
  if (track.playing.clip !== NONE) return std.select(share, d.f32(1), fading);
  return std.select(d.f32(0), 1 - share, fading);
};

/** Where a line's cycle continues once it lasts `after` seconds instead of `before`. */
const continued = (playing: Playing, now: number, before: number, after: number) => {
  'use gpu';
  return playing.offset + now * playing.speed * (1 / before - 1 / after);
};

/** Where a play's cycle continues at `speed`: from its end when over, still waiting when ahead. */
const paced = (playing: Playing, now: number, duration: number, speed: number) => {
  'use gpu';
  let phase = phaseOf(playing, now, duration);
  if (playing.loops === 0) {
    phase = std.select(std.max(phase, 0), std.min(phase, 1), playing.speed >= 0);
  }
  return phase - (now * speed) / duration;
};

// What a verb makes of a track in a kernel. The poses' methods build the same tracks as plain
// objects, as copying a struct on the CPU costs more than the rest of a call

/** A track shown whole blends from its clip, one shown in part fades in from that share. */
const begun = (track: Track, playing: Playing, now: number, fade: number) => {
  'use gpu';
  const shown = shownOf(track, now);
  const next = Track({ playing, previous: nothing(), fadeStart: now, fade, weight: track.weight });
  if (shown < 1) next.fadeStart = now - fade * shown;
  else next.previous = Playing(track.playing);
  return next;
};

/** A layer still fading in fades out from the share it shows. */
const ended = (track: Track, now: number, fade: number) => {
  'use gpu';
  const next = Track(track);
  next.playing = nothing();
  next.previous = Playing(track.playing);
  next.fadeStart = now - fade * (1 - shownOf(track, now));
  next.fade = fade;
  return next;
};

const begin = (
  id: number,
  layer: number,
  clip: number,
  loops: number,
  from: number,
  fade: number,
) => {
  'use gpu';
  const now = clock.$.time;
  const playing = Playing({ clip, loops, offset: 0, speed: 1, mix: 0 });
  playing.offset = (from - now) / aroundOf(playing).duration;
  const slot = Pose.slotOf(id);
  store(slot, layer, begun(slotTrack(slot, layer), playing, now, fade));
};

/**
 * Plays entry `clip` looping on `layer` of pose `id` from `from` seconds, at speed 1, blending
 * from the preceding clip over `fade` seconds. Call it from a kernel created from
 * `root.pipe(figures.inject())` recorded before `animate`.
 */
export const play = /* @__PURE__ */ tgpu
  .fn([d.u32, d.u32, d.u32, d.f32, d.f32])((id, clip, layer, fade, from) => {
    'use gpu';
    if (layer <= LAYERS) begin(id, layer, clip, d.u32(1), from, fade);
  })
  .$name('poses_play');

/** Plays entry `clip` once from its start on `layer` of pose `id`, holding its last key. */
export const once = /* @__PURE__ */ tgpu
  .fn([d.u32, d.u32, d.u32, d.f32])((id, clip, layer, fade) => {
    'use gpu';
    if (layer <= LAYERS) begin(id, layer, clip, d.u32(0), d.f32(0), fade);
  })
  .$name('poses_once');

/** Fades `layer` of pose `id` out over `fade` seconds. The base doesn't stop. */
export const stop = /* @__PURE__ */ tgpu
  .fn([d.u32, d.u32, d.f32])((id, layer, fade) => {
    'use gpu';
    if (layer === 0 || layer > LAYERS) return;
    const slot = Pose.slotOf(id);
    const track = slotTrack(slot, layer);
    if (track.playing.clip !== NONE) store(slot, layer, ended(track, clock.$.time, fade));
  })
  .$name('poses_stop');

/** Places the line on `layer` of pose `id` at `value`, keeping its phase. */
export const mix = /* @__PURE__ */ tgpu
  .fn([d.u32, d.f32, d.u32])((id, value, layer) => {
    'use gpu';
    if (layer > LAYERS) return;
    const slot = Pose.slotOf(id);
    const track = slotTrack(slot, layer);
    if (track.playing.clip === NONE || track.playing.mix === value) return;
    const next = Track(track);
    next.playing.mix = value;
    const before = aroundOf(track.playing).duration;
    const after = aroundOf(next.playing).duration;
    next.playing.offset = continued(track.playing, clock.$.time, before, after);
    store(slot, layer, next);
  })
  .$name('poses_mix');

/** Sets how much of `layer` of pose `id` shows, from 0 to 1. The base always shows whole. */
export const weigh = /* @__PURE__ */ tgpu
  .fn([d.u32, d.f32, d.u32])((id, weight, layer) => {
    'use gpu';
    if (layer === 0 || layer > LAYERS) return;
    const slot = Pose.slotOf(id);
    const next = Track(slotTrack(slot, layer));
    if (next.weight === weight) return;
    next.weight = weight;
    store(slot, layer, next);
  })
  .$name('poses_weigh');

/**
 * Plays the clip on `layer` of pose `id` at `speed`, going on from where it is: 0 holds it there. A
 * clip `play` or `once` starts goes at speed 1 until this.
 */
export const pace = /* @__PURE__ */ tgpu
  .fn([d.u32, d.f32, d.u32])((id, speed, layer) => {
    'use gpu';
    if (layer > LAYERS) return;
    const slot = Pose.slotOf(id);
    const next = Track(slotTrack(slot, layer));
    if (next.playing.clip === NONE || next.playing.speed === speed) return;
    const duration = aroundOf(next.playing).duration;
    next.playing.offset = paced(next.playing, clock.$.time, duration, speed);
    next.playing.speed = speed;
    store(slot, layer, next);
  })
  .$name('poses_pace');

/** Returns how many seconds into its clip or cycle `layer` of pose `id` is, or 0 when stopped. */
export const seconds = /* @__PURE__ */ tgpu
  .fn(
    [d.u32, d.u32],
    d.f32,
  )((id, layer) => {
    'use gpu';
    if (layer > LAYERS) return 0;
    const playing = slotTrack(Pose.slotOf(id), layer).playing;
    if (playing.clip === NONE) return 0;
    const duration = aroundOf(playing).duration;
    return cycleOf(playing, phaseOf(playing, clock.$.time, duration)) * duration;
  })
  .$name('poses_seconds');

/**
 * Returns where joint `joint` of pose `id` is in model space, as `animate` placed it last. Unlike
 * `jointAt`, it includes plays from kernels, `local` and `solve`. Call it from a pipeline created
 * from `root.pipe(figures.inject())`.
 */
export const jointPosition = /* @__PURE__ */ tgpu
  .fn(
    [d.u32, d.u32],
    d.vec3f,
  )((id, joint) => {
    'use gpu';
    // Read jointCount first so missing injection reports the poses rather than their table
    const joints = jointCount.$;
    const at = jointHalf.$ + (Pose.slotOf(id) * joints + joint) * 3;
    const origin = d.vec4f(rigged.$[joint].bind.columns[3].xyz, 1);
    return d.vec3f(
      std.dot(poseJoints.$[at], origin),
      std.dot(poseJoints.$[at + 1], origin),
      std.dot(poseJoints.$[at + 2], origin),
    );
  })
  .$name('poses_jointPosition');

/**
 * Returns the matrix from joint `joint`'s space to the model's, as `animate` placed it last, with
 * the joint's position in its last column. It keeps the joint's scale. Unlike `jointAt`, it
 * includes plays from kernels, `local` and `solve`. Call it from a pipeline created from
 * `root.pipe(figures.inject())`.
 */
export const jointMatrix = /* @__PURE__ */ tgpu
  .fn(
    [d.u32, d.u32],
    d.mat4x4f,
  )((id, joint) => {
    'use gpu';
    // Read jointCount first so missing injection reports the poses rather than their table
    const joints = jointCount.$;
    const at = jointHalf.$ + (Pose.slotOf(id) * joints + joint) * 3;
    const skinning = std.transpose(
      d.mat4x4f(poseJoints.$[at], poseJoints.$[at + 1], poseJoints.$[at + 2], d.vec4f(0, 0, 0, 1)),
    );
    // The bind undoes the inverse bind that skinning ends with
    return skinning * rigged.$[joint].bind;
  })
  .$name('poses_jointMatrix');

/**
 * Returns the matrix from joint `joint`'s space to the model's in the pose being solved, with the
 * joints placed so far. Each call walks the joint's parents. Call it from `solve`.
 */
export const placed = /* @__PURE__ */ tgpu
  .fn(
    [d.u32],
    d.mat4x4f,
  )((joint) => {
    'use gpu';
    return solving().placed(joint);
  })
  .$name('poses_placed');

/**
 * Puts joint `joint` of the pose being solved at `matrix`, a matrix from the joint's space to the
 * model's. Its children keep their place relative to it, so place parents first. A joint whose
 * parent is scaled to nothing along an axis stays as it was. Call it from `solve`.
 */
export const place = /* @__PURE__ */ tgpu
  .fn([d.u32, d.mat4x4f])((joint, matrix) => {
    'use gpu';
    solving().place(joint, matrix);
  })
  .$name('poses_place');

/** Turns a direction, the first three of four floats, by unit quaternion `q`. */
const rotated = (q: d.v4f, direction: d.v4f) => {
  'use gpu';
  const twice = std.cross(q.xyz, direction.xyz) * 2;
  return d.vec4f(direction.xyz + twice * q.w + std.cross(q.xyz, twice), 0);
};

/** The unit direction square to unit `way` that is nearest `wanted`, or any where that has none. */
const square = (way: d.v3f, wanted: d.v3f) => {
  'use gpu';
  let side = wanted - way * std.dot(wanted, way);
  if (std.dot(side, side) <= 1e-8 * std.dot(wanted, wanted)) {
    side = std.cross(way, std.select(d.vec3f(0, 1, 0), d.vec3f(1, 0, 0), std.abs(way.x) < 0.9));
  }
  return std.normalize(side);
};

/**
 * Turns joint `joint` of the pose being solved about its own place, the shortest way that takes the
 * direction `from` to `to`, both in model space and of any length. For example, a head follows a
 * target with `poses.aim(HEAD, m.columns[2].xyz, target - m.columns[3].xyz)`, where `m` is
 * `poses.placed(HEAD)`. Call it from `solve`.
 */
export const aim = /* @__PURE__ */ tgpu
  .fn([d.u32, d.vec3f, d.vec3f])((joint, from, to) => {
    'use gpu';
    const a = std.normalize(from);
    const b = std.normalize(to);
    let turn = d.vec4f(std.cross(a, b), 1 + std.dot(a, b));
    // Opposite directions leave the axis open, so take one across them
    if (turn.w < 1e-4) turn = d.vec4f(square(a, d.vec3f()), 0);
    turn = std.normalize(turn);

    const m = placed(joint);
    const x = rotated(turn, m.columns[0]);
    const y = rotated(turn, m.columns[1]);
    place(joint, d.mat4x4f(x, y, rotated(turn, m.columns[2]), m.columns[3]));
  })
  .$name('poses_aim');

/**
 * Turns joints `upper` and `lower` of the pose being solved so that `tip` meets `goal`, or comes as
 * near as the two bones reach. Between them, `lower` points along `bend`, such as forwards for a
 * knee and backwards for an elbow. `goal` and `bend` are in model space, and joints between the
 * three follow as they are. The tip turns with its bone; `poses.place` it after to hold it level.
 * Call it from `solve`.
 */
export const reach = /* @__PURE__ */ tgpu
  .fn([d.u32, d.u32, d.u32, d.vec3f, d.vec3f])((upper, lower, tip, goal, bend) => {
    'use gpu';
    const root = placed(upper).columns[3].xyz;
    const middle = placed(lower).columns[3].xyz - root;
    const end = placed(tip).columns[3].xyz - root;
    const a = std.length(middle);
    const b = std.distance(middle, end);
    const near = std.abs(a - b) + 1e-4 * (a + b);
    const far = std.clamp(std.distance(goal, root), near, a + b);
    let way = goal - root;
    if (std.dot(way, way) < 1e-12) way = d.vec3f(middle);
    way = std.normalize(way);

    // As far along the way as the law of cosines puts the middle joint, then out along `bend`
    const along = (a * a + far * far - b * b) / (2 * far);
    const out = std.sqrt(std.max(a * a - along * along, 0));
    const crook = way * along + square(way, bend) * out;
    aim(upper, middle, crook);
    const from = placed(tip).columns[3].xyz - placed(lower).columns[3].xyz;
    aim(lower, from, way * far - crook);
  })
  .$name('poses_reach');

const halfNow = () => {
  'use gpu';
  return clock.$.now;
};

const halfBefore = () => {
  'use gpu';
  return clock.$.before;
};

const checkMix = (value: number) => {
  if (!Number.isFinite(value))
    throw new RangeError(`The \`mix\` value must be finite. Got ${value}.`);
};

/** The most a matrix lengthens a vector: its longest axis, or a little more when it shears. */
const stretchOf = (m: d.m4x4f) => {
  'use gpu';
  const x = m.columns[0].xyz;
  const y = m.columns[1].xyz;
  const z = m.columns[2].xyz;
  const xy = std.abs(std.dot(x, y));
  const yz = std.abs(std.dot(y, z));
  const zx = std.abs(std.dot(z, x));
  const most = std.max(std.dot(x, x) + xy + zx, std.dot(y, y) + yz + xy);
  return std.sqrt(std.max(most, std.dot(z, z) + zx + yz));
};

const matrixOf = (key: d.Infer<typeof Key>) => {
  'use gpu';
  const q = key.rotation;
  const s = key.scale;
  return d.mat4x4f(
    d.vec4f(
      1 - 2 * (q.y * q.y + q.z * q.z),
      2 * (q.x * q.y + q.w * q.z),
      2 * (q.x * q.z - q.w * q.y),
      0,
    ) * s.x,
    d.vec4f(
      2 * (q.x * q.y - q.w * q.z),
      1 - 2 * (q.x * q.x + q.z * q.z),
      2 * (q.y * q.z + q.w * q.x),
      0,
    ) * s.y,
    d.vec4f(
      2 * (q.x * q.z + q.w * q.y),
      2 * (q.y * q.z - q.w * q.x),
      1 - 2 * (q.x * q.x + q.y * q.y),
      0,
    ) * s.z,
    d.vec4f(key.position, 1),
  );
};

/**
 * A key in plain numbers for `jointAt`: rotation x, y, z, w, then position, then scale. The
 * functions below compute what `nlerp`, `blend`, `turned`, `onto`, `differenceOf` and `matrixOf`
 * compute in the kernel. Calling those on the CPU builds TypeGPU values at every step, about a
 * hundred times slower. A GPU test holds the two in step.
 */
type PlainKey = Float64Array;

const mixed = (a: number, b: number, t: number) => a * (1 - t) + b * t;

/** Interpolates the rotations at the start of both inputs. */
function plainNlerp(a: ArrayLike<number>, b: PlainKey, t: number, out: Float64Array) {
  const dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const sign = dot >= 0 ? 1 : -1;
  let length = 0;
  for (let c = 0; c < 4; c++) {
    out[c] = mixed(a[c], sign * b[c], t);
    length += out[c] ** 2;
  }
  length = Math.sqrt(length);
  for (let c = 0; c < 4; c++) out[c] = out[c] / length;
}

// Each writes `out`, which may be one of its keys: it reads a component before writing it

function plainBlend(a: PlainKey, b: PlainKey, t: number, out: PlainKey) {
  plainNlerp(a, b, t, out);
  for (let c = 4; c < 10; c++) out[c] = mixed(a[c], b[c], t);
}

const IDENTITY_TURN = [0, 0, 0, 1];

/** `onto`, with `part` holding the share of the delta's turn. */
function plainOnto(
  key: PlainKey,
  delta: PlainKey,
  weight: number,
  part: Float64Array,
  out: PlainKey,
) {
  plainNlerp(IDENTITY_TURN, delta, weight, part);
  quatd.multiply(part, key, out);
  const length = Math.hypot(out[0], out[1], out[2], out[3]);
  for (let c = 0; c < 4; c++) out[c] = out[c] / length;
  for (let c = 4; c < 7; c++) out[c] = key[c] + delta[c] * weight;
  for (let c = 7; c < 10; c++) out[c] = key[c] * mixed(1, delta[c], weight);
}

/** `differenceOf`, with `undone` holding the first key's inverse turn. */
function plainDifference(key: PlainKey, first: PlainKey, undone: Float64Array, out: PlainKey) {
  quatd.multiply(key, quatd.conjugate(first, undone), out);
  for (let c = 4; c < 7; c++) out[c] = key[c] - first[c];
  for (let c = 7; c < 10; c++) out[c] = key[c] / first[c];
}

/** `matrixOf`, column-major, as `fromQuat`, `scale` and `setTranslation` make it. */
function plainMatrix(key: PlainKey, out: Float64Array) {
  mat4d.fromQuat(key, out);
  for (let c = 0; c < 3; c++)
    for (let r = 0; r < 4; r++) out[c * 4 + r] = key[7 + c] * out[c * 4 + r];
  out[12] = key[4];
  out[13] = key[5];
  out[14] = key[6];
  return out;
}

// `Array.isArray` narrows only mutable arrays
const isLine = (entry: ClipData | readonly ClipData[]): entry is readonly ClipData[] =>
  Array.isArray(entry);

/** Samples every clip into evenly spaced keys of every joint, one clip after the other. */
function bake(skin: SkinData, clips: readonly (readonly [string, ClipData])[], hz?: number) {
  const { joints } = skin;
  let first = 0;
  const ranges = clips.map(([key, clip]) => {
    const { duration, channels } = clip;
    if (!(duration >= 0 && Number.isFinite(duration))) {
      throw new RangeError(
        `Clip '${key}' has a duration of ${duration} seconds. Use a finite duration of 0 or more seconds.`,
      );
    }
    for (const { joint } of channels) {
      if (joints.filter(({ name }) => name === joint).length > 1) {
        throw new Error(
          `The clip '${key}' moves '${joint}', a name two of the skin's joints have.`,
        );
      }
    }
    if (
      channels.length &&
      !channels.some((each) => joints.some(({ name }) => name === each.joint))
    ) {
      const named = [...new Set(channels.map(({ joint }) => `'${joint}'`))].slice(0, 8);
      throw new Error(
        `The clip '${key}' moves none of the skin's joints: it moves ${named.join(', ')}.`,
      );
    }
    const span = { first, count: gapsOf(clip, hz), duration };
    first += span.count + 1;
    return span;
  });

  const keys = new Float32Array(first * joints.length * KEY);
  const lanes = [
    ['rotation', 0],
    ['position', 4],
    ['scale', 8],
  ] as const;
  joints.forEach((joint, j) => {
    clips.forEach(([, { channels }], i) => {
      const { first: from, count, duration } = ranges[i];
      for (const [path, lane] of lanes) {
        const channel = channels.findLast(
          (each) => each.joint === joint.name && each.path === path,
        );
        for (let k = 0; k <= count; k++) {
          const at = ((from + k) * joints.length + j) * KEY + lane;
          if (channel) valueAt(channel, count ? (k / count) * duration : 0, keys, at);
          else keys.set(joint[path], at);
        }
      }
    });
  });
  return { keys, ranges };
}

const columnsOf = (m: ArrayLike<number>) => {
  const [a, b, c, e] = [0, 4, 8, 12].map((at) => d.vec4f(m[at], m[at + 1], m[at + 2], m[at + 3]));
  return d.mat4x4f(a, b, c, e);
};

/** Which joints each lane moves, the base's first: every joint, or the subtrees a layer names. */
function masksOf({ joints }: SkinData, layers: readonly (readonly [string, LayerOptions])[]) {
  const masks = joints.map(() => [1, 0, 0, 0]);
  layers.forEach(([layer, { joints: tops }], i) => {
    const stray = tops?.find((top) => !joints.some(({ name }) => name === top));
    if (stray !== undefined) {
      throw new Error(
        `The layer '${layer}' moves '${stray}', and the skin has no joint of that name; it has ${joints.map(({ name }) => `'${name}'`).join(', ')}.`,
      );
    }
    // Parents come first, so one pass carries each subtree's mask down
    joints.forEach(({ name, parent }, j) => {
      if (!tops || tops.includes(name) || masks[parent]?.[i + 1]) masks[j][i + 1] = 1;
    });
  });
  return masks;
}

/** Checks the skin, and gives each joint's row: its binds as the float32s that upload. */
function rigOf(skin: SkinData, masks: readonly number[][]) {
  return skin.joints.map(({ name, parent, inverseBind }, i) => {
    const what = `Joint ${i}, '${name}'`;
    if (!Number.isInteger(parent) || parent < -1 || parent >= i) {
      throw new Error(`${what}, has parent ${parent}; a parent comes before its children.`);
    }
    if (inverseBind.length !== 16) {
      throw new Error(`${what}, has ${inverseBind.length} inverse-bind floats. Supply 16.`);
    }
    const inverse = Float32Array.from(inverseBind);
    if (!inverse.every(Number.isFinite)) {
      throw new Error(`${what}, has an inverse-bind float that isn't a number.`);
    }
    const bind = Float32Array.from(inverted(inverse, `${what}'s inverse bind`));
    if (!bind.every(Number.isFinite)) {
      throw new Error(`${what}'s inverse bind can't be inverted as float32.`);
    }
    return Joint({
      inverseBind: columnsOf(inverse),
      bind: columnsOf(bind),
      mask: d.vec4f(...(masks[i] as [number, number, number, number])),
      parent,
    });
  });
}

/**
 * Creates poses of `skin` that play named `clips`, for example `{ idle: general.clips[6], walk
 * }`. An entry that is an array of clips is a line, its clips sampled at one phase and mixed by
 * `mix`. It bakes clips into evenly spaced keys and blends between adjacent keys during playback.
 * Call `animate` each frame to compute joints in model space before drawing instances. The skin
 * must have 1 to 256 joints in parent-first order, with 16-float inverse binds. Invalid joint
 * data, capacity, bake rate, clips, lines of fewer than two clips, more than three layers, a layer
 * named `base` or a layer joint the skin lacks throw.
 *
 * @param skin the joints, as `gltf.read` returns them in a model's `skin`
 * @param clips the clips and lines its poses play, by the names `add` and `play` take
 * @returns poses you animate every frame and destroy
 */
export function create<const C extends string, const L extends string = never>(
  root: TgpuRoot,
  skin: SkinData,
  clips: Readonly<Record<C, ClipData | readonly ClipData[]>>,
  options: Options<L>,
): Poses<C, L> {
  const { capacity, hz, local, solve } = options;
  const joints = skin.joints.length;
  if (joints < 1 || joints > 256)
    throw new RangeError(`A skin has 1 to 256 joints, got ${joints}.`);
  if (!Number.isInteger(capacity) || capacity < 1 || capacity > 65_535) {
    throw new RangeError(
      `Pose capacity must be an integer from 1 to 65 535. Received ${capacity}.`,
    );
  }
  if (hz !== undefined && !(hz > 0 && Number.isFinite(hz))) {
    throw new RangeError(`Clip hz must be finite and greater than 0. Received ${hz}.`);
  }

  const layerNames = ['base', ...Object.keys(options.layers ?? {})] as (L | 'base')[];
  const extra = Object.entries<LayerOptions>(options.layers ?? {});
  if (extra.length > LAYERS) {
    throw new RangeError(
      `Poses have at most ${LAYERS} layers, got ${layerNames.slice(1).join(', ')}.`,
    );
  }
  if (options.layers && 'base' in options.layers) {
    throw new Error("Choose another layer name. Poses reserves 'base' for the base layer.");
  }
  const masks = masksOf(skin, extra);
  const joinedRig = rigOf(skin, masks);

  const names = Object.keys(clips) as C[];
  if (names.length === 0) throw new Error('Poses need a clip to play.');
  const lines = names.map((name): readonly ClipData[] => {
    const entry = clips[name];
    if (!isLine(entry)) return [entry];
    if (entry.length < 2) {
      throw new Error(`The line '${name}' has ${entry.length} clips; a line mixes two or more.`);
    }
    return entry;
  });
  const baked = bake(
    skin,
    lines.flatMap((line, i) => line.map((clip) => [names[i], clip] as const)),
    hz,
  );
  // Entries first, then each clip's span after them
  let next = names.length;
  const entries = lines.map(({ length }) => {
    next += length;
    return { first: next - length, count: length, duration: 0 };
  });
  const spanList = [...entries, ...baked.ranges];

  const plays = table.create(root, Pose, { capacity });
  const clockUniform = root.createUniform(PoseTime);
  const keyData = root
    .createBuffer(d.arrayOf(Key, baked.keys.length / KEY))
    .$usage('storage')
    .$name('poses_keys');
  root.device.queue.writeBuffer(root.unwrap(keyData), 0, baked.keys);
  const spanData = root
    .createBuffer(d.arrayOf(Span, next), spanList)
    .$usage('storage')
    .$name('poses_spans');
  const rigData = root
    .createBuffer(d.arrayOf(Joint, joints), joinedRig)
    .$usage('storage')
    .$name('poses_rig');
  const half = capacity * joints * 3;
  const jointData = root
    .createBuffer(d.arrayOf(d.vec4f, half * 2))
    .$usage('storage')
    .$name('poses_joints');

  const keys = keyData.as('readonly');
  const rig = rigData.as('readonly');
  const written = jointData.as('mutable');

  const keyAt = (span: d.Infer<typeof Span>, cycle: number, joint: number) => {
    'use gpu';
    const frame = cycle * d.f32(span.count);
    const before = std.min(d.u32(frame), std.max(span.count, 1) - 1);
    const after = std.min(before + 1, span.count);
    const a = keys.$[(span.first + before) * joints + joint];
    const b = keys.$[(span.first + after) * joints + joint];
    return blend(a, b, frame - d.f32(before));
  };

  const mixedAt = (around: d.Infer<typeof Around>, cycle: number, joint: number) => {
    'use gpu';
    const key = keyAt(around.a, cycle, joint);
    if (around.t <= 0) return key;
    return blend(key, keyAt(around.b, cycle, joint), around.t);
  };

  const sampled = (playing: Playing, now: number, joint: number) => {
    'use gpu';
    const around = aroundOf(playing);
    return mixedAt(around, cycleOf(playing, phaseOf(playing, now, around.duration)), joint);
  };

  /** How a clip or line differs from its first key, at its phase. */
  const delta = (playing: Playing, now: number, joint: number) => {
    'use gpu';
    return differenceOf(sampled(playing, now, joint), mixedAt(aroundOf(playing), d.f32(0), joint));
  };

  const getters = [Pose.track0, Pose.track1, Pose.track2, Pose.track3] as const;
  const lanes = layerNames.map((_, lane) => {
    const add = lane > 0 && extra[lane - 1][1].add === true;
    return { lane, add, read: getters[lane], key: add ? delta : sampled, lay: add ? onto : blend };
  });

  /** A joint's transform in its parent's space: the base with each layer laid over it. */
  const placedOf = (slot: number, joint: number, now: number) => {
    'use gpu';
    let key = Key();
    for (const each of tgpu.unroll(lanes)) {
      const track = each.read(slot);
      const masked = track.weight * rig.$[joint].mask[each.lane];
      const shown = shownOf(track, now);
      const playing = track.playing.clip !== NONE;
      if (masked > 0 && shown > 0) {
        const share = shareOf(track, now);
        let layer = Key();
        if (playing) layer = each.key(track.playing, now, joint);
        if (track.previous.clip !== NONE && share < 1) {
          const previous = each.key(track.previous, now, joint);
          if (playing) layer = blend(previous, layer, share);
          else layer = Key(previous);
        }
        if (each.lane === 0) key = Key(layer);
        else key = each.lay(key, layer, masked * shown);
      }
    }
    return key;
  };

  const locals = tgpu.workgroupVar(d.arrayOf(d.mat4x4f, joints));

  const placedNow = (joint: number) => {
    'use gpu';
    let found = d.mat4x4f(locals.$[joint]);
    let parent = rig.$[joint].parent;
    while (parent >= 0) {
      found = locals.$[parent] * found;
      parent = rig.$[parent].parent;
    }
    return found;
  };

  const placeNow = (joint: number, matrix: d.m4x4f) => {
    'use gpu';
    const parent = rig.$[joint].parent;
    if (parent < 0) {
      locals.$[joint] = d.mat4x4f(matrix);
      return;
    }

    const above = placedNow(d.u32(parent));
    const x = above.columns[0].xyz;
    const y = above.columns[1].xyz;
    const z = above.columns[2].xyz;
    const across = std.cross(y, z);
    const volume = std.dot(x, across);
    // Relative to the axes' lengths, so a rig in centimetres isn't taken for a flat one
    const least = 1e-6 * std.length(x) * std.length(y) * std.length(z);
    if (std.abs(volume) <= std.max(least, 1e-37)) return;

    const a = across / volume;
    const b = std.cross(z, x) / volume;
    const c = std.cross(x, y) / volume;
    const origin = above.columns[3].xyz;
    const inverse = std.transpose(
      d.mat4x4f(
        d.vec4f(a, -std.dot(a, origin)),
        d.vec4f(b, -std.dot(b, origin)),
        d.vec4f(c, -std.dot(c, origin)),
        d.vec4f(0, 0, 0, 1),
      ),
    );
    locals.$[joint] = inverse * matrix;
  };

  // Filled for `solve` alone: `local` runs before the other joints are there to read
  const solved =
    solve &&
    tgpu
      .fn((slot: number) => {
        'use gpu';
        solve(slot);
      })
      .with(skeleton, { placed: placedNow, place: placeNow });

  /** Stores a sphere around the joints of a pose, from their places and stretches in `locals`. */
  const enclose = (slot: number) => {
    'use gpu';
    let low = d.vec4f(locals.$[0].columns[0]);
    let high = d.vec4f(low);
    for (let joint = d.u32(1); joint < joints; joint++) {
      const held = locals.$[joint].columns[0];
      low = std.min(low, held);
      high = std.max(high, held);
    }
    const center = (low.xyz + high.xyz) / 2;
    let radius = d.f32();
    for (let joint = d.u32(); joint < joints; joint++) {
      radius = std.max(radius, std.distance(center, locals.$[joint].columns[0].xyz));
    }
    const row = Pose.device.$[slot];
    row.joints = Sphere({ center, radius });
    row.stretch = high.w;
  };

  const findJoints = tgpu.computeFn({
    workgroupSize: [joints],
    in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
  })(({ wid, lid }) => {
    'use gpu';
    const slot = wid.x;
    // A removed pose leaves a hole below the span, which keeps the joints it had
    if (!Pose.alive(slot)) return;
    const time = clock.$;
    const fresh = Pose.born(slot) !== 0;
    const played = placedOf(slot, lid, time.time);
    locals.$[lid] = matrixOf(local === undefined ? played : local(played, lid, slot));
    // Every thread reads `born` before the first clears it
    std.storageBarrier();
    std.workgroupBarrier();
    if (solved !== undefined) {
      if (lid === 0) {
        solved(slot);
      }
      std.workgroupBarrier();
    }

    const matrix = placedNow(lid);

    const skinning = std.transpose(matrix * rig.$[lid].inverseBind);
    const at = (slot * joints + lid) * 3;
    written.$[time.now + at] = d.vec4f(skinning.columns[0]);
    written.$[time.now + at + 1] = d.vec4f(skinning.columns[1]);
    written.$[time.now + at + 2] = d.vec4f(skinning.columns[2]);
    if (fresh) {
      // A pose added since the last frame has no last frame, so both halves hold this one
      written.$[time.before + at] = d.vec4f(skinning.columns[0]);
      written.$[time.before + at + 1] = d.vec4f(skinning.columns[1]);
      written.$[time.before + at + 2] = d.vec4f(skinning.columns[2]);
      if (lid === 0) Pose.device.$[slot].born = 0;
    }

    // Every thread reads the joints before they make way for what the sphere needs of them
    std.workgroupBarrier();
    const stretch = stretchOf(matrix * rig.$[lid].inverseBind);
    const held = d.vec4f(matrix.columns[3].xyz, stretch);
    locals.$[lid] = d.mat4x4f(held, held, held, held);
    std.workgroupBarrier();
    if (lid === 0) enclose(slot);
  });

  const inject: Inject = (cfg) =>
    plays
      .inject()(cfg)
      .with(poseJoints, jointData.as('readonly'))
      .with(jointCount, joints)
      .with(jointHalf, temporal(halfNow, halfBefore))
      .with(spans, spanData.as('readonly'))
      .with(rigged, rig)
      .with(clock, clockUniform);

  const finding = root.pipe(inject).createComputePipeline({ compute: findJoints });

  // Each pose's tracks as last written, so the next play can blend from them
  const mirrors: Track[][] = [];
  const { fields } = plays;

  /** The two clips of an entry around `mix`, as `aroundOf` finds them, and its length unclamped. */
  const aroundAt = (clip: number, along: number) => {
    const entry = spanList[clip];
    const last = entry.count - 1;
    const value = Math.min(Math.max(along, 0), last);
    const k = Math.min(Math.floor(value), Math.max(last, 1) - 1);
    const a = spanList[entry.first + k];
    const b = spanList[entry.first + Math.min(k + 1, last)];
    return { a, b, t: value - k, seconds: mixed(a.duration, b.duration, value - k) };
  };
  const cycleLength = (playing: Pick<Playing, 'clip' | 'mix'>) =>
    Math.max(aroundAt(playing.clip, playing.mix).seconds, 1e-6);

  const indexOf = (clip: C) => {
    const index = names.indexOf(clip);
    if (index < 0) {
      throw new Error(`The poses have no clip '${clip}'; they play ${names.join(', ')}.`);
    }
    return index;
  };
  const laneOf = (layer: L | 'base' = 'base') => {
    const lane = layerNames.indexOf(layer);
    if (lane < 0) {
      throw new Error(`The poses have no layer '${layer}'; they have ${layerNames.join(', ')}.`);
    }
    return lane;
  };
  const trackOf = (id: Id, lane: number) => mirrors[plays.slotOf(id)][lane];
  const save = (id: Id, lane: number, track: Track) => {
    mirrors[plays.slotOf(id)][lane] = track;
    fields[TRACKS[lane]].write(id, track);
  };

  const playingOf = (clip: C, time: number, how: Play<L>): Playing => {
    const { speed = 1, loop = true, from = 0, mix: value = 0 } = how;
    checkMix(value);
    const entry = { clip: indexOf(clip), mix: value };
    const offset = (from - time * speed) / cycleLength(entry);
    return { ...entry, loops: loop ? 1 : 0, offset, speed };
  };

  // `jointAt` reads the baked keys as the kernel does, in keys made once: `spare` and `other` for a
  // sample, `first` for a delta, `laid` and `faded` for a layer, and `held` for a joint
  const [spare, other, first, laid, faded, held] = [0, 1, 2, 3, 4, 5].map(
    (): PlainKey => new Float64Array(10),
  );
  const spin = new Float64Array(4);

  const keyOf = (index: number, out: PlainKey) => {
    const at = index * KEY;
    for (let c = 0; c < 10; c++) out[c] = baked.keys[at + c + (c < 7 ? 0 : 1)];
  };
  const keyAtCpu = (span: d.Infer<typeof Span>, cycle: number, joint: number, out: PlainKey) => {
    const frame = cycle * span.count;
    const before = Math.min(Math.floor(frame), Math.max(span.count, 1) - 1);
    keyOf((span.first + before) * joints + joint, out);
    keyOf((span.first + Math.min(before + 1, span.count)) * joints + joint, spare);
    plainBlend(out, spare, frame - before, out);
  };
  const mixedAtCpu = (playing: Playing, cycle: number, joint: number, out: PlainKey) => {
    const { a, b, t } = aroundAt(playing.clip, playing.mix);
    keyAtCpu(a, cycle, joint, out);
    if (t <= 0) return;
    keyAtCpu(b, cycle, joint, other);
    plainBlend(out, other, t, out);
  };
  const cycleAt = (playing: Playing, now: number) =>
    cycleOf(playing, phaseOf(playing, now, cycleLength(playing)));

  /** What every joint of a pose shares at `now`: the layers that show and where their plays are. */
  const showingAt = (tracks: readonly Track[], now: number) =>
    lanes.flatMap(({ lane, add }) => {
      const track = tracks[lane];
      const weight = track.weight * shownOf(track, now);
      if (weight <= 0) return [];
      const [playing, previous] = [track.playing, track.previous].map((from) =>
        from.clip === NONE ? undefined : { from, cycle: cycleAt(from, now) },
      );
      return [{ lane, add, weight, share: shareOf(track, now), playing, previous }];
    });

  /** A joint's transform in its parent's space, as `placedOf` finds it before `local`. */
  const placedAt = (showing: ReturnType<typeof showingAt>, joint: number, key: PlainKey) => {
    showing.forEach(({ lane, add, share, playing, previous, ...layer }) => {
      const weight = layer.weight * masks[joint][lane];
      if (weight <= 0) return;
      const read = ({ from, cycle }: NonNullable<typeof playing>, out: PlainKey) => {
        mixedAtCpu(from, cycle, joint, out);
        if (!add) return;
        mixedAtCpu(from, 0, joint, first);
        plainDifference(out, first, spin, out);
      };
      const into = lane === 0 ? key : laid;
      if (playing) read(playing, into);
      if (previous && share < 1) {
        read(previous, faded);
        if (!playing) into.set(faded);
        else plainBlend(faded, into, share, into);
      }
      if (lane === 0) return;
      if (add) plainOnto(key, laid, weight, spin, key);
      else plainBlend(key, laid, weight, key);
    });
  };

  let flip = 0;

  const destroy = () => {
    for (const each of [plays, keyData, spanData, rigData, jointData]) each.destroy();
  };

  return {
    capacity,
    joints,
    clips: Object.fromEntries(names.map((name, i) => [name, i])) as Record<C, number>,
    layers: Object.fromEntries(layerNames.map((name, i) => [name, i])) as Record<
      L | 'base',
      number
    >,

    duration: (clip, value = 0) => aroundAt(indexOf(clip), value).seconds,

    get count() {
      return plays.count;
    },

    add(clip, time, how = {}) {
      if (plays.count >= capacity)
        throw new Error(
          `The poses are full. Increase \`capacity\` above ${capacity} or remove a pose before adding another.`,
        );
      const playing = playingOf(clip, time, how);
      const id = plays.add({ born: 1 });
      const still = { playing: STILL, previous: STILL, fadeStart: time, fade: 0, weight: 1 };
      const tracks = [{ ...still, playing }, still, still, still];
      mirrors[plays.slotOf(id)] = tracks;
      const [track0, track1, track2, track3] = tracks;
      plays.write(id, { track0, track1, track2, track3 });
      return id;
    },

    play(id, clip, time, how = {}) {
      const lane = laneOf(how.layer);
      const { fade = 0, weight } = how;
      const track = trackOf(id, lane);
      const playing = playingOf(clip, time, how);
      const shown = shownOf(track, time);
      const whole = shown >= 1;
      save(id, lane, {
        playing,
        previous: whole ? track.playing : STILL,
        fadeStart: whole ? time : time - fade * shown,
        fade,
        weight: lane === 0 ? 1 : (weight ?? track.weight),
      });
    },

    mix(id, value, time, { layer } = {}) {
      checkMix(value);
      const lane = laneOf(layer);
      const track = trackOf(id, lane);
      const { playing } = track;
      if (playing.clip === NONE || playing.mix === value) return;
      const after = cycleLength({ clip: playing.clip, mix: value });
      const offset = continued(playing, time, cycleLength(playing), after);
      save(id, lane, { ...track, playing: { ...playing, offset, mix: value } });
    },

    weigh(id, weight, { layer } = {}) {
      const lane = laneOf(layer);
      if (lane === 0)
        throw new Error(
          'The base layer always has full weight. Pass a different `layer` to `weigh`.',
        );
      const track = trackOf(id, lane);
      if (track.weight !== weight) save(id, lane, { ...track, weight });
    },

    pace(id, speed, time, { layer } = {}) {
      const lane = laneOf(layer);
      const track = trackOf(id, lane);
      const { playing } = track;
      if (playing.clip === NONE || playing.speed === speed) return;
      const offset = paced(playing, time, cycleLength(playing), speed);
      save(id, lane, { ...track, playing: { ...playing, offset, speed } });
    },

    stop(id, time, { layer, fade = 0 } = {}) {
      const lane = laneOf(layer);
      if (lane === 0) throw new Error("The base doesn't stop; play another clip on it.");
      const track = trackOf(id, lane);
      const { playing, weight } = track;
      if (playing.clip === NONE) return;
      const fadeStart = time - fade * (1 - shownOf(track, time));
      save(id, lane, { playing: STILL, previous: playing, fadeStart, fade, weight });
    },

    seconds(id, time, { layer } = {}) {
      const { playing } = trackOf(id, laneOf(layer));
      return playing.clip === NONE ? 0 : cycleAt(playing, time) * cycleLength(playing);
    },

    jointAt(id, joint, time) {
      const showing = showingAt(mirrors[plays.slotOf(id)], time);
      let at = jointNamed(skin, joint);
      if (skin.joints.findLastIndex(({ name }) => name === joint) !== at) {
        throw new Error(`Two of the skin's joints are named '${joint}'.`);
      }
      const matrix = mat4d.identity();
      for (; at >= 0; at = skin.joints[at].parent) {
        placedAt(showing, at, held);
        mat4d.multiply(plainMatrix(held, new Float64Array(16)), matrix, matrix);
      }
      return columnsOf(matrix);
    },

    remove: (id) => plays.remove(id),

    has: (id) => plays.has(id),

    slotOf: (id) => plays.slotOf(id),

    animate(target, time) {
      plays.flush();
      if (plays.span === 0) return;
      flip ^= 1;
      clockUniform.write({ time, now: flip * half, before: (1 - flip) * half });
      const pass = 'setPipeline' in target ? target : encoderOf(target).beginComputePass();
      pass.setPipeline(finding);
      pass.dispatchWorkgroups(plays.span);
      if (pass !== target) pass.end();
    },

    inject: () => inject,

    initAsync: (compile = pipelines.compile) => compile([finding]),

    destroy,
    [Symbol.dispose]: destroy,
  };
}
