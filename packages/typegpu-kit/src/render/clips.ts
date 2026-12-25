/**
 * This module finds, samples and adapts animation clips as plain data, so a clip can move anything
 * your code draws. It needs no GPU, and its results play in `poses.create`.
 *
 * @module
 */

import { quatd } from 'wgpu-matrix';
import { jointNamed, type SkinData } from './skins.ts';

/**
 * This type holds animation keys for a joint position, rotation or scale, as returned by
 * `gltf.read`.
 */
export interface ChannelData {
  /** Names the joint that this channel moves. */
  readonly joint: string;
  readonly path: 'position' | 'rotation' | 'scale';
  /**
   * Selects key interpolation. Each `'cubic'` key contains an incoming tangent, value and
   * outgoing tangent.
   */
  readonly interpolation: 'linear' | 'step' | 'cubic';
  /** Lists key times in seconds, in increasing order. */
  readonly times: ArrayLike<number>;
  /**
   * Holds three floats per key for position or scale, or four for rotation. Cubic interpolation
   * uses three times as many.
   */
  readonly values: ArrayLike<number>;
}

/**
 * This type describes an animation returned by `gltf.read`. Joints without channels stay in
 * their rest transforms.
 */
export interface ClipData {
  /** Names the clip, from the glTF animation. */
  readonly name: string;
  /** Gives the time of the last key in seconds. */
  readonly duration: number;
  /** Lists the keys of each joint position, rotation and scale the clip moves. */
  readonly channels: readonly ChannelData[];
}

/**
 * This clip has no keys and keeps every joint at rest. Use it for poses driven only by `local`.
 */
export const rest: ClipData = { name: 'rest', duration: 0, channels: [] };

/**
 * Writes `channel` at `time` into `out` from `offset`, as `sample` returns it.
 *
 * @hidden
 */
export function valueAt(
  { times, values, interpolation, path }: ChannelData,
  time: number,
  out: { [index: number]: number },
  offset: number,
) {
  let low = 0;
  let high = times.length - 1;
  while (high - low > 1) {
    const middle = (low + high) >>> 1;
    if (times[middle] <= time) low = middle;
    else high = middle;
  }
  // The first and last keys hold outside them, and a step holds until the next key
  const span = times[high] - times[low];
  let t = span > 0 ? Math.min(Math.max((time - times[low]) / span, 0), 1) : 0;
  if (interpolation === 'step') t = Math.floor(t);

  const width = path === 'rotation' ? 4 : 3;
  const cubic = interpolation === 'cubic';
  // A cubic key holds an incoming tangent, its value and an outgoing tangent
  const a = cubic ? (low * 3 + 1) * width : low * width;
  const b = cubic ? (high * 3 + 1) * width : high * width;
  let [from, to, leaving, arriving] = [1 - t, t, 0, 0];
  if (cubic) {
    to = t * t * (3 - 2 * t);
    from = 1 - to;
    leaving = t * (1 - t) ** 2 * span;
    arriving = t * t * (t - 1) * span;
  } else if (width === 4) {
    // Interpolate rotations along the great circle between keys, as glTF requires
    let cos = 0;
    for (let c = 0; c < 4; c++) cos += values[a + c] * values[b + c];
    const angle = Math.acos(Math.min(Math.abs(cos), 1));
    if (angle > 0.03) {
      from = Math.sin(from * angle) / Math.sin(angle);
      to = Math.sin(to * angle) / Math.sin(angle);
    }
    if (cos < 0) to = -to;
  }

  let square = 0;
  for (let c = 0; c < width; c++) {
    let value = from * values[a + c] + to * values[b + c];
    if (cubic) value += leaving * values[a + width + c] + arriving * values[b - width + c];
    out[offset + c] = value;
    square += value * value;
  }
  if (width === 4) for (let c = 0; c < 4; c++) out[offset + c] /= Math.sqrt(square);
}

/**
 * Samples `channel` at `time` seconds: it holds a step, mixes linear keys, slerps rotations and
 * follows cubic splines, and holds the first and last keys outside them. `poses.create` bakes a
 * clip's keys the same way.
 *
 * @param channel the keys, as `gltf.read` returns them
 * @param time seconds into the clip
 * @param out the array it fills
 * @returns `out`, a new array unless you pass one, with three numbers, or four for a rotation
 *   `[x, y, z, w]`
 */
export function sample(channel: ChannelData, time: number, out: number[] = []): number[] {
  out.length = channel.path === 'rotation' ? 4 : 3;
  valueAt(channel, time, out, 0);
  return out;
}

/**
 * Returns the clip named `name` among a file's clips. Throws listing the names the file has.
 *
 * @param file what `gltf.read` returns, or anything holding `clips`
 * @param name the clip's name in the file
 * @returns the clip, as the file holds it
 */
export function named(file: { readonly clips: readonly ClipData[] }, name: string): ClipData {
  const found = file.clips.find((each) => each.name === name);
  if (!found) {
    const all = file.clips.map((each) => `'${each.name}'`).join(', ') || 'none';
    throw new Error(`There is no clip named '${name}'; the clips are ${all}.`);
  }
  return found;
}

/**
 * Counts the even gaps `clip` divides into: at `hz` when given, or the fewest its own keys all
 * fall on, so baking keeps them. Keys that no such spacing meets take 60 a second.
 *
 * @hidden
 */
export function gapsOf({ duration, channels }: ClipData, hz?: number): number {
  if (!(duration > 0)) return 0;
  if (hz) return Math.max(1, Math.round(duration * hz));
  const times = new Set(channels.flatMap((channel) => Array.from(channel.times)));
  const sorted = [...times].filter((time) => time >= 0 && time <= duration);
  sorted.sort((a, b) => a - b);
  let least = duration;
  for (let i = 1; i < sorted.length; i++) {
    const gap = sorted[i] - sorted[i - 1];
    if (gap > 1e-4) least = Math.min(least, gap);
  }
  const meets = (gaps: number) =>
    sorted.every((time) => {
      const at = (time / duration) * gaps;
      return Math.abs(at - Math.round(at)) < 0.02;
    });
  const most = Math.max(1, Math.round(duration * 60));
  let own = Math.round(duration / least);
  while (own < most && !meets(own)) own++;
  // Poses mix baked keys in a line, so ones far apart are split until they are 20 a second
  const gaps = own * Math.ceil((duration * 20) / own - 1e-3);
  return meets(own) && gaps <= duration * 120 ? gaps : most;
}

/** These options resample a clip on the CPU. */
export interface ResampleOptions {
  /** Sets keys per second in the clip it returns. Default the spacing of the clip's own keys. */
  readonly hz?: number;
}

/** Evenly spaced key times from 0 to `duration`, at least two. */
const keyTimes = (clip: ClipData, hz?: number) => {
  const gaps = Math.max(gapsOf(clip, hz), 1);
  return Float32Array.from({ length: gaps + 1 }, (_, k) => (k / gaps) * clip.duration);
};

/**
 * Returns a copy of a looping clip that starts `by` seconds in, resampled into linear keys. Use
 * it to line up the clips of a line, so feet land at the same phase.
 *
 * @param clip the looping clip
 * @param by seconds into `clip` the copy starts; a negative value starts before its end
 * @returns a clip as long as `clip`, with every channel resampled
 */
export function shift(clip: ClipData, by: number, options: ResampleOptions = {}): ClipData {
  const { duration } = clip;
  if (!(duration > 0)) return clip;
  const times = keyTimes(clip, options.hz);
  const channels = clip.channels.map((channel) => {
    const width = channel.path === 'rotation' ? 4 : 3;
    const values = new Float32Array(times.length * width);
    for (let k = 0; k < times.length; k++) {
      const at = (((times[k] + by) % duration) + duration) % duration;
      valueAt(channel, at, values, k * width);
    }
    return { ...channel, interpolation: 'linear' as const, times, values };
  });
  return { name: clip.name, duration, channels };
}

/** These options mirror a clip. */
export interface MirrorOptions {
  /** Selects the axis that points from one side of the rig to the other. Default `'x'`. */
  readonly across?: 'x' | 'y' | 'z';
}

/**
 * Returns a copy of `clip` mirrored to the rig's other side. Each channel moves the joint
 * `opposite` names, its positions flip along `across`, and its rotations turn the other way
 * about the two other axes. The rig's sides must be mirror images, as in most humanoid rigs.
 *
 * @param clip the clip to mirror
 * @param opposite the joint on the other side, such as `(joint) => joint.replace(/\.r$/, '.l')`,
 *   or the joint itself for one in the middle
 * @returns a clip with a channel for each of `clip`'s, on the opposite joints
 */
export function mirror(
  clip: ClipData,
  opposite: (joint: string) => string,
  options: MirrorOptions = {},
): ClipData {
  const axis = { x: 0, y: 1, z: 2 }[options.across ?? 'x'];
  const channels = clip.channels.map((channel) => {
    const values = Float32Array.from(channel.values);
    if (channel.path === 'rotation') {
      for (let i = 0; i < values.length; i += 4) {
        for (let c = 0; c < 3; c++) if (c !== axis) values[i + c] = -values[i + c];
      }
    } else if (channel.path === 'position') {
      for (let i = axis; i < values.length; i += 3) values[i] = -values[i];
    }
    return { ...channel, joint: opposite(channel.joint), values };
  });
  return { name: clip.name, duration: clip.duration, channels };
}

/** These options lean a clip. */
export interface LeanOptions extends ResampleOptions {
  /** Gives the clip whose first key the lean is measured from. Default `rest`, the rest pose. */
  readonly from?: ClipData;
}

/** Reads a joint's rotation in its parent's space from `clip`, or at rest where no channel turns it. */
const turning = (clip: ClipData, { joints }: SkinData) => {
  const channels = joints.map(({ name }) =>
    clip.channels.find((each) => each.joint === name && each.path === 'rotation'),
  );
  return (joint: number, time: number) => {
    const turn = quatd.copy(joints[joint].rotation);
    const channel = channels[joint];
    if (channel) valueAt(channel, time, turn, 0);
    return turn;
  };
};

/**
 * Returns the channels of `clip` that move `top` and the joints beneath it, for a layer masked
 * to `top`. The rotation of `top` takes on how the joints above it turn in `clip`, measured from
 * the first key of `options.from`, so the layer turns its joints as the whole clip does. That
 * rotation is resampled into linear keys.
 *
 * @param clip the clip to keep a part of
 * @param skin the joints `clip` moves
 * @param top the joint at the top of the part, as the layer's `joints` names it
 * @returns a clip with the rotation of `top` first, then the channels beneath it
 */
export function lean(
  clip: ClipData,
  skin: SkinData,
  top: string,
  options: LeanOptions = {},
): ClipData {
  const { joints } = skin;
  const at = jointNamed(skin, top);
  const above = joints[at].parent;
  /** How the joints above `top` turn together, in the model's space. */
  const leaning = (turn: ReturnType<typeof turning>, time: number) => {
    let whole = quatd.identity();
    for (let joint = above; joint >= 0; joint = joints[joint].parent) {
      whole = quatd.multiply(turn(joint, time), whole);
    }
    return whole;
  };

  const turn = turning(clip, skin);
  const standing = quatd.conjugate(leaning(turning(options.from ?? rest, skin), 0));
  const times = keyTimes(clip, options.hz);
  const values = new Float32Array(times.length * 4);
  times.forEach((time, k) => {
    const lent = quatd.multiply(standing, leaning(turn, time));
    values.set(quatd.multiply(lent, turn(at, time)), k * 4);
  });

  const beneath = joints.map(() => false);
  joints.forEach(({ parent }, joint) => {
    beneath[joint] = joint === at || (parent >= 0 && beneath[parent]);
  });
  const kept = clip.channels.filter(
    ({ joint, path }) =>
      joints.some(({ name }, k) => beneath[k] && name === joint) &&
      !(joint === top && path === 'rotation'),
  );
  const own = { joint: top, path: 'rotation', interpolation: 'linear', times, values } as const;
  return { name: clip.name, duration: clip.duration, channels: [own, ...kept] };
}
