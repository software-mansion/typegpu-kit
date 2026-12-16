// Sets of variants, such as those a cell may still hold, with a bit for each

import { d, std } from 'typegpu';

/** The most variants a set holds. */
export const MAX_VARIANTS = 64;
export const Options = d.vec2u;

/** The set of one variant. */
export const only = (variant: number) => {
  'use gpu';
  const bit = d.u32(1) << (variant & 31);
  return std.select(d.vec2u(bit, 0), d.vec2u(0, bit), variant >= 32);
};

/** What two sets share. */
export const both = (a: d.v2u, b: d.v2u) => {
  'use gpu';
  return d.vec2u(a.x & b.x, a.y & b.y);
};

export const either = (a: d.v2u, b: d.v2u) => {
  'use gpu';
  return d.vec2u(a.x | b.x, a.y | b.y);
};

export const without = (options: d.v2u, variant: number) => {
  'use gpu';
  const left = only(variant);
  return d.vec2u(options.x & ~left.x, options.y & ~left.y);
};

export const has = (options: d.v2u, variant: number) => {
  'use gpu';
  return std.any(std.ne(both(options, only(variant)), d.vec2u()));
};

export const countIn = (options: d.v2u) => {
  'use gpu';
  return std.countOneBits(options.x) + std.countOneBits(options.y);
};

/** The variant that comes `nth` from 0. */
export const optionOf = (options: d.v2u, nth: number) => {
  'use gpu';
  const below = std.countOneBits(options.x);
  const high = nth >= below;
  let bits = std.select(options.x, options.y, high);
  let left = std.select(nth, nth - below, high);
  // Bounded, as an `nth` past the last one would hang the GPU
  for (let k = d.u32(0); k < 32; k++) {
    if (left === 0) break;
    bits = bits & (bits - 1);
    left--;
  }
  return std.firstTrailingBit(bits) + std.select(d.u32(0), 32, high);
};

/** The first variant, which is the only one once a cell is decided, or 0 with none. */
export const firstOf = (options: d.v2u) => {
  'use gpu';
  if (options.x !== 0) return std.firstTrailingBit(options.x);
  if (options.y !== 0) return std.firstTrailingBit(options.y) + 32;
  return d.u32(0);
};
