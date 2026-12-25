const f32Scratch = /* @__PURE__ */ new Float32Array(1);
const u32Scratch = /* @__PURE__ */ new Uint32Array(f32Scratch.buffer);

/** Packs a float into IEEE-754 half-float bits (round-to-nearest-even, clamped to ±65504). */
export function floatToHalf(value: number): number {
  if (Number.isNaN(value)) return 0;
  f32Scratch[0] = Math.min(Math.max(value, -65_504), 65_504);
  const bits = u32Scratch[0]!;
  const sign = (bits >>> 16) & 0x8000;
  const exponent = (bits >>> 23) & 0xff;
  if (exponent < 102) return sign;
  let wide = (bits & 0x7fffffff) - (112 << 23);
  let shift = 13;
  if (exponent <= 112) {
    wide = (bits & 0x7fffff) | 0x800000;
    shift = 126 - exponent;
  }
  const even = (wide >>> shift) & 1;
  return sign | ((wide + (1 << (shift - 1)) - 1 + even) >>> shift);
}
