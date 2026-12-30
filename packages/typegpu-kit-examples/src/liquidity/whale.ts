import { d, std } from 'typegpu';

/** Half its length, half its width and half its height, in world units. */
const LONG = 2.55;
const WIDE = 0.92;
const TALL = 1.1;
/** How far back from the glass it lies. */
const BACK = 1.75;
/** Heights of its middle: under the floor, and stranded in the pool. */
const HIDDEN = -2.2;
const UP_TO = 1.75;

/** Where a point of the land lies on the whale: along it from its head at -1, and across it. */
export const onWhale = (at: d.v2f, x: number) => {
  'use gpu';
  return d.vec2f((at.x - x) / LONG, at.y - BACK);
};

/** How full its body is along its length. */
const girth = (s: number) => {
  'use gpu';
  const head = std.sqrt(std.saturate(1 - std.max(-(s + 0.42) / 0.58, 0) ** 4));
  const tail = 1 - 0.86 * std.smoothstep(-0.15, 0.95, s);
  return head * tail;
};

export const whaleMiddle = (up: number) => {
  'use gpu';
  return std.mix(HIDDEN, UP_TO, up);
};

/** Height of the whale's back over a point of the land, or far below where it is not. */
export const whaleTop = (at: d.v2f, whale: d.v2f) => {
  'use gpu';
  const p = onWhale(at, whale.x);
  if (whale.y <= 0 || std.abs(p.x) > 1.2 || std.abs(p.y) > 1.6) {
    return d.f32(-9);
  }
  const middle = whaleMiddle(whale.y);
  let top = d.f32(-9);
  if (std.abs(p.x) < 1) {
    const full = girth(p.x);
    const side = p.y / (WIDE * full + 0.001);
    if (std.abs(side) < 1) {
      top = middle + (TALL * full + 0.12 * p.x) * std.sqrt(1 - side * side);
    }
  }
  // The fin on its back leans towards the tail
  const fin = std.saturate(1 - std.abs(p.x - 0.34) / 0.13);
  const lean = std.smoothstep(0.21, 0.42, p.x) * std.smoothstep(0.47, 0.44, p.x);
  if (std.abs(p.y) < 0.07 * std.sqrt(fin)) {
    top = std.max(top, middle + 0.5 + lean * 0.75);
  }
  // Its flukes stand out of the water
  const spread = std.abs(p.y);
  const reach = std.saturate(1 - spread / 1.15);
  const sweep = 0.95 + spread * 0.13;
  const blade = 0.085 * std.sqrt(reach) + 0.02;
  if (std.abs(p.x - sweep) < blade && spread < 1.15) {
    const notch = std.smoothstep(0, 0.22, spread) * 0.25;
    top = std.max(top, middle + 0.55 + notch + spread * 0.55);
  }
  return top;
};
