import { hexToRgb, srgbToLinear } from '@typegpu/color';
import { sdLine } from '@typegpu/sdf';
import { d, std, tgpu } from 'typegpu';

/** Texels across a portrait. */
export const TEXELS = 832;
/** A portrait's units: 1 to each side of its middle, y up. */
const PIXEL = 2 / TEXELS;

/** A linear colour from its CSS code, worked out before a shader compiles. */
export const hex = tgpu.comptime((code: string) => srgbToLinear(hexToRgb(code)));
const INK = hex('#17131f');
const CREAM = hex('#fff6e6');
const PINK = hex('#ff93a6');

/** `color` over `under` inside a shape. */
const lay = (under: d.v3f, distance: number, color: d.v3f) => {
  'use gpu';
  return std.mix(under, color, std.saturate(0.5 - distance / PIXEL));
};

/** A soft shadow round a shape, `blur` units wide. */
const shade = (under: d.v3f, distance: number, blur: number, dark: number) => {
  'use gpu';
  return under * (1 - dark * (1 - std.smoothstep(-blur, blur, distance)));
};

const egg = (p: d.v2f, middle: d.v2f, radius: d.v2f) => {
  'use gpu';
  const q = p - middle;
  const near = std.length(q / radius);
  return (near * (near - 1)) / std.max(std.length(q / (radius * radius)), 1e-4);
};

const line = (p: d.v2f, a: d.v2f, b: d.v2f, width: number) => {
  'use gpu';
  return sdLine(p, a, b) - width;
};

/** A tapering capsule, `from` wide at `a` and `to` wide at `b`. */
const horn = (p: d.v2f, a: d.v2f, b: d.v2f, from: number, to: number) => {
  'use gpu';
  const way = b - a;
  const t = std.saturate(std.dot(p - a, way) / std.dot(way, way));
  return std.length(p - a - way * t) - std.mix(from, to, t);
};

/** A head: a body of colour with its right side in shade. */
const head = (under: d.v3f, p: d.v2f, middle: d.v2f, radius: d.v2f, color: d.v3f) => {
  'use gpu';
  const shape = egg(p, middle, radius);
  const shaded = shade(under, egg(p, middle + d.vec2f(0.02, -0.07), radius), 0.12, 0.4);
  const lit = egg(p, middle + d.vec2f(-0.09, 0.05), radius * d.vec2f(1, 1.02));
  return lay(
    shaded,
    shape,
    std.mix(color, color * d.vec3f(0.74, 0.68, 0.76), std.saturate(0.5 + lit / PIXEL)),
  );
};

const cat = (under: d.v3f, p: d.v2f, m: d.v2f) => {
  'use gpu';
  const fur = hex('#ff9a3d');
  const stripe = hex('#d9601a');
  let c = head(under, p, d.vec2f(0, -1.12), d.vec2f(0.66, 0.68), fur);
  c = lay(c, egg(p, d.vec2f(0, -0.86), d.vec2f(0.26, 0.3)), CREAM);
  c = lay(c, horn(m, d.vec2f(0.42, 0.42), d.vec2f(0.56, 0.78), 0.2, 0.035), fur);
  c = lay(c, horn(m, d.vec2f(0.44, 0.45), d.vec2f(0.54, 0.7), 0.1, 0.015), PINK);
  c = head(c, p, d.vec2f(0, 0.02), d.vec2f(0.74, 0.58), fur);
  c = lay(c, horn(m, d.vec2f(0, 0.6), d.vec2f(0, 0.36), 0.05, 0.015), stripe);
  c = lay(c, horn(m, d.vec2f(0.17, 0.57), d.vec2f(0.13, 0.4), 0.04, 0.012), stripe);
  c = lay(c, horn(m, d.vec2f(0.73, 0.02), d.vec2f(0.56, -0.02), 0.035, 0.01), stripe);
  c = lay(c, horn(m, d.vec2f(0.71, -0.14), d.vec2f(0.55, -0.13), 0.035, 0.01), stripe);
  c = lay(c, egg(m, d.vec2f(0.12, -0.24), d.vec2f(0.19, 0.15)), CREAM);
  c = lay(c, egg(p, d.vec2f(0, -0.36), d.vec2f(0.17, 0.11)), CREAM);
  c = lay(c, horn(m, d.vec2f(0.035, -0.115), d.vec2f(0, -0.16), 0.03, 0.02), hex('#e8536f'));
  c = lay(c, line(m, d.vec2f(0.32, -0.2), d.vec2f(0.86, -0.13), 0.007), CREAM);
  c = lay(c, line(m, d.vec2f(0.32, -0.26), d.vec2f(0.84, -0.3), 0.007), CREAM);
  return c;
};

const owl = (under: d.v3f, p: d.v2f, m: d.v2f) => {
  'use gpu';
  const plume = hex('#6b3fa0');
  let c = lay(under, horn(m, d.vec2f(0.4, 0.45), d.vec2f(0.62, 0.86), 0.16, 0.02), plume);
  c = head(c, p, d.vec2f(0, -0.3), d.vec2f(0.78, 0.98), plume);
  const belly = egg(p, d.vec2f(0, -0.95), d.vec2f(0.5, 0.62));
  c = lay(c, belly, hex('#e9c9ff'));
  // Scallops of breast feathers
  const row = std.floor(p.y * 7);
  const cell = d.vec2f(
    std.fract(p.x * 5 + std.select(d.f32(0), 0.5, std.fract(row / 2) < 0.25)) - 0.5,
    std.fract(p.y * 7) - 0.55,
  );
  c = lay(
    c,
    std.max(
      std.abs(std.length(cell * d.vec2f(0.2, 0.145)) - 0.055) - 0.01,
      std.max(belly + 0.03, 0.02 - cell.y * 0.1 - 0.04),
    ),
    hex('#a878d8'),
  );
  c = shade(c, egg(m, d.vec2f(0.31, 0.11), d.vec2f(0.38, 0.38)), 0.06, 0.35);
  c = lay(c, egg(m, d.vec2f(0.31, 0.15), d.vec2f(0.37, 0.37)), hex('#ffe1a8'));
  c = lay(c, egg(m, d.vec2f(0.31, 0.15), d.vec2f(0.3, 0.3)), hex('#ffb950'));
  c = lay(c, horn(p, d.vec2f(0, 0.06), d.vec2f(0, -0.22), 0.085, 0.015), hex('#ff6a2b'));
  return c;
};

const sheep = (under: d.v3f, p: d.v2f, m: d.v2f) => {
  'use gpu';
  const wool = hex('#fff9ef');
  const curl = hex('#d8cfe6');
  const face = hex('#2b2438');
  const turn = std.atan2(p.x, p.y - 0.05);
  const curls = std.abs(std.sin(turn * 6)) * 0.07;
  let c = shade(under, std.length(p - d.vec2f(0.03, -0.03)) - 0.8, 0.1, 0.3);
  c = lay(c, egg(p, d.vec2f(0, -1.0), d.vec2f(0.95, 0.6)) - 0.02, wool);
  c = lay(c, std.length((p - d.vec2f(0, 0.05)) * d.vec2f(1, 0.98)) - 0.72 - curls, curl);
  c = lay(c, std.length((p - d.vec2f(-0.03, 0.08)) * d.vec2f(1, 0.98)) - 0.69 - curls, wool);
  c = lay(c, horn(m, d.vec2f(0.36, 0.1), d.vec2f(0.74, -0.06), 0.09, 0.12), face);
  c = lay(c, horn(m, d.vec2f(0.44, 0.06), d.vec2f(0.72, -0.06), 0.03, 0.06), hex('#8d5f7e'));
  c = head(c, p, d.vec2f(0, -0.1), d.vec2f(0.43, 0.56), face);
  // The fringe, curl by curl
  c = lay(c, std.length(m - d.vec2f(0.3, 0.38)) - 0.16, curl);
  c = lay(c, std.length(m - d.vec2f(0.3, 0.4)) - 0.155, wool);
  c = lay(c, std.length(m - d.vec2f(0.1, 0.4)) - 0.17, curl);
  c = lay(c, std.length(m - d.vec2f(0.1, 0.42)) - 0.165, wool);
  c = lay(c, egg(m, d.vec2f(0.055, -0.38), d.vec2f(0.022, 0.034)), hex('#0f0b18'));
  return c;
};

const walrus = (under: d.v3f, p: d.v2f, m: d.v2f) => {
  'use gpu';
  const hide = hex('#a5583f');
  let c = head(under, p, d.vec2f(0, -0.75), d.vec2f(0.95, 0.85), hide);
  c = head(c, p, d.vec2f(0, 0.12), d.vec2f(0.68, 0.62), hide);
  c = lay(c, egg(m, d.vec2f(0.42, 0.52), d.vec2f(0.12, 0.03)), hex('#7c3a2a'));
  c = shade(c, horn(m, d.vec2f(0.2, -0.3), d.vec2f(0.24, -0.78), 0.08, 0.03) - 0.02, 0.05, 0.4);
  c = lay(c, horn(m, d.vec2f(0.19, -0.28), d.vec2f(0.22, -0.78), 0.075, 0.022), CREAM);
  c = shade(c, egg(m, d.vec2f(0.24, -0.23), d.vec2f(0.3, 0.23)), 0.06, 0.4);
  c = lay(c, egg(m, d.vec2f(0.23, -0.18), d.vec2f(0.3, 0.23)), hex('#f3b48b'));
  const dots = std.fract(m * d.vec2f(11, 11) + d.vec2f(0.1, 0.4)) - 0.5;
  c = lay(
    c,
    std.max(std.length(dots) / 11 - 0.013, egg(m, d.vec2f(0.24, -0.18), d.vec2f(0.22, 0.16))),
    hex('#8a4630'),
  );
  c = lay(c, egg(p, d.vec2f(0, 0.0), d.vec2f(0.15, 0.1)), INK);
  c = lay(c, egg(p, d.vec2f(-0.04, 0.035), d.vec2f(0.05, 0.02)), hex('#6e6480'));
  return c;
};

const raccoon = (under: d.v3f, p: d.v2f, m: d.v2f) => {
  'use gpu';
  const fur = hex('#8f95a8');
  let c = head(under, p, d.vec2f(0, -1.1), d.vec2f(0.66, 0.66), fur);
  c = lay(c, egg(m, d.vec2f(0.5, 0.5), d.vec2f(0.2, 0.22)), INK);
  c = lay(c, egg(m, d.vec2f(0.5, 0.48), d.vec2f(0.12, 0.14)), hex('#d9dbe6'));
  c = head(c, p, d.vec2f(0, 0.04), d.vec2f(0.76, 0.56), fur);
  c = lay(c, horn(m, d.vec2f(0.24, 0.27), d.vec2f(0.68, 0.12), 0.1, 0.05), CREAM);
  c = lay(c, horn(m, d.vec2f(0.24, 0.05), d.vec2f(0.66, -0.12), 0.2, 0.11), INK);
  c = lay(c, horn(p, d.vec2f(0, 0.58), d.vec2f(0, 0.1), 0.06, 0.035), hex('#4a4b5c'));
  c = lay(c, egg(p, d.vec2f(0, -0.28), d.vec2f(0.3, 0.24)), CREAM);
  c = lay(c, egg(p, d.vec2f(0, -0.13), d.vec2f(0.11, 0.08)), INK);
  return c;
};

const axolotl = (under: d.v3f, p: d.v2f, m: d.v2f) => {
  'use gpu';
  const skin = hex('#ffb3c7');
  const gill = hex('#f0436c');
  let c = d.vec3f(under);
  const comb = std.abs(std.fract(std.length(m) * 14) - 0.5) * 0.05;
  c = lay(c, horn(m, d.vec2f(0.5, 0.2), d.vec2f(0.8, 0.62), 0.09, 0.04) - comb, gill);
  c = lay(c, horn(m, d.vec2f(0.6, 0.05), d.vec2f(0.95, 0.2), 0.09, 0.04) - comb, gill);
  c = lay(c, horn(m, d.vec2f(0.6, -0.12), d.vec2f(0.93, -0.24), 0.09, 0.04) - comb, gill);
  c = head(c, p, d.vec2f(0, -1.0), d.vec2f(0.5, 0.65), skin);
  c = head(c, p, d.vec2f(0, 0.0), d.vec2f(0.74, 0.5), skin);
  c = lay(c, egg(m, d.vec2f(0.5, -0.17), d.vec2f(0.13, 0.08)), hex('#ff7fa0'));
  const spots = std.length(m - d.vec2f(0.12, 0.36)) - 0.03;
  c = lay(c, std.min(spots, std.length(m - d.vec2f(0.22, 0.3)) - 0.02), hex('#ff7fa0'));
  return c;
};

const pigeon = (under: d.v3f, p: d.v2f, m: d.v2f) => {
  'use gpu';
  const grey = hex('#7d8bb0');
  let c = head(under, p, d.vec2f(0, -1.05), d.vec2f(0.85, 0.72), grey);
  const neck = egg(p, d.vec2f(0, -0.42), d.vec2f(0.46, 0.5));
  const sheen = std.mix(
    hex('#13b38b'),
    hex('#b83fc4'),
    std.smoothstep(-0.65, -0.2, p.y + std.abs(p.x) * 0.3),
  );
  const barbs = std.abs(std.fract(p.y * 9 + std.cos(p.x * 14) * 0.25) - 0.5);
  c = shade(c, neck - 0.03, 0.08, 0.35);
  c = lay(c, neck, sheen * (0.75 + 0.5 * barbs));
  c = head(c, p, d.vec2f(0, 0.24), d.vec2f(0.47, 0.47), hex('#93a2c9'));
  c = shade(c, horn(p, d.vec2f(0.01, 0.08), d.vec2f(0.01, -0.2), 0.1, 0.03), 0.04, 0.4);
  c = lay(c, horn(p, d.vec2f(0, 0.1), d.vec2f(0, -0.16), 0.08, 0.025), hex('#3d4056'));
  c = lay(c, egg(m, d.vec2f(0.065, 0.15), d.vec2f(0.085, 0.065)), CREAM);
  c = lay(c, egg(m, d.vec2f(0.26, 0.32), d.vec2f(0.19, 0.19)), hex('#ff7a2f'));
  return c;
};

const sloth = (under: d.v3f, p: d.v2f, m: d.v2f) => {
  'use gpu';
  const fur = hex('#a98763');
  // Arms over the branch it hangs on
  let c = lay(under, line(p, d.vec2f(-1.2, -0.72), d.vec2f(1.2, -0.62), 0.09), hex('#5c3a24'));
  c = head(c, p, d.vec2f(0, -1.0), d.vec2f(0.75, 0.55), fur);
  c = head(c, p, d.vec2f(0, 0.08), d.vec2f(0.68, 0.6), fur);
  c = lay(c, egg(p, d.vec2f(0, 0.02), d.vec2f(0.55, 0.47)), hex('#f1dcb8'));
  c = lay(c, horn(m, d.vec2f(0.22, 0.1), d.vec2f(0.5, -0.1), 0.15, 0.09), hex('#5b3d2a'));
  c = lay(c, horn(p, d.vec2f(-0.06, 0.62), d.vec2f(-0.2, 0.42), 0.08, 0.02), fur);
  c = lay(c, horn(p, d.vec2f(0.06, 0.62), d.vec2f(0.1, 0.4), 0.08, 0.02), fur);
  c = lay(c, egg(p, d.vec2f(0, -0.1), d.vec2f(0.12, 0.08)), INK);
  c = lay(c, horn(m, d.vec2f(0.56, -0.82), d.vec2f(0.5, -0.58), 0.11, 0.09), fur);
  c = lay(c, horn(m, d.vec2f(0.45, -0.62), d.vec2f(0.44, -0.78), 0.022, 0.01), CREAM);
  c = lay(c, horn(m, d.vec2f(0.53, -0.61), d.vec2f(0.53, -0.79), 0.022, 0.01), CREAM);
  return c;
};

const goldfish = (under: d.v3f, p: d.v2f, m: d.v2f) => {
  'use gpu';
  const scale = hex('#ff7526');
  const bubbles = std.min(
    std.length(p - d.vec2f(0.72, 0.62)) - 0.09,
    std.min(std.length(p - d.vec2f(0.6, 0.4)) - 0.05, std.length(p - d.vec2f(-0.76, 0.5)) - 0.065),
  );
  let c = lay(under, std.abs(bubbles) - 0.01, hex('#7fc4ff'));
  c = lay(c, horn(m, d.vec2f(0.4, -0.15), d.vec2f(0.84, -0.4), 0.05, 0.15), hex('#ffb35c'));
  c = lay(c, horn(p, d.vec2f(0, 0.4), d.vec2f(0.05, 0.82), 0.2, 0.05), hex('#ffb35c'));
  c = head(c, p, d.vec2f(0, -0.06), d.vec2f(0.58, 0.68), scale);
  const cell = d.vec2f(
    std.fract(p.x * 6 + std.select(d.f32(0), 0.5, std.fract(std.floor(p.y * 7) / 2) < 0.25)) - 0.5,
    std.fract(p.y * 7) - 0.6,
  );
  const arc = std.max(std.abs(std.length(cell) - 0.45) / 7 - 0.007, cell.y / 7);
  c = lay(
    c,
    std.max(arc, std.max(egg(p, d.vec2f(0, -0.06), d.vec2f(0.54, 0.64)), p.y + 0.36)),
    hex('#d94a10'),
  );
  c = lay(c, egg(p, d.vec2f(0, -0.3), d.vec2f(0.2, 0.17)), hex('#ffc27a'));
  return c;
};

const dog = (under: d.v3f, p: d.v2f, m: d.v2f) => {
  'use gpu';
  const coat = hex('#b86a35');
  const ear = hex('#6b3417');
  let c = head(under, p, d.vec2f(0, -1.1), d.vec2f(0.66, 0.66), CREAM);
  c = lay(c, line(m, d.vec2f(0, -0.62), d.vec2f(0.45, -0.52), 0.065), hex('#e2334b'));
  c = head(c, p, d.vec2f(0, 0.08), d.vec2f(0.6, 0.62), coat);
  c = lay(c, horn(p, d.vec2f(0, 0.62), d.vec2f(0, 0.1), 0.05, 0.16), CREAM);
  c = shade(c, horn(m, d.vec2f(0.55, 0.4), d.vec2f(0.76, -0.22), 0.13, 0.2), 0.08, 0.35);
  c = lay(c, horn(m, d.vec2f(0.53, 0.44), d.vec2f(0.76, -0.18), 0.13, 0.2), ear);
  c = lay(c, egg(p, d.vec2f(0, -0.23), d.vec2f(0.34, 0.27)), CREAM);
  c = lay(c, egg(p, d.vec2f(0, -0.08), d.vec2f(0.15, 0.105)), INK);
  c = lay(c, egg(p, d.vec2f(-0.045, -0.045), d.vec2f(0.045, 0.02)), hex('#8b8299'));
  c = lay(c, std.length(p - d.vec2f(0.0, -0.74)) - 0.075, hex('#ffc53a'));
  return c;
};

const llama = (under: d.v3f, p: d.v2f, m: d.v2f) => {
  'use gpu';
  const wool = hex('#fff1dc');
  const tan = hex('#e6b98a');
  let c = lay(under, horn(m, d.vec2f(0.26, 0.42), d.vec2f(0.4, 0.84), 0.1, 0.03), tan);
  c = lay(c, horn(m, d.vec2f(0.28, 0.46), d.vec2f(0.38, 0.76), 0.04, 0.012), PINK);
  const fluff = std.sin(p.y * 24) * 0.018;
  c = lay(c, std.abs(p.x) - 0.37 - fluff + std.select(d.f32(0), 1, p.y > 0), wool);
  const scarf = std.max(std.abs(p.x) - 0.42, std.abs(p.y + 0.72) - 0.09);
  c = lay(c, scarf, hex('#2f5bea'));
  c = lay(c, std.max(scarf, std.abs(std.fract(p.x * 5) - 0.5) / 5 - 0.03), hex('#ffc53a'));
  c = head(c, p, d.vec2f(0, 0.1), d.vec2f(0.46, 0.5), wool);
  c = lay(c, std.length(m - d.vec2f(0.17, 0.52)) - 0.15, wool);
  c = lay(c, std.length(p - d.vec2f(0, 0.62)) - 0.19, wool);
  c = shade(c, egg(p, d.vec2f(0.01, -0.19), d.vec2f(0.26, 0.23)), 0.05, 0.3);
  c = lay(c, egg(p, d.vec2f(0, -0.16), d.vec2f(0.26, 0.23)), tan);
  c = lay(c, horn(m, d.vec2f(0.07, -0.04), d.vec2f(0.04, -0.08), 0.02, 0.012), INK);
  return c;
};

const frog = (under: d.v3f, p: d.v2f, m: d.v2f) => {
  'use gpu';
  const skin = hex('#58b947');
  let c = head(under, p, d.vec2f(0, -1.0), d.vec2f(0.8, 0.62), skin);
  c = lay(c, egg(m, d.vec2f(0.42, 0.38), d.vec2f(0.29, 0.29)), skin);
  c = head(c, p, d.vec2f(0, -0.12), d.vec2f(0.84, 0.48), skin);
  c = lay(c, egg(m, d.vec2f(0.42, 0.38), d.vec2f(0.27, 0.27)), skin);
  c = lay(
    c,
    std.max(egg(p, d.vec2f(0, -0.16), d.vec2f(0.78, 0.42)), p.y + 0.2 - p.x * p.x * 0.25),
    hex('#d8ef9a'),
  );
  c = lay(c, egg(m, d.vec2f(0.62, -0.12), d.vec2f(0.1, 0.06)), hex('#ff8f7a'));
  c = lay(c, std.length(m - d.vec2f(0.07, 0.06)) - 0.018, hex('#2a6b2c'));
  return c;
};

/** How an animal is seen: its name and line, and the colour behind it. */
export const ANIMALS = [
  { name: 'Biscuit', says: 'I did not ask for this', behind: '#2f5bea', likes: '1.2k' },
  { name: 'Night Shift', says: 'good morning', behind: '#ffb62e', likes: '803' },
  { name: 'Barbara', says: 'felt cute, may delete', behind: '#7cc4ff', likes: '4.4k' },
  { name: 'Reginald', says: 'shaved this morning', behind: '#0d9a92', likes: '967' },
  { name: 'Not Me', says: 'wrong bin, sorry', behind: '#ff7437', likes: '12k' },
  { name: 'Gill', says: 'still smiling', behind: '#0f6b50', likes: '2.1k' },
  { name: 'Kevin', says: 'passport photo', behind: '#c9adff', likes: '71' },
  { name: 'Soon', says: 'posted on Tuesday', behind: '#9fd356', likes: '3' },
  { name: 'Wanda', says: 'wait, who is this', behind: '#1b2f7d', likes: '518' },
  { name: 'Gravy', says: 'is that a ball', behind: '#8fe3c5', likes: '9.9k' },
  { name: 'Paulina', says: 'it was windy', behind: '#ff5a5a', likes: '640' },
  { name: 'Damp Steve', says: 'new haircut', behind: '#ff9cc4', likes: '2.7k' },
] as const;

const BEHIND = tgpu.const(
  d.arrayOf(d.vec4f, ANIMALS.length),
  ANIMALS.map(({ behind }) => d.vec4f(hex(behind), 1)),
);

/** Paints animal `which` at `p`, without its eyes and mouth. */
export const paintAnimal = (p: d.v2f, which: number) => {
  'use gpu';
  const m = d.vec2f(std.abs(p.x), p.y);
  const plain = BEHIND.$[which].xyz;
  const under = lay(plain, std.length(p - d.vec2f(0, 0.02)) - 0.86, plain * 0.8 + 0.12);
  switch (which) {
    case 0:
      return cat(under, p, m);
    case 1:
      return owl(under, p, m);
    case 2:
      return sheep(under, p, m);
    case 3:
      return walrus(under, p, m);
    case 4:
      return raccoon(under, p, m);
    case 5:
      return axolotl(under, p, m);
    case 6:
      return pigeon(under, p, m);
    case 7:
      return sloth(under, p, m);
    case 8:
      return goldfish(under, p, m);
    case 9:
      return dog(under, p, m);
    case 10:
      return llama(under, p, m);
    default:
      return frog(under, p, m);
  }
};
