import { shading } from '@typegpu/kit';
import * as cameras from '@typegpu/kit/cameras';
import { srgbToLinear } from '@typegpu/color';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import { CELL, NAME, PATCHES, SPACING } from './layout.ts';
import { ROWS_OF_PAGE, type Page } from './page.ts';

/** Metres between lines of stitching. */
const ROW = CELL * SPACING;
/** Puckers along the stitching: height, spacing, and how far they run out from it, in metres. */
const PUCKER = { high: 0.0042, apart: 0.052, run: 0.05 };

const paint = (r: number, g: number, b: number) => srgbToLinear(d.vec3f(r, g, b));
const COTTON = paint(0.93, 0.87, 0.785);
export const GINGHAM = paint(0.36, 0.53, 0.76);
const THREAD = paint(0.8, 0.66, 0.52);
const CORAL = paint(0.88, 0.2, 0.12);
const BUTTER = paint(0.96, 0.64, 0.16);
const INDIGO = paint(0.15, 0.24, 0.5);
const COCOA = paint(0.3, 0.16, 0.12);

/** How much brighter than its dye a lit patch is. */
const LIGHT = 1.1;

/** The page's share of height that the name of the morning takes. */
const NAME_ROWS = ROWS_OF_PAGE.label[1] - ROWS_OF_PAGE.label[0];

/** A drawn point of the duvet. */
export const Fabric = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  /** Metres on the fabric from its corner at the pillow, on the left. */
  cloth: d.vec2f,
  /** 1 on the lining. */
  lining: d.f32,
  /** How the surface curves: above 0 in a crease. */
  crease: d.f32,
});

/** Distance from `at` to a rounded patch, in metres. */
const patchAt = (at: d.v2f, patch: d.v4f) => {
  'use gpu';
  const round = d.f32(0.085);
  const q = std.abs(at - patch.xy) - patch.zw + round;
  return std.length(std.max(q, d.vec2f())) + std.min(std.max(q.x, q.y), 0) - round;
};
const patchOf = (p: (typeof PATCHES)[keyof typeof PATCHES]) => d.vec4f(p.x, p.y, p.halfX, p.halfY);
const SNOOZE = patchOf(PATCHES.snooze);
const STOP = patchOf(PATCHES.stop);

/** Height of the puckers the thread pulls into the fabric. */
export const puckers = (cloth: d.v2f) => {
  'use gpu';
  const cell = cloth / ROW;
  const off = (0.5 - std.abs(std.fract(cell) - 0.5)) * ROW;
  const wander = perlin2d.sample(cloth * 9) * 2.4;
  const waves = std.sin((cloth.yx / PUCKER.apart) * (Math.PI * 2) + wander + cell.yx * 2.1);
  const reach = std.smoothstep(d.vec2f(), d.vec2f(0.012), off) * std.exp(off * (-1 / PUCKER.run));
  return std.dot(waves, reach) * PUCKER.high;
};

/** A woven thread pattern, faded where threads are finer than pixels. */
const weave = (cloth: d.v2f) => {
  'use gpu';
  const at = cloth * 420;
  const seen = std.saturate(1.4 - std.length(std.fwidth(at)) * 0.9);
  const over = std.sin(at.x * Math.PI) * std.sin(at.y * Math.PI);
  return over * seen;
};

/** Dashes of thread along a line `off` metres away, `along` metres down it. */
const stitches = (off: number, along: number, soft: number) => {
  'use gpu';
  const dash = std.abs(std.fract(along / 0.021) - 0.5) * 0.021;
  const ends = std.smoothstep(0.0075 + soft * 0.5, 0.0075 - soft * 0.5, dash);
  return std.smoothstep(0.0022 + soft, 0.0022 - soft * 0.3, std.abs(off)) * ends;
};

/** How the duvet looks up close: cotton, a gingham lining, stitching, patches and embroidery. */
export function createSewing(root: TgpuRoot, page: Page['ink']) {
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  /** How far Snooze and Stop are pressed in, and how brightly Snooze is lit, from 0 to 1. */
  const pressed = root.createUniform(d.vec4f);

  const pixelOf = (vertex: d.Infer<typeof Fabric>) => {
    'use gpu';
    const cloth = vertex.cloth;
    const soft = std.length(std.fwidth(cloth)) * 0.6;
    const slopeX = std.dpdx(cloth);
    const slopeY = std.dpdy(cloth);
    const eye = std.normalize(cameras.current.$.position - vertex.world);
    let normal = std.normalize(vertex.normal);
    // A layer seen from its inside has slipped through the other one, so it draws as that one
    const inside = std.dot(normal, eye) < -0.08;
    normal = std.select(normal, std.neg(normal), inside);
    const lining = std.select(vertex.lining, 1 - vertex.lining, inside) > 0.5;
    const thread = weave(cloth);

    const cell = std.fract(cloth / ROW + 0.5) - 0.5;
    const off = std.abs(cell) * ROW;
    const seam = std.min(off.x, off.y);
    let color = COTTON * (1 + perlin2d.sample(cloth * 2.3) * 0.035);
    let rough = d.f32(0.82);
    let sewn = d.f32(0);

    if (lining) {
      const bands = std.smoothstep(
        d.vec2f(0.25) - soft * 9,
        d.vec2f(0.25) + soft * 9,
        std.abs(std.fract(cloth * 9) - 0.5),
      );
      color = std.mix(COTTON, GINGHAM, (bands.x + bands.y) * 0.5);
    } else {
      sewn = std.max(stitches(off.x, cloth.y, soft), stitches(off.y, cloth.x, soft));
      const snooze = patchAt(cloth, SNOOZE);
      const stop = patchAt(cloth, STOP);
      const patch = std.min(snooze, stop);
      const isStop = stop < snooze;
      // The shadow the patch's thickness leaves on the cotton
      color *= 1 - 0.35 * std.smoothstep(0.02, 0, patch);
      const cover = std.smoothstep(soft * 0.5, -soft * 0.5, patch);
      const dye = std.select(BUTTER, CORAL, isStop);
      const ink = std.select(COCOA, COTTON, isStop);
      const middle = std.select(SNOOZE.xy, STOP.xy, isStop);
      const local = (cloth - middle) / d.vec2f(0.8, 0.31) + 0.5;
      const uv = d.vec2f(
        local.x,
        (local.y + std.select(d.f32(0), d.f32(1), isStop)) * ROWS_OF_PAGE.snooze[1],
      );
      const inked = std.textureSampleGrad(
        page.$,
        smooth.$,
        uv,
        slopeX * d.vec2f(1 / 0.8, ROWS_OF_PAGE.snooze[1] / 0.31),
        slopeY * d.vec2f(1 / 0.8, ROWS_OF_PAGE.snooze[1] / 0.31),
      ).x;
      const within = std.saturate(std.sign(0.5 - std.abs(local.y - 0.5)));
      const push = std.select(pressed.$.x, pressed.$.y, isStop);
      // Satin stitch runs across the letters
      const satin = 0.93 + 0.07 * std.sin(cloth.x * 900) * std.saturate(1.2 - soft * 900);
      let felt = dye * (1 + thread * 0.1) * (1 - push * 0.32);
      const border = stitches(patch + 0.02, cloth.x + cloth.y, soft);
      felt = std.mix(felt, std.mix(dye, COTTON, 0.65), border * 0.9);
      felt = std.mix(felt, ink * satin, inked * within);
      felt *= 1 + std.select(pressed.$.z, 0, isStop) * LIGHT;
      color = std.mix(color, felt, cover);
      sewn *= 1 - cover;
      // The name of the morning, embroidered straight onto the cotton
      const name = (cloth - d.vec2f(NAME.x, NAME.y)) / d.vec2f(NAME.width, NAME.height) + 0.5;
      const row = d.vec2f(1 / NAME.width, NAME_ROWS / NAME.height);
      const written = std.textureSampleGrad(
        page.$,
        smooth.$,
        d.vec2f(name.x, ROWS_OF_PAGE.label[0] + name.y * NAME_ROWS),
        slopeX * row,
        slopeY * row,
      ).x;
      const inName = std.all(std.gt(name, d.vec2f())) && std.all(std.lt(name, d.vec2f(1)));
      const floss = written * std.select(d.f32(0), d.f32(0.94), inName);
      color = std.mix(color, INDIGO * satin, floss);
      sewn *= 1 - floss;
      rough = std.mix(rough, 0.7, cover);
    }
    color = std.mix(color, THREAD, sewn * 0.75);
    // Creases gather shade, and light that has bounced between folds comes back warmer
    const deep = std.saturate(vertex.crease * 2.2 + 0.06 * std.smoothstep(0.02, 0, seam));
    const open = 1 - deep * 0.62;
    color *= std.mix(d.vec3f(1), d.vec3f(1, 0.9, 0.8), deep);
    normal = std.normalize(normal + eye * (thread * 0.02));

    const point = shading.pointAt(vertex.world, normal);
    const material = shading.Material();
    material.color = d.vec3f(color);
    material.roughness = rough;
    material.occlusion = open;
    let lit = shading.shade(material, point);
    // Fuzz catches light at grazing angles, and filled cotton lets some light through its edges
    const graze = std.pow(1 - std.saturate(std.dot(normal, eye)), 4);
    const env = shading.settings();
    const sun = shading.towardsSun();
    const wrap = std.saturate(std.dot(normal, sun) * 0.5 + 0.5);
    lit += color * env.skyTop * (graze * 0.35 * env.skyIntensity * open);
    lit += color * env.sunColor * (env.sunIntensity * wrap * wrap * 0.05 * open);
    return d.vec4f(lit, 1);
  };

  return { pressed, pixelOf };
}
