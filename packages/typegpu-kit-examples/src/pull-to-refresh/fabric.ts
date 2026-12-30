import { shading } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std } from 'typegpu';
import { hex } from './animals.ts';
import { LABEL, PAGE, type Cards } from './cards.ts';
import { BAR_FRONT, type Cloth } from './cloth.ts';
import { animalOf, type Faces } from './faces.ts';
import { POST } from './layout.ts';
import type { Thread } from './page.ts';

/** Towards the lamp, from the upper left in front of the page. */
export const SUN = d.vec3f(-0.46, 0.6, 0.86);
/** Light from all round and from the lamp, which together show a flat page in its own colours. */
const ROUND = d.vec3f(0.4, 0.42, 0.5);
const LAMP = d.vec3f(0.6, 0.58, 0.5);
/** How directly the lamp meets a flat page. */
const HEAD_ON = SUN.z / Math.hypot(SUN.x, SUN.y, SUN.z);
/** Stitches of the knit in a world unit, across and down. */
const KNIT = d.vec2f(84, 118);
/** Width of the hem, and its thread. */
const HEM = 0.036;
const COTTON = hex('#2f5bea');

/** The jersey the feed is printed on: its print, its knit, its hem and how it takes the light. */
export function createFabric(cloth: Cloth, cards: Cards, faces: Faces) {
  const { plan } = cloth;

  /** How far above the page's lower edge a place on it is. */
  const hemOf = (print: d.v2f) => {
    'use gpu';
    return d.f32(plan.$.size.y - 1) * plan.$.spacing - plan.$.rolled - print.y;
  };

  /** What is printed at a place on the page. */
  const printAt = (print: d.v2f, dx: d.v2f, dy: d.v2f) => {
    'use gpu';
    const step = plan.$.post + plan.$.gap;
    const across = (print.x + plan.$.half - plan.$.gap) / step;
    const column = std.floor(across);
    const below = (print.y - plan.$.gap) / plan.$.pitch;
    const onPage = std.floor(below);
    const at = d.vec2f((across - column) * step, (below - onPage) * plan.$.pitch) / plan.$.post;
    const line = d.i32(onPage) - faces.notice.$.rows;
    if (column < 0 || column >= d.f32(plan.$.columns) || at.x > 1 || at.y > POST.height) {
      return PAGE;
    }
    const which = animalOf(d.i32(column), line, d.i32(plan.$.columns));
    const printed = cards.sample(which, at, dx / plan.$.post, dy / plan.$.post);
    if (at.y > POST.portrait) {
      return printed;
    }
    const pixel = ((std.length(dx) + std.length(dy)) / plan.$.post) * 1.1;
    const p = d.vec2f(at.x * 2 - 1, POST.portrait - at.y * 2);
    return faces.over(printed, p, pixel, d.i32(column), line);
  };

  /** The care label under each column of posts, which reads right when the hem flips up. */
  const sewnOn = (back: d.v3f, print: d.v2f, dx: d.v2f, dy: d.v2f) => {
    'use gpu';
    const step = plan.$.post + plan.$.gap;
    const across = std.fract((print.x + plan.$.half - plan.$.gap) / step) * step;
    const at = d.vec2f(across, hemOf(print)) / plan.$.post;
    const flip = d.vec2f(1, -1) / plan.$.post;
    const thin = std.max(std.length(dx), std.length(dy)) / plan.$.post;
    const edge = sdRoundedBox2d(at - LABEL.middle, LABEL.half, 0.01);
    let label = cards.sample(LABEL.layer, at, dx * flip, dy * flip);
    const seam = std.abs(edge + 0.02) - 0.003;
    const dash = std.step(0.4, std.fract((at.x + at.y) * 34));
    label = std.mix(label, COTTON, std.saturate(0.5 - seam / thin) * dash);
    return std.mix(back, label, std.saturate(0.5 - edge / thin));
  };

  /** Lit colour of the page at a thread. */
  return (thread: d.Infer<typeof Thread>) => {
    'use gpu';
    const print = thread.print;
    const dx = std.dpdx(print);
    const dy = std.dpdy(print);
    const point = shading.pointAt(thread.world, std.normalize(thread.normal));
    const behind = std.dot(point.normal, point.view) < 0;
    if (behind) {
      point.normal *= -1;
    }
    const normal = point.normal;

    let color = printAt(print, dx, dy);
    // Stretched jersey shows its white core between the inked stitches
    const pull = std.saturate((std.max(thread.look.y, thread.look.z) - 1.12) * 0.75);
    // which dark ink, that of the eyes above all, hides better
    const pale = std.smoothstep(0.02, 0.3, std.dot(color, d.vec3f(0.21, 0.72, 0.07)));
    color = std.mix(color, PAGE, pull * std.mix(0.12, 0.42, pale));
    if (behind) {
      color = std.mix(PAGE * d.vec3f(0.97, 0.94, 0.9), color, 0.24);
      color = sewnOn(color, print, dx, dy);
    }

    // The knit: columns of interlocked Vs, faded out before they get finer than the pixels
    const stitch = print * KNIT;
    const lean = std.abs(std.fract(stitch.x) - 0.5);
    const loop = std.abs(std.fract(stitch.y + lean * 1.2) - 0.5) * 2;
    // Nor where the cloth is sheared so far that its Vs run into zigzags
    const fine = std.length(dx * KNIT);
    const tall = std.length(dy * KNIT);
    const sheared = std.abs(dx.x * dy.y - dx.y * dy.x) * KNIT.x * KNIT.y * 2;
    const even = std.smoothstep(0.3, 0.75, sheared / (fine * fine + tall * tall + 1e-6));
    const seen = std.smoothstep(0.55, 0.16, std.max(fine, tall)) * even;
    const depth = std.smoothstep(0.1, 0.6, loop) * std.smoothstep(0.5, 0.38, lean);
    // Pressed flat it hardly shows, so that the page passes for a screen
    const worked = std.saturate((1 - thread.look.x) * 6 + std.abs(thread.look.z - 1) * 5);
    const relief = 0.03 + 0.09 * worked + pull * 0.3 + std.select(d.f32(0), d.f32(0.14), behind);
    color *= 1 - seen * relief * (1 - depth);

    // The hem, folded over and sewn down
    const lower = hemOf(print);
    const side = plan.$.reach - std.abs(print.x);
    const edge = std.min(lower, side);
    const along = std.select(print.x, print.y, side < lower);
    const thin = std.max(std.length(dx), std.length(dy));
    const fold = std.smoothstep(thin * 1.5, 0, std.abs(edge - HEM));
    const seam = std.smoothstep(
      0.0035 + thin * 0.5,
      0.0035 - thin * 0.5,
      std.abs(edge - HEM * 0.72),
    );
    color *= 1 - 0.22 * fold;
    color = std.mix(color, COTTON, seam * std.step(0.35, std.fract(along * 28)));

    const facing = std.dot(normal, shading.towardsSun());
    // The bar lies so close that its shadow on the page is a soft edge
    const below = plan.$.slot - thread.world.y;
    const under = (1 - std.smoothstep(0.04, 0.05, below)) * std.step(thread.world.z, BAR_FRONT);
    const lit = std.mix(shading.sunShare(point), std.smoothstep(-0.02, 0.045, below), under);
    // A little light comes through from the other side
    const lamp = (std.max(facing, 0) * lit) / HEAD_ON + std.max(-facing, 0) * 0.6;
    const graze = 1 - std.saturate(std.dot(normal, point.view));
    const sheen = graze * graze * graze * (0.1 + 0.25 * lit) * thread.look.x;
    const open = thread.look.x;
    const light = ROUND * (open * (0.55 + 0.45 * open)) + LAMP * lamp;
    return d.vec4f(color * light + PAGE * sheen, 1);
  };
}
