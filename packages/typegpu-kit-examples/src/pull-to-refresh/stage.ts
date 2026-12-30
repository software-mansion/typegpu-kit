import { cameras, passes, pipelines, shading, text, type Font } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import { ANIMALS, hex } from './animals.ts';
import type { Cards } from './cards.ts';
import { BAR_FRONT, WALL, type Cloth } from './cloth.ts';
import type { Faces } from './faces.ts';
import { POST, type Layout } from './layout.ts';

const BACK = hex('#201b3d');
const BLOCK = hex('#383159');
const GLEAM = hex('#5a5088');
const WHITE = hex('#ffffff');
const FIELD = hex('#efecf3');
const INK = hex('#17131f');
const COBALT = hex('#2f5bea');
const RED = hex('#ff2f4a');
/** The rounded lower edge of the app bar. */
const LIP = 0.02;
const LIP_STEPS = 6;
/** Height of the bar's row above its edge. */
const MIDDLE = 0.093;
/** The animal signed in. */
const OWNER = ANIMALS.findIndex(({ name }) => name === 'Damp Steve');
/** Radius of the dot that shows a finger. */
const DOT = 0.062;

const Bar = d.struct({
  /** Turn of the ring that shows how far the page is pulled, and how full it is. */
  turn: d.f32,
  full: d.f32,
  /** Where the logo looks. */
  gaze: d.vec2f,
  /** The finger, and how plainly it shows. */
  finger: d.vec4f,
  /** 1 while the finger holds the page. */
  held: d.f32,
  /** How hard the page is pulled, and 1 once that was too far. */
  swell: d.f32,
  alarm: d.f32,
  /** Light of the sweep over the empty wall. */
  loading: d.f32,
});

const Solid = d.struct({ position: d.vec4f, world: d.vec3f, normal: d.vec3f });
const Spot = d.struct({ position: d.vec4f, local: d.vec2f });

/** Coverage of a pixel `thin` units wide by a shape. */
const cover = (distance: number, thin: number) => {
  'use gpu';
  return std.saturate(0.5 - distance / thin);
};

/** Corners of a quad's two triangles, -1 to 1. */
const corner = (index: number) => {
  'use gpu';
  const x = std.select(d.f32(-1), d.f32(1), index === 1 || index === 3 || index === 4);
  const y = std.select(d.f32(-1), d.f32(1), index === 2 || index === 4 || index === 5);
  return d.vec2f(x, y);
};

/** Half the width of the bar's field, between the logo and the avatar. */
const fieldOf = (half: number) => {
  'use gpu';
  return std.min(half - 0.175, 0.44);
};

/** What stands round the page: the wall behind it with its placeholders, and the app bar. */
export function createStage(root: TgpuRoot, cloth: Cloth, faces: Faces, cards: Cards, font: Font) {
  const { plan } = cloth;
  const bar = root.createUniform(Bar);

  /** How much the field grows as the page is pulled, and how it shakes past the limit. */
  const swellOf = () => {
    'use gpu';
    // On a phone there is less room before the logo
    const room = (plan.$.half - 0.152) / fieldOf(plan.$.half) - 1;
    return 1 + std.min(room, 0.18) * (0.55 * bar.$.swell + 0.45 * bar.$.alarm);
  };
  const shakeAt = () => {
    'use gpu';
    const seconds = faces.notice.$.seconds;
    return d.vec2f(std.sin(seconds * 71), std.sin(seconds * 53)) * (0.007 * bar.$.alarm);
  };

  const wall = passes.drawing({
    Vertex: Solid,
    label: 'wall',
    draw: (pass) => pass.draw(6),
    at: (vertex) => {
      'use gpu';
      const world = d.vec3f(corner(vertex) * d.vec2f(plan.$.half * 2 + 1, 2.4), WALL);
      return Solid({ position: cameras.toClip(world), world, normal: d.vec3f(0, 0, 1) });
    },
    pixelOf: ({ world }) => {
      'use gpu';
      const step = plan.$.post + plan.$.gap;
      const across = (world.x + plan.$.half - plan.$.gap) / step;
      const down = (plan.$.slot - world.y - plan.$.gap) / plan.$.pitch;
      const at = d.vec2f(std.fract(across) * step, std.fract(down) * plan.$.pitch) / plan.$.post;
      const thin = std.fwidth(world.x) / plan.$.post;
      // A grey post: its portrait, its name and the line under it
      const half = d.vec2f(0.5, POST.portrait / 2);
      const portrait = sdRoundedBox2d(at - half, half, 0.055);
      const name = sdRoundedBox2d(at - d.vec2f(0.2, 0.968), d.vec2f(0.19, 0.021), 0.02);
      const says = sdRoundedBox2d(at - d.vec2f(0.29, 1.046), d.vec2f(0.28, 0.016), 0.015);
      const block = std.saturate(0.5 - std.min(portrait, std.min(name, says)) / thin);
      const sweep = std.fract((world.x * 0.8 - world.y * 0.25) / 3 - faces.notice.$.seconds * 0.75);
      const gleam = std.smoothstep(0.3, 0.5, sweep) * std.smoothstep(0.7, 0.5, sweep);
      const gray = std.mix(BLOCK, GLEAM, gleam * (0.35 + 0.65 * bar.$.loading));
      const lit = shading.sunShare(shading.pointAt(world, d.vec3f(0, 0, 1)));
      return d.vec4f(std.mix(BACK, gray, block) * (0.42 + 0.58 * lit), 1);
    },
  });

  /** The bar's profile: down its front, round its lip and back under it. */
  const barAt = (vertex: number) => {
    'use gpu';
    const side = corner(vertex % 6);
    const step = std.intdiv(vertex, 6) + std.select(d.u32(0), d.u32(1), side.y < 0);
    const angle = (std.saturate((d.f32(step) - 1) / LIP_STEPS) * Math.PI) / 2;
    const normal = d.vec3f(0, -std.sin(angle), std.cos(angle));
    let y = plan.$.slot + LIP * (1 - std.sin(angle));
    let z = BAR_FRONT - LIP * (1 - std.cos(angle));
    if (step === 0) {
      y = 2.2;
    }
    if (step > LIP_STEPS + 1) {
      z = WALL;
    }
    const world = d.vec3f(side.x * (plan.$.half * 2 + 1), y, z);
    return Solid({ position: cameras.toClip(world), world, normal });
  };
  const beam = {
    Vertex: Solid,
    draw: (pass: { draw(count: number): void }) => pass.draw((LIP_STEPS + 2) * 6),
    at: barAt,
  };

  const front = passes.drawing({
    ...beam,
    label: 'app bar',
    pixelOf: ({ world, normal }) => {
      'use gpu';
      const thin = std.fwidth(world.x) + std.fwidth(world.y) * 0.5;
      const at = d.vec2f(world.x, world.y - plan.$.slot - MIDDLE);
      let color = d.vec3f(WHITE);

      // The logo, a face of its own
      const logo = at - d.vec2f(plan.$.gap - plan.$.half + 0.05, 0);
      color = std.mix(color, COBALT, cover(sdRoundedBox2d(logo, d.vec2f(0.05), 0.017), thin));
      const eyes = d.vec2f(std.abs(logo.x) - 0.021, logo.y - 0.006);
      color = std.mix(color, WHITE, cover(std.length(eyes) - 0.0185, thin));
      const side = std.select(d.f32(-1), d.f32(1), logo.x > 0);
      const look = d.vec2f(bar.$.gaze.x * side, bar.$.gaze.y) * 0.008;
      color = std.mix(color, INK, cover(std.length(eyes - look) - 0.0095, thin));

      // The field with the state of the pull, and a ring that fills up with it
      const wide = fieldOf(plan.$.half);
      const pill = (at - shakeAt()) / swellOf();
      color = std.mix(color, FIELD, cover(sdRoundedBox2d(pill, d.vec2f(wide, 0.049), 0.048), thin));
      const ring = pill + d.vec2f(wide - 0.052, 0);
      const angle = std.fract(std.atan2(ring.x, ring.y) / 6.2832 - bar.$.turn);
      const band = std.abs(std.length(ring) - 0.022) - 0.0045;
      color = std.mix(color, hex('#c9c3d6'), cover(band, thin));
      const filled = std.mix(COBALT, RED, bar.$.alarm);
      color = std.mix(color, filled, cover(band, thin) * std.step(angle, bar.$.full));

      // Whoever is signed in
      const own = at - d.vec2f(plan.$.half - plan.$.gap - 0.05, 0);
      const shown = d.vec2f(0.5 + own.x * 8.4, 0.45 - own.y * 8.4);
      const step = d.vec2f(thin * 8.4, 0);
      color = std.mix(
        color,
        cards.sample(OWNER, shown, step, step.yx),
        cover(std.length(own) - 0.05, thin),
      );
      // The card has no eyes, which are drawn live; these two only smile back
      const eye = d.vec2f(std.abs(own.x) - 0.025, own.y - 0.018);
      color = std.mix(color, WHITE, cover(std.length(eye) - 0.0125, thin));
      color = std.mix(color, INK, cover(std.length(eye + d.vec2f(0.002, 0.001)) - 0.007, thin));

      // Its underside falls into the dark towards the wall
      const under = std.smoothstep(-0.5, BAR_FRONT, world.z);
      return d.vec4f(color * (std.mix(0.8, 1, std.saturate(normal.z * 1.6)) * under * under), 1);
    },
  });
  const beamShadow = passes.drawing({ ...beam, label: 'app bar shadow' });

  const words = text.create(root, font, {
    capacity: 2,
    length: 24,
    place: (position, offset, glyph) => {
      'use gpu';
      let at = position.xy + offset;
      if (glyph.label === 1) {
        const middle = d.vec2f(0, plan.$.slot + MIDDLE);
        at = (at - middle) * swellOf() + middle + shakeAt();
      }
      const world = d.vec3f(at, BAR_FRONT + 0.001);
      return cameras.toClip(world);
    },
  });

  /** The finger, for a page that shows itself. */
  const finger = passes.drawing({
    Vertex: Spot,
    label: 'finger',
    draw: (pass) => pass.draw(6),
    blend: pipelines.blend.over,
    depthStencil: { depthCompare: 'always', depthWriteEnabled: false },
    only: 'color',
    at: (vertex) => {
      'use gpu';
      const local = corner(vertex);
      const eye = cameras.current.$;
      const across = (eye.right * local.x + eye.up * local.y) * (DOT * 1.4);
      return Spot({ position: cameras.toClip(bar.$.finger.xyz + across), local: local * 1.4 });
    },
    pixelOf: ({ local }) => {
      'use gpu';
      const far = std.length(local);
      const thin = std.fwidth(far);
      const disc = std.saturate(0.5 - (far - 1) / thin);
      const rim = std.saturate(0.5 - (std.abs(far - 0.94) - 0.07) / thin);
      const shadow = std.smoothstep(1.4, 0.9, std.length(local - d.vec2f(0.06, -0.1))) * 0.35;
      const white =
        disc * std.mix(std.mix(0.4, 0.05, bar.$.held), std.mix(1, 0.62, bar.$.held), rim);
      const alpha = std.max(white, shadow * (1 - white)) * bar.$.finger.w;
      return d.vec4f(d.vec3f(white * bar.$.finger.w), alpha);
    },
  });

  const ink = d.vec4f(INK, 1);
  let shown = '';
  /** Length of a line of text, in em. */
  const lengthOf = (line: string) => {
    const glyphs = Array.from(line, (character) => font.glyphOf(character.codePointAt(0)!));
    return glyphs.reduce(
      (sum, glyph, i) =>
        sum + font.advance(glyph) + (i > 0 ? font.kerning(glyphs[i - 1]!, glyph) : 0),
      0,
    );
  };
  /** World units the line in the field may take. */
  let room = 1;
  return {
    bar,
    wall,
    front,
    finger,
    beamShadow,
    words: words.drawing,
    fit(layout: Layout) {
      const y = layout.slot + MIDDLE;
      const narrow = layout.half < 1.1;
      words.write(0, narrow ? '' : 'fizzog', { em: 0.088, align: 'left', tracking: -0.02 });
      const wide = fieldOf(layout.half);
      room = wide * 2 - 0.135;
      shown = '';
      words.labels.patch({
        0: { position: d.vec3f(layout.gap - layout.half + 0.125, y + 0.004, 0), color: ink },
        1: { position: d.vec3f(0.1 - wide, y, 0), color: ink },
      });
    },
    say(line: string) {
      if (line === shown) return;
      shown = line;
      words.write(1, line, { em: Math.min(0.055, room / lengthOf(line)), align: 'left' });
    },
  };
}
