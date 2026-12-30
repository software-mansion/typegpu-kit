// The form as a relief: its boxes and its type cut into and raised from one slab, baked into a
// texture of heights and inks whenever a part of the form changes

import { images, passes, targets, text, type Font, type Frame } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { CUT, LIP, RIM, type Layout, type Mode, type Words } from './layout.ts';
import { TEXELS, THICK, type SheetState } from './sheet.ts';

/** Texels the distance to a letter's edge reaches, inwards and outwards. */
const REACH = 24;
/** Heights of raised letters, by the size of their type. */
const TALL_TYPE = 0.007;
const SMALL_TYPE = 0.0045;
const CORNER = 0.045;
/** How far the field's rim dips where water comes over first. */
const DIP = 0.0085;
/** How much higher the rim of a lock stands. */
const LOCK = 0.02;
const MOST_PARTS = 14;
const MOST_WORDS = 16;

/** Largest share of each distance: what a letter adds to one of the four kinds of type. */
const farther: GPUBlendState = {
  color: { operation: 'max', srcFactor: 'one', dstFactor: 'one' },
  alpha: { operation: 'max', srcFactor: 'one', dstFactor: 'one' },
};
const CHANNEL = {
  black: d.vec4f(1, 0, 0, 0),
  engraved: d.vec4f(0, 1, 0, 0),
  knockout: d.vec4f(0, 0, 1, 0),
  accent: d.vec4f(0, 0, 0, 1),
};

const Part = d.struct({
  at: d.vec2f,
  half: d.vec2f,
  radius: d.f32,
  rise: d.f32,
  bevel: d.f32,
  lip: d.f32,
  /** 1 for the field, whose rim dips and rises as a lock. */
  dips: d.u32,
  /** 0 leaves the ink, 1 is black, 2 the accent. */
  ink: d.u32,
});

const Form = d.struct({
  count: d.u32,
  /** Where the field's rim dips, by x and how much of the way. */
  dips: d.vec4f,
  /** The field's middle, by y. */
  fieldMiddle: d.f32,
  /** How far the rim has risen as a lock, from 0 to 1, and where its gate is, by x. */
  lock: d.f32,
  gateAt: d.f32,
  /** Where the big type ends, by y. */
  headFoot: d.f32,
});

/** Distance to a rounded box, negative inside. */
export const roundedBox = (p: d.v2f, half: d.v2f, radius: number) => {
  'use gpu';
  const q = std.abs(p) - half + radius;
  return std.length(std.max(q, d.vec2f(0))) + std.min(std.max(q.x, q.y), 0) - radius;
};

/** How far a shoulder has risen `inside` its edge, from 0 to 1, round at the top. */
const shoulder = (inside: number, width: number) => {
  'use gpu';
  const t = 1 - std.saturate(inside / width);
  return std.sqrt(1 - t * t) * std.step(0, inside);
};

export function createRelief(root: TgpuRoot, font: Font, sheet: SheetState) {
  const page = targets.create(
    root,
    { width: TEXELS, height: TEXELS },
    { type: { format: 'rgba16float', sampled: true } },
  );
  const words = text.create(root, font, {
    capacity: MOST_WORDS,
    length: 44,
    place: text.screen,
    shade: (fragment) => {
      'use gpu';
      const deep = std.clamp(fragment.distance, -REACH, REACH) + REACH;
      return fragment.color * deep;
    },
    blend: farther,
    label: 'type',
  });
  const setting = passes.create(root, { color: page.type, label: 'type' });
  setting.add(words.drawing);

  const parts = root.createReadonly(d.arrayOf(Part, MOST_PARTS));
  const form = root.createUniform(Form);
  const size = [TEXELS, TEXELS] as const;
  const relief = root
    .createTexture({ size: [...size], format: 'rgba16float' })
    .$usage('storage', 'sampled');
  const shade = root
    .createTexture({ size: [TEXELS / 4, TEXELS / 4], format: 'rgba16float' })
    .$usage('storage', 'sampled');
  const reading = relief.createView(d.texture2d(d.f32));
  const shading = shade.createView(d.texture2d(d.f32));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const setType = page.type.output.createView(d.texture2d(d.f32));

  /** How much the field's rim dips over its foot, from 0 to 1. */
  const dipAt = (x: number) => {
    'use gpu';
    const first = (x - form.$.dips.x) / 0.085;
    const second = (x - form.$.dips.z) / 0.07;
    return std.exp(-first * first) * form.$.dips.y + std.exp(-second * second) * form.$.dips.w;
  };

  const carving = images.baker(root, relief, {
    texel: (uv) => {
      'use gpu';
      const texel = sheet.uniform.$.texel;
      const at = uv * d.f32(TEXELS) * texel;
      const middle = sheet.uniform.$.size * 0.5;
      const edge = roundedBox(at - middle, middle, CORNER);
      let z = d.f32(0);
      // Distances to the edge of the ink in texels, positive in it
      let black = d.f32(-REACH);
      let accent = d.f32(-REACH);

      for (let i = d.u32(0); i < form.$.count; i++) {
        const part = Part(parts.$[i]);
        const away = roundedBox(at - part.at, part.half, part.radius);
        z += part.rise * shoulder(-away, part.bevel);
        if (part.lip > 0 && away > 0) {
          // The rim is a rounded bead that dips where the water will come over
          const across = std.saturate(away / RIM) * 2 - 1;
          let lip = part.lip;
          if (part.dips === 1) {
            lip += LOCK * form.$.lock;
            if (at.y > form.$.fieldMiddle) {
              const gate = (at.x - form.$.gateAt) / 0.035;
              lip -= DIP * dipAt(at.x) * (1 - form.$.lock);
              lip -= (LOCK + LIP) * form.$.lock * std.exp(-gate * gate * gate * gate);
            }
          }
          z += lip * std.sqrt(std.max(1 - across * across * across * across, 0));
        }
        // Ink reaches a little past the edge, down the side of what is raised
        if (part.ink === 1) black = std.max(black, 1.6 - away / texel);
        if (part.ink === 2) accent = std.max(accent, -away / texel);
      }

      const type = std.textureLoad(setType.$, d.vec2i(uv * TEXELS), 0) - REACH;
      z +=
        std.select(SMALL_TYPE, TALL_TYPE, at.y < form.$.headFoot) *
        std.smoothstep(-0.9, 1.6, type.x);
      z -= CUT * std.smoothstep(-0.5, 7, type.y);
      black = std.max(black, type.x + 0.8);
      // White type is cut into black
      z -= 0.003 * std.smoothstep(-0.9, 1.6, type.z);
      black = std.min(black, -type.z);
      accent = std.max(accent, type.w);

      // The slab's edge is rounded off, and beyond it lies the desk
      const inside = -edge;
      z -= 0.006 * (1 - shoulder(inside, 0.012));
      if (inside < 0) z = -THICK;
      return d.vec4f(z, black, accent, 0);
    },
  });

  /** How much of the sky each spot of the relief sees, from its neighbours' heights. */
  const TURNS = 12;
  const shadingIn = images.baker(root, shade, {
    texel: (uv) => {
      'use gpu';
      const texel = sheet.uniform.$.texel;
      const here = std.textureSampleLevel(reading.$, smooth.$, uv, 0).x;
      let closed = d.f32(0);
      for (let i = 0; i < TURNS; i++) {
        const angle = (d.f32(i) / TURNS) * Math.PI * 2;
        const way = d.vec2f(std.cos(angle), std.sin(angle));
        let horizon = d.f32(0);
        for (let k = 1; k < 9; k++) {
          const far = d.f32(k * k) * 1.4 + 1.5;
          const there = std.textureSampleLevel(reading.$, smooth.$, uv + (way * far) / TEXELS, 0).x;
          horizon = std.max(horizon, (there - here) / (far * texel));
        }
        const sine = horizon / std.sqrt(1 + horizon * horizon);
        closed += sine * sine;
      }
      return d.vec4f(1 - closed / TURNS, here, 0, 1);
    },
  });

  let placed: Layout | undefined;
  let changed = true;
  const put = (i: number, item: Words, small: boolean) => {
    const { value } = sheet;
    words.write(i, item.text, {
      em: item.em / value.texel,
      align: item.align ?? 'left',
      baseline: 'alphabetic',
      tracking: item.tracking ?? (small ? 0.005 : -0.01),
    });
    words.labels.patch({
      [i]: {
        position: [item.at[0] / value.texel, item.at[1] / value.texel, 0.5],
        color: CHANNEL[item.ink ?? 'black'],
      },
    });
  };

  return {
    dipAt,
    /** Height, distance into black ink and distance into the accent, both in texels. */
    at: (p: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(reading.$, smooth.$, sheet.uv(p), 0);
    },
    /** How open the sky is over a spot, from 0 to 1. */
    openAt: (p: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(shading.$, smooth.$, sheet.uv(p), 0).x;
    },

    /** Lays out a page, or its changed parts. */
    lay(layout: Layout, state: Shown) {
      if (layout !== placed) {
        for (const [i, item] of layout.words.entries()) put(i + 1, item, item.em < 0.06);
        for (let i = layout.words.length + 1; i < MOST_WORDS; i++) {
          words.write(i, '', { em: 1 });
        }
      }
      placed = layout;
      const ink = state.over ? 'accent' : 'black';
      put(0, { ...layout.counter, text: state.count, ink }, false);

      const chosen = layout.segments[state.mode];
      const tick = { ...layout.check, half: [0.4, 0.4].map((k) => k * layout.check.half[0]) };
      const { field, plug } = layout;
      const foot = field.at[1] + field.half[1] + RIM / 2;
      const list = [
        ...layout.parts,
        // The plug's hole in the field's floor
        {
          at: plug,
          half: [0.022, 0.022] as const,
          radius: 0.022,
          rise: -0.018 * state.open,
          bevel: 0.003,
          ...(state.open > 0.5 && { ink: 'black' as const }),
        },
        // The posts of the lock's gate
        ...(state.lock > 0.1 ? [-1, 1] : []).map((side) => ({
          at: [state.gateAt + side * 0.05, foot] as const,
          half: [0.016, 0.026] as const,
          radius: 0.012,
          rise: 0.015,
          bevel: 0.006,
          ink: 'accent' as const,
        })),
        { ...chosen, radius: 0.02, rise: 0.012, bevel: 0.006 },
        // The check box's mark sinks out of the way as the box opens
        { ...tick, radius: 0.004, rise: 0.02 * (1 - state.open), bevel: 0.004, ink: 'accent' },
      ];
      parts.patch(
        Object.fromEntries(
          list.map((part, i) => [
            i,
            {
              at: d.vec2f(part.at[0]!, part.at[1]!),
              half: d.vec2f(part.half[0]!, part.half[1]!),
              radius: part.radius,
              rise: part.rise,
              bevel: part.bevel,
              lip: 'lip' in part ? (part.lip ?? 0) : 0,
              dips: 'dips' in part && part.dips ? 1 : 0,
              ink: !('ink' in part) ? 0 : part.ink === 'black' ? 1 : part.ink === 'accent' ? 2 : 0,
            },
          ]),
        ),
      );
      const [first, second] = layout.dips;
      form.write({
        count: list.length,
        dips: d.vec4f(first!.x, first!.depth, second!.x, second!.depth),
        fieldMiddle: layout.field.at[1],
        lock: state.lock,
        gateAt: state.gateAt,
        headFoot: layout.field.at[1] - layout.field.half[1],
      });
      changed = true;
    },

    /** Carves what changed. */
    record(frame: Frame) {
      if (!changed) return;
      changed = false;
      setting.record(frame);
      const pass = frame.encoder.beginComputePass();
      carving.record(pass);
      shadingIn.record(pass);
      pass.end();
    },
  };
}

/** What the form's controls show. */
interface Shown {
  readonly mode: Mode;
  readonly count: string;
  readonly over: boolean;
  /** How far the check box and the plug have opened, from 0 to 1. */
  readonly open: number;
  /** How far the rim has risen as a lock, from 0 to 1, and where its gate is, by x. */
  readonly lock: number;
  readonly gateAt: number;
}

export type Relief = ReturnType<typeof createRelief>;
