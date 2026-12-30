import type { Font, FontData } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';

/** A module's pitch along the board: its height is the world unit. */
export const PITCH = d.vec2f(0.66, 1);
/** Half the size of a card pair in its module, and the gap at the hinge. */
export const CARD = d.vec2f(0.306, 0.468);
/** Height of the capitals on a card, and the widest a character prints before it is squeezed. */
const CAPITALS = 0.7;
const WIDEST = 0.5;
/** World units added to every stroke's edge, since signs are printed bolder than text. */
const BOLDER = 0.012;

/** The inks a flap is printed in. */
export const CREAM = 1;
export const AMBER = 2;

/**
 * What one reel holds, in groups by the shape of the ink. Each group is spread evenly round the
 * reel, so that a few flaps ahead of any character there is a blank, a light, a slanted and a
 * dense one, and a picture settles without turning the reel round.
 */
const CREAMS = ['      ', `.,'-:"_`, '/\\()<>LJ7TVYFP', 'I1COXZS235UA469KDE0?', 'GQRHNB8MW#&%+=*'];
/** The amber flaps follow one another, so that a cream picture seldom turns through them. */
const AMBERS = 'ABCDEGHIKLMNOPRSTUWXY.,/8-#\\';

interface Print {
  readonly character: string;
  readonly ink: number;
}

/** Spreads every group of creams evenly along the reel, whatever its length. */
function interleaved(): readonly Print[] {
  const creams = CREAMS.flatMap((characters, g) =>
    [...characters].map((character, k) => ({
      character,
      ink: CREAM,
      at: (k + (g + 0.5) / CREAMS.length) / characters.length,
    })),
  );
  creams.sort((a, b) => a.at - b.at);
  return [...creams, ...[...AMBERS].map((character) => ({ character, ink: AMBER }))];
}

/** The flaps of a reel in the order they fall. Every module has the same reel. */
export const PRINTS = interleaved();
export const FLAPS = PRINTS.length;
/** Its flaps with nothing printed on them. */
export const BLANKS = PRINTS.flatMap(({ character }, i) => (character === ' ' ? [i] : []));
const BLANK = BLANKS[0]!;

const places = new Map(PRINTS.map(({ character, ink }, i) => [`${ink}${character}`, i]));

/** The flap printed with a character, in the other ink or blank when the reel lacks it. */
export function flapOf(character: string, ink = CREAM): number {
  if (character === ' ') return BLANK;
  return places.get(`${ink}${character}`) ?? places.get(`${CREAM}${character}`) ?? BLANK;
}

const Printed = d.struct({
  /** The character's atlas rectangle: left, top, right and bottom from 0 to 1. */
  uv: d.vec4f,
  /** Where that rectangle prints on the module: left, bottom, right and top from its middle. */
  box: d.vec4f,
  /** 0 on a blank flap, or its ink. */
  ink: d.u32,
});

/** Where a character prints: centred, as tall as the others, and squeezed when it is too wide. */
function printed(data: FontData, { character, ink }: Print): d.InferInput<typeof Printed> {
  const { plane, atlas } = data.glyphs[character] ?? data.missing;
  if (!plane || !atlas) return { uv: d.vec4f(), box: d.vec4f(1, 1, 1, 1), ink: 0 };
  const em = CAPITALS / data.capHeight;
  const [left, bottom, right, top] = plane;
  // The atlas pads each character by half its distance range
  const pad = data.atlas.distanceRange / 2 / data.source.emSize;
  const wide = (right - left - 2 * pad) * em;
  const squeeze = Math.min(1, WIDEST / wide);
  const half = ((right - left) / 2) * em * squeeze;
  const { width, height } = data.atlas;
  return {
    uv: d.vec4f(atlas[0] / width, atlas[1] / height, atlas[2] / width, atlas[3] / height),
    box: d.vec4f(-half, bottom * em - CAPITALS / 2, half, top * em - CAPITALS / 2),
    ink,
  };
}

export type Reel = ReturnType<typeof createReel>;

/** What the flaps are printed with, as distances from the font's atlas, sharp at any size. */
export function createReel(root: TgpuRoot, font: Font) {
  const { data } = font;
  const prints = root.createReadonly(
    d.arrayOf(Printed, FLAPS),
    PRINTS.map((print) => printed(data, print)),
  );
  const atlas = font.atlas.createView(d.texture2d(d.f32));
  const sampler = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  /** World units the atlas's range of distances spans on a card. */
  const range = (data.atlas.distanceRange / data.source.emSize) * (CAPITALS / data.capHeight);

  /** Signed distance to a flap's ink at a point of its module, in world units, positive inside. */
  const inkAt = (flap: number, at: d.v2f) => {
    'use gpu';
    const print = prints.$[flap];
    const across = (at - print.box.xy) / (print.box.zw - print.box.xy);
    if (
      print.ink === 0 ||
      std.any(std.lt(across, d.vec2f(0))) ||
      std.any(std.gt(across, d.vec2f(1)))
    ) {
      return d.f32(-1);
    }
    const uv = std.mix(print.uv.xw, print.uv.zy, across);
    const texel = std.textureSampleLevel(atlas.$, sampler.$, uv, 0).xyz;
    const middle = std.max(std.min(texel.x, texel.y), std.min(std.max(texel.x, texel.y), texel.z));
    return (middle - 0.5) * range + BOLDER;
  };

  /** Coverage of a pixel `pixel` world units wide by a flap's ink. */
  const coverage = (flap: number, at: d.v2f, pixel: number) => {
    'use gpu';
    return std.saturate(inkAt(flap, at) / pixel + 0.5);
  };

  return {
    inkAt,
    coverage,
    inkOf: (flap: number) => {
      'use gpu';
      return prints.$[flap].ink;
    },
  };
}
