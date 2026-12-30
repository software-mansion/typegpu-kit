import { readback } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { createAfloat } from './afloat.ts';
import { paperAt, uvOf } from './relief.ts';
import type { Water } from './water.ts';

/** Samples along each side of the square that the taster takes. */
const SAMPLES = 44;

/** What the taster measures in the bed. */
const Report = d.struct({
  /** Water drained through a place on average, and how unevenly, from 0. */
  through: d.f32,
  uneven: d.f32,
  /** Water still standing, in world units cubed, and the share of the bed that is worn through. */
  standing: d.f32,
  worn: d.f32,
  /** Share of the bed that is wet. */
  wet: d.f32,
  /** How far the boat and the house are afloat, and seconds each has sailed. */
  boat: d.f32,
  house: d.f32,
  boatSailed: d.f32,
  houseSailed: d.f32,
});
export type Report = d.Infer<typeof Report>;

export const UNTASTED: Report = {
  through: 0,
  uneven: 0,
  standing: 0,
  worn: 0,
  wet: 0,
  boat: 0,
  house: 0,
  boatSailed: 0,
  houseSailed: 0,
};

/** Measures the bed on the GPU and brings the result back a few times a second. */
export function createTaster(
  root: TgpuRoot,
  water: Water,
  afloat: ReturnType<typeof createAfloat>,
) {
  const report = root.createMutable(Report);
  const tasting = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      let sum = d.f32(0);
      let squares = d.f32(0);
      let count = d.f32(0);
      let worn = d.f32(0);
      let wet = d.f32(0);
      let standing = d.f32(0);
      for (let j = 0; j < SAMPLES; j++) {
        for (let i = 0; i < SAMPLES; i++) {
          const place = ((d.vec2f(d.f32(i), d.f32(j)) + 0.5) / SAMPLES) * 2.8 - 1.4;
          const uv = uvOf(place);
          const shape = water.shapeAt(uv);
          standing += std.max(0, shape.y - shape.x);
          if (std.length(place) < 0.9 && shape.x > paperAt(place)) {
            const past = water.pastAt(uv);
            sum += past.w;
            squares += past.w * past.w;
            worn += std.smoothstep(0.35, 0.6, past.y);
            wet += shape.w;
            count += 1;
          }
        }
      }
      const mean = sum / std.max(count, 1);
      const spread = std.sqrt(std.max(0, squares / std.max(count, 1) - mean * mean));
      const boat = afloat.bodies.$[0];
      const house = afloat.bodies.$[1];
      report.$ = Report({
        through: mean,
        uneven: spread / std.max(mean, 0.01),
        standing: (standing * 2.8 * 2.8) / (SAMPLES * SAMPLES),
        worn: worn / std.max(count, 1),
        wet: wet / std.max(count, 1),
        boat: boat.afloat,
        house: house.afloat,
        boatSailed: boat.sailed,
        houseSailed: house.sailed,
      });
    }),
  });
  const reader = readback.create(root, report.buffer, { hz: 12 });

  return {
    reader,
    taste(pass: TgpuComputePass) {
      tasting.with(pass).dispatchWorkgroups(1);
    },
  };
}

export interface Note {
  readonly score: number;
  readonly title: string;
  readonly line: string;
}

/** The tasting note, honest to a fault. `grams` is the water poured, and `round` picks a wording. */
export function noteOf(report: Report, grams: number, round: number): Note {
  const pick = (lines: readonly string[]) => lines[round % lines.length] ?? '';
  const even = Math.max(0, 1 - report.uneven);
  const strength = Math.min(1, grams / 190) * Math.min(1, 380 / Math.max(grams, 1));
  const score = Math.round(
    Math.min(99, 38 + 58 * Math.min(1, even * 1.5) * strength - report.worn * 160),
  );
  if (grams < 70) {
    return { score: Math.min(score, 31), title: 'Damp.', line: 'Notes of dust, and of giving up.' };
  }
  if (report.houseSailed > 0.6) {
    return {
      score: Math.min(Math.round(score * 0.9), 64),
      title: pick(['Full-bodied.', 'Structural.']),
      line: pick([
        'Cedar, dark chocolate, and somebody\'s roof.',
        'Brick, warm lamplight, a hint of chimney.',
      ]),
    };
  }
  if (grams > 400) {
    return { score: Math.min(score, 47), title: 'A lake.', line: 'Mostly lake. He has asked for a motor.' };
  }
  if (report.worn > 0.06 || even < 0.3) {
    return {
      score: Math.min(score, 58),
      title: pick(['Channelled.', 'Hollow.']),
      line: pick([
        'It all left by one hole. So would I.',
        'Sour, then bitter, then gone.',
      ]),
    };
  }
  if (score >= 80) {
    return {
      score,
      title: pick(['Transcendent.', 'Oh, wow.']),
      line: pick([
        'Apricot, jasmine, a standing ovation.',
        'Peach, bergamot. He wept into the boat.',
      ]),
    };
  }
  return {
    score,
    title: pick(['Decent.', 'Drinkable.']),
    line: pick([
      'Toffee, red apple, and one damp fisherman.',
      'Hazelnut, brown sugar, wet oars.',
    ]),
  };
}
