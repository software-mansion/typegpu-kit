import { readback } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Afloat } from './afloat.ts';
import { HOUSE } from './grounds.ts';
import { paperAt, uvOf } from './relief.ts';
import type { Water } from './water.ts';

/** Samples along each side of the square that the taster takes. */
const SAMPLES = 44;

/** What the taster measures in the bed. */
const Report = d.struct({
  /** Water drained through a place on average, and how unevenly, from 0. */
  through: d.f32,
  uneven: d.f32,
  /** Water still standing, in world units cubed. */
  standing: d.f32,
  /** How far the boat and the house are afloat, and seconds each has sailed. */
  boat: d.f32,
  house: d.f32,
  boatSailed: d.f32,
  houseSailed: d.f32,
  /** Where they are, and seconds the stream has spent on each. */
  boatAt: d.vec3f,
  houseAt: d.vec3f,
  boatStruck: d.f32,
  houseStruck: d.f32,
});
export type Report = d.Infer<typeof Report>;

export const UNTASTED: Report = {
  through: 0,
  uneven: 0,
  standing: 0,
  boat: 0,
  house: 0,
  boatSailed: 0,
  houseSailed: 0,
  boatAt: d.vec3f(-0.28, 0, 0.3),
  houseAt: d.vec3f(HOUSE.x, 0, HOUSE.y),
  boatStruck: 0,
  houseStruck: 0,
};

/** Measures the bed on the GPU and brings the result back a few times a second. */
export function createTaster(root: TgpuRoot, water: Water, afloat: Afloat) {
  const report = root.createMutable(Report);
  const tasting = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      let sum = d.f32(0);
      let squares = d.f32(0);
      let count = d.f32(0);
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
        boat: boat.afloat,
        house: house.afloat,
        boatSailed: boat.sailed,
        houseSailed: house.sailed,
        boatAt: d.vec3f(boat.at.x, boat.height, boat.at.y),
        houseAt: d.vec3f(house.at.x, house.height, house.at.y),
        boatStruck: boat.struck,
        houseStruck: house.struck,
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

/**
 * The tasting note, honest to a fault. `grams` is the water poured, `round` picks a wording, and
 * `played` tells a brew by hand from one that the app poured itself.
 */
export function noteOf(report: Report, grams: number, round: number, played: boolean): Note {
  const pick = (lines: readonly (readonly [string, string])[]) => lines[round % lines.length]!;
  // Slow circles wet the bed to about 0.4, and a stream held still leaves it past 1
  const even = Math.min(1, Math.max(0, 1.3 - report.uneven * 1.2));
  const strength = Math.min(1, grams / 190) * Math.min(1, 380 / Math.max(grams, 1));
  const best = Math.round(34 + 65 * even * strength);
  const note = (most: number, [title, line]: readonly [string, string]): Note => ({
    score: Math.max(3, Math.min(most, best)),
    title,
    line,
  });

  if (grams < 70) return note(31, ['Damp.', 'Notes of dust, and of giving up.']);
  if (played && report.houseStruck > 0.16) {
    return note(
      12,
      pick([
        ['You aimed.', 'Brick, plaster, and a letter from his lawyer.'],
        ['Again?', 'He has started parking the house elsewhere.'],
      ]),
    );
  }
  if (played && report.boatStruck > 1.1) {
    return note(38, ['Personal.', 'Bright acidity. He was sitting right there.']);
  }
  if (grams > 400) return note(47, ['A lake.', 'Mostly lake. He has asked for a motor.']);
  if (!played) {
    return note(
      64,
      pick([
        ['Full-bodied.', "Cedar, dark chocolate, and somebody's roof."],
        ['Structural.', 'Warm lamplight, brick, a hint of chimney.'],
        ['Decent.', 'Toffee, red apple, and one damp fisherman.'],
      ]),
    );
  }
  if (even < 0.45) {
    return note(
      58,
      pick([
        ['Channelled.', 'It all left by one hole. So would I.'],
        ['Hollow.', 'Sour, then bitter, then gone.'],
      ]),
    );
  }
  if (best >= 80) {
    return note(
      99,
      pick([
        ['Transcendent.', 'Apricot, jasmine, a standing ovation.'],
        ['Oh, wow.', 'Peach, bergamot. He wept into the boat.'],
      ]),
    );
  }
  return note(
    79,
    pick([
      ['Drinkable.', 'Hazelnut, brown sugar, wet oars.'],
      ['Decent.', 'Toffee, red apple, and one damp fisherman.'],
    ]),
  );
}
