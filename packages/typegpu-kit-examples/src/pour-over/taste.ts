import { readback } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { BOATED, HOUSED, type Afloat } from './afloat.ts';
import { HOME } from './story.ts';
import { paperAt, uvOf } from './relief.ts';
import type { Water } from './water.ts';

/** Samples along each side of the square that the taster takes. */
const SAMPLES = 32;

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
  boatAt: d.vec3f(HOME.boat.x, 0, HOME.boat.y),
  houseAt: d.vec3f(HOME.house.x, 0, HOME.house.y),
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
      const boat = afloat.bodies.$[BOATED];
      const house = afloat.bodies.$[HOUSED];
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
