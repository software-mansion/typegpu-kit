import type { meshPool } from '@typegpu/kit';
import { WRAP } from './bits.ts';
import { TABLE } from './device.ts';
import { addPart, clamp, smooth, standing, type Bits, type Pose } from './rig.ts';
import { ball, loft, type Skin, type Vec3 } from './shapes.ts';
import type { World } from './ways.ts';

/** How far the land stands over the sea, in planet radii. */
const RISE = 0.045;
/** The well's far wall, a globe of night round the planet. */
const NIGHT = 4.2;
const STARS = 150;

/** The lighthouse's island, around a unit direction. */
const ISLAND: Vec3 = [-0.15, 0.84, -0.52];

/** Land above 0, sea below it, at a unit direction. */
const land = ([x, y, z]: Vec3) =>
  0.55 * Math.sin(2.1 * x + 1.3) * Math.cos(2.4 * y + 0.4) +
  0.6 * Math.sin(2.3 * z - 1.7 * x + 0.6) +
  0.28 * Math.sin(5.3 * y + 3.1 * z) * Math.cos(4.7 * x - 1.1) +
  0.16 * Math.sin(9 * x + 4 * z) * Math.cos(8 * y - 3 * z) +
  0.07 * Math.sin(19 * x - 7 * y) * Math.sin(17 * z + 5 * x) +
  1.3 * Math.exp(-7 * ((x - ISLAND[0]) ** 2 + (y - ISLAND[1]) ** 2 + (z - ISLAND[2]) ** 2)) +
  0.03;

const heightAt = (at: Vec3) => 1 + RISE * smooth(-0.04, 0.12, land(at));

/** The ground's height at a home: radians round the axle from the top, and along the axle. */
export const ground = (round: number, along: number) => {
  const flat = Math.sqrt(1 - along * along);
  return heightAt([along, Math.cos(round) * flat, Math.sin(round) * flat]);
};

/** Whether a home stands in one of the woods, well clear of the sea and the lighthouse. */
export const isWood = (round: number, along: number) => {
  const flat = Math.sqrt(1 - along * along);
  const at: Vec3 = [along, Math.cos(round) * flat, Math.sin(round) * flat];
  const grove = Math.sin(4.1 * at[0] + 2) * Math.sin(3.7 * at[1] + 5 * at[2]);
  const clear = Math.hypot(at[0] - ISLAND[0], at[1] - ISLAND[1], at[2] - ISLAND[2]) > 0.5;
  return clear && land(at) > 0.16 && grove > 0.22;
};

/** Turns skins about y onto the x axis, the crank's. */
const onAxle = (skins: readonly Skin[]): Skin[] =>
  skins.map((skin) => skin.map((ring) => ring.map(([x, y, z]): Vec3 => [y, z, x])));

/** Adds the planet, land in paper and sea in ink, and to `backdrop` the sky it hangs in. */
export function createPlanet(bits: Bits, backdrop: Bits, pool: meshPool.MeshPool) {
  const globe = pool.add(
    loft(
      onAxle(ball(144, 88)).map((skin) =>
        skin.map((ring) =>
          ring.map((at): Vec3 => {
            const h = heightAt(at);
            return [at[0] * h, at[1] * h, at[2] * h];
          }),
        ),
      ),
      {
        outlined: true,
        paint: (point) => {
          const r = Math.hypot(...point);
          const at: Vec3 = [point[0] / r, point[1] / r, point[2] / r];
          return clamp(0.5 + land(at) * 1.4);
        },
      },
    ),
  );
  const world = addPart(bits, globe, { size: 1, wrap: WRAP.round });
  // The lower half, inside out so it shows its inner face
  const night = pool.add(loft(ball(48, 24).map((skin) => skin.slice(0, 13).toReversed())));
  const sky = addPart(backdrop, night, { size: NIGHT, wrap: WRAP.plain, tone: 1 });
  const dot = pool.add(loft(ball(8, 5)));
  const stars = Array.from({ length: STARS }, (_, k) => {
    // Golden-angle steps down a bowl, a little nearer than the night
    const y = -0.12 - 0.86 * ((k + 0.5) / STARS);
    const r = Math.sqrt(1 - y * y) * NIGHT * 0.95;
    const size = 0.024 + 0.05 * ((k * 0.618) % 1) ** 4;
    const at: Vec3 = [r * Math.cos(k * 2.4), y * NIGHT * 0.95, r * Math.sin(k * 2.4)];
    return { at, part: addPart(backdrop, dot, { size, wrap: WRAP.plain, tone: 0 }) };
  });

  let placed = false;

  return {
    update({ middle, radius, spun }: World) {
      world.put({ ...standing(middle, radius, spun), inside: 1 }, [0, 0, 0]);
      if (placed) return;
      placed = true;
      const still: Pose = { ...standing([0, TABLE, 0], 1), inside: 1 };
      sky.put(still, [0, 0, 0]);
      for (const star of stars) star.part.put(still, star.at);
    },
  };
}
