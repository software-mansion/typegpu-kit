// The town below the street's end: tiled roofs going down to the sea, a bell tower and a sail

import type { meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { hexToLinearRgb } from './colours.ts';
import { FINISH } from './stone.ts';
import type { Street } from './street.ts';

type Vec3 = readonly [number, number, number];
type Rgb = [number, number, number];
const rgb = (hex: string): Rgb => {
  const { x, y, z } = hexToLinearRgb(hex);
  return [x, y, z];
};

const COATS = ['#efc08a', '#e89c7c', '#f3d8ae', '#dcab93', '#f0bd7d', '#f6e7cf'].map(rgb);
const TILES = ['#c4643a', '#b5552f', '#d07a4a', '#a94f33'].map(rgb);
const SHUTTERS = ['#2a7568', '#35618f', '#b2503f'].map(rgb);
const TRIM = rgb('#f3e3c6');
const CYPRESS = rgb('#1c6b45');
const DARK = rgb('#3a2826');
/** Turns a cylinder of three sides so one lies flat and its axis runs across the street. */
const ACROSS: [number, number, number, number] = [0, 0, Math.SQRT1_2, Math.SQRT1_2];
const UPRIGHT: [number, number, number, number] = [0, 0, 0, 1];
const FACING: [number, number, number, number] = [Math.SQRT1_2, 0, 0, Math.SQRT1_2];
const ALONG: [number, number, number, number] = [-Math.SQRT1_2, 0, 0, Math.SQRT1_2];
/** Where the bell tower stands. */
const TOWER = { x: -1.5, z: -33 };

export function createTown(pool: meshPool.MeshPool, street: Street, random: () => number) {
  const { set, box, rod, ball } = street;
  const gable = pool.add(meshes.cylinder({ radius: 1, height: 1, radialSegments: 3 }));
  const pick = <T>(from: readonly T[]) => from[Math.floor(random() * from.length)]!;

  const house = (x: number, z: number, wide: number, deep: number, top: number) => {
    const coat = pick(COATS);
    set.add(box, {
      position: [x, top / 2 - 8, z],
      scale: [wide, top + 16, deep],
      color: coat,
      finish: FINISH.plaster,
    });
    // A prism on its side, its ridge along the street or across it
    const across = random() < 0.55;
    const rise = (across ? deep : wide) * 0.4;
    set.add(gable, {
      position: [x, top + rise / 3, z],
      rotation: across ? ACROSS : ALONG,
      scale: across
        ? [(rise * 2) / 3, wide * 1.06, (deep * 1.16) / Math.sqrt(3)]
        : [(wide * 1.16) / Math.sqrt(3), deep * 1.08, (rise * 2) / 3],
      color: pick(TILES),
      finish: FINISH.roof,
    });
    if (random() < 0.6) {
      const side = random() < 0.5 ? -1 : 1;
      set.add(box, {
        position: [x + side * wide * 0.27, top + rise * 0.8, z + deep * 0.16],
        scale: [0.34, 0.9, 0.34],
        color: TRIM,
        finish: FINISH.plaster,
      });
    }
    const columns = Math.max(Math.floor(wide / 1.3), 1);
    for (let k = 0; k < columns; k++) {
      if (random() < 0.2) continue;
      const at = x + (k + 0.5 - columns / 2) * (wide / columns);
      const front = z + deep / 2;
      set.add(box, { position: [at, top - 1, front], scale: [0.5, 0.9, 0.06], color: DARK });
      for (const side of [-1, 1]) {
        set.add(box, {
          position: [at + side * 0.4, top - 1, front + 0.03],
          scale: [0.28, 0.9, 0.08],
          color: pick(SHUTTERS),
          finish: FINISH.slats,
        });
      }
    }
  };

  // Low enough for the sea to show over them all
  for (const [row, z] of [-19, -23.5, -28.5, -33.5, -39.5, -46].entries()) {
    for (let x = -10 + (row % 2) * 1.4; x < 11;) {
      const wide = 2.5 + random() * 1.7;
      const top = -5.3 + row * 0.08 - random() * 0.9;
      const off = Math.abs(x + wide / 2 - TOWER.x) < 1.6 && row === 3;
      if (!off) house(x + wide / 2, z - random() * 0.8, wide, 2.9 + random(), top);
      x += wide + 0.12;
    }
  }

  for (let i = 0; i < 26; i++) {
    const high = 2.4 + random() * 1.8;
    const wide = 0.7 + random() * 0.4;
    set.add(ball, {
      position: [random() * 18 - 9, -5.1 + high * 0.3, -21.4 - random() * 24],
      scale: [wide, high, wide],
      color: CYPRESS,
      finish: FINISH.plaster,
    });
  }

  const part = (
    model: typeof box,
    y: number,
    scale: Vec3,
    coat: Rgb,
    dx = 0,
    dz = 0,
    rotation = UPRIGHT,
  ) => {
    set.add(model, {
      position: [TOWER.x + dx, y, TOWER.z + dz],
      rotation,
      scale: [...scale] as [number, number, number],
      color: coat,
      finish: FINISH.plaster,
    });
  };
  const STONE = rgb('#f1cf9b');
  part(box, -0.5, [2.1, 14, 2.1], STONE);
  for (const y of [2.2, 6.6]) part(box, y, [2.4, 0.22, 2.4], TRIM);
  // The clock, at two minutes past six
  part(rod, 3.3, [1.5, 0.08, 1.5], DARK, 0, 1.04, FACING);
  part(rod, 3.3, [1.34, 0.12, 1.34], TRIM, 0, 1.05, FACING);
  part(box, 3.05, [0.08, 0.5, 0.05], DARK, 0, 1.12);
  part(box, 3.58, [0.06, 0.58, 0.05], DARK, 0.03, 1.12);
  part(box, 5.4, [0.5, 1.2, 0.1], DARK, 0, 1.03);
  for (const x of [-1, 1]) {
    for (const z of [-1, 1]) part(box, 7.6, [0.42, 1.9, 0.42], STONE, x * 0.82, z * 0.82);
  }
  part(box, 8.65, [2.5, 0.25, 2.5], TRIM);
  part(ball, 8.8, [2.1, 2.7, 2.1], rgb('#4f9a94'));
  part(rod, 10.5, [0.06, 1, 0.06], DARK);
  part(ball, 7.45, [0.8, 1, 0.8], rgb('#7d5a2c'));
}
