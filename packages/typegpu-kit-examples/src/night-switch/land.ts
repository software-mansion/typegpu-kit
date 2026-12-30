// The valley the switch stands in: its height, and a grid drawn from it

import { d, std } from 'typegpu';

/** Half the avenue's width, and where it starts at the plinth. */
export const AVENUE = { half: 2.3, start: 5.6 };
/** The grid's cells, and the world it spans. */
const ACROSS = 150;
const ALONG = 120;
const WEST = -84;
const EAST = 84;
const NORTH = -64;
const SOUTH = 84;

/** Height of the ground: flat at the avenue, rising to both sides and falling away behind. */
export const heightAt = (x: number, z: number) => {
  'use gpu';
  const aside = std.abs(x);
  const slope = std.smoothstep(9, 46, aside) * 9.5;
  const nearer = 1 - 0.45 * std.smoothstep(6, 40, z);
  const wild = std.smoothstep(8, 20, aside + std.max(0, -z - 6));
  const rolling = std.sin(x * 0.19 + 0.6) * std.sin(z * 0.15 + x * 0.05 + 1.1) * 0.95;
  const behind = std.smoothstep(8, 60, -z);
  return slope * nearer + rolling * wild - behind * behind * 16;
};

/** Upward normal of the ground. */
export const normalAt = (x: number, z: number) => {
  'use gpu';
  const h = 0.2;
  return std.normalize(
    d.vec3f(
      heightAt(x - h, z) - heightAt(x + h, z),
      2 * h,
      heightAt(x, z - h) - heightAt(x, z + h),
    ),
  );
};

export const LAND_CORNERS = ACROSS * ALONG * 6;

/** Returns x and z of a corner of the grid, six to a cell. */
export const gridAt = (index: number) => {
  'use gpu';
  const cell = std.intdiv(d.u32(index), 6);
  const corner = d.u32(index) % 6;
  const right = std.select(d.u32(0), d.u32(1), corner === 1 || corner === 2 || corner === 4);
  const down = std.select(d.u32(0), d.u32(1), corner === 2 || corner === 4 || corner === 5);
  const column = d.f32((cell % ACROSS) + right) / ACROSS;
  const row = d.f32(std.intdiv(cell, ACROSS) + down) / ALONG;
  return d.vec2f(std.mix(WEST, EAST, column), std.mix(NORTH, SOUTH, row));
};
