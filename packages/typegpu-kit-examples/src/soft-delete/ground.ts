import { d, std } from 'typegpu';
import { WINDOW } from './layout.ts';

/** The bin, in the middle of its landing target: where it stands, its radii and its height. */
export const BIN = { x: 11, z: -30, foot: 3.1, rim: 4.1, height: 7.8 } as const;

/** Height of the meadow and the hills behind it at a point, level round the bin. */
export const heightAt = (x: number, z: number) => {
  'use gpu';
  const dx = x - BIN.x;
  const dz = z - BIN.z;
  const away = std.sqrt(dx * dx + dz * dz);
  const roll =
    std.sin(x * 0.043 + 1.3) * std.cos(z * 0.037 + 0.4) * 1.5 +
    std.sin(x * 0.019 - z * 0.023 + 2.1) * 3 +
    std.sin(x * 0.0083 + z * 0.0061 + 0.7) * 6;
  const far = std.smoothstep(110, 460, away);
  const hills =
    (std.sin(x * 0.0121 + 0.9 + std.sin(z * 0.011) * 0.8) * 0.5 + 0.5) *
    (std.sin(z * 0.0133 + 2.2 + std.sin(x * 0.007) * 0.9) * 0.5 + 0.5) *
    46;
  return (roll + 4) * std.smoothstep(24, 95, away) + hills * far - far * 6;
};

/** The land's normal at a point. */
export const slopeAt = (x: number, z: number) => {
  'use gpu';
  const e = 0.6;
  const here = heightAt(x, z);
  return std.normalize(d.vec3f(here - heightAt(x + e, z), e, here - heightAt(x, z + e)));
};

/** Thickness of the bin's wall, and of the window, which stands in the air. */
const WALL = 0.4;
const PANE = { back: WINDOW.z - 0.9, front: WINDOW.z + 0.12 };

/** Pushes a point of radius `skin` out of the ground and the bin's wall. */
export const pushedOut = (p: d.v3f, skin: number) => {
  'use gpu';
  const out = d.vec3f(p);
  const axis = d.vec2f(p.x - BIN.x, p.z - BIN.z);
  const away = std.max(std.length(axis), 1e-3);
  const wall = std.mix(BIN.foot, BIN.rim, std.saturate(p.y / BIN.height));
  if (p.y < BIN.height + skin && p.y > 0) {
    if (away > wall - WALL && away < wall + skin) {
      // The nearest way out of the wall: over the rim, or away from it
      const over = BIN.height + skin - p.y;
      if (over < 0.45) {
        out.y += over;
      } else {
        const side = std.select(wall - WALL, wall + skin, away > wall - WALL * 0.5);
        out.x = BIN.x + (axis.x / away) * side;
        out.z = BIN.z + (axis.y / away) * side;
      }
    }
  }
  if (p.z < PANE.front + skin && p.z > PANE.back) {
    const x = std.abs(p.x - WINDOW.x);
    const y = std.abs(p.y - WINDOW.y);
    if (x < WINDOW.width / 2 && y < WINDOW.height / 2) out.z = PANE.front + skin;
  }
  const floor = heightAt(out.x, out.z) + skin;
  out.y = std.max(out.y, floor);
  return out;
};
