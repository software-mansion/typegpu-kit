// The faces, painted on the clay: eyes that close, a mouth that yawns or smiles, and the dog's

import { d, std } from 'typegpu';
import { who } from './body.ts';
import { falling } from './palette.ts';

/** The face, painted on the head: eyes that close, a mouth that yawns or smiles, and cheeks. */
export const faceAt = (p: d.v3f, skin: d.v3f, fine: number) => {
  'use gpu';
  if (p.z < 0) {
    return d.vec3f(skin);
  }
  const q = d.vec2f(std.abs(p.x), p.y);
  const ink = d.vec3f(0.022, 0.012, 0.014);
  const open = who.$.head.w;
  const smile = who.$.left.w;
  const gape = who.$.chest.w;
  let color = std.mix(
    skin,
    skin * d.vec3f(1.1, 0.5, 0.42),
    0.55 * falling(0.03, 0.15, std.length((q - d.vec2f(0.32, -0.13)) * d.vec2f(1, 1.25))),
  );
  // Eyes, squeezed to a curve as they close
  const at = q - d.vec2f(0.205, 0.05);
  const tall = 0.085 * open;
  const ball = std.length(at * d.vec2f(1.45, 0.085 / std.max(tall, 0.012))) - 0.085;
  const lid = std.max(std.abs(at.y + 0.02 - at.x * at.x * 5) - 0.013, std.abs(at.x) - 0.08);
  const eye = std.select(lid, ball, open > 0.25);
  color = std.mix(color, ink, std.saturate(0.5 - eye / fine));
  const glint = std.length(at - d.vec2f(-0.012, 0.035)) - 0.02;
  color = std.mix(color, d.vec3f(1), std.saturate(0.5 - glint / fine) * std.step(0.6, open));
  const brow = std.max(
    std.abs(q.y - 0.2 - open * 0.03 + q.x * q.x * 0.5) - 0.016,
    std.abs(q.x - 0.2) - 0.075,
  );
  color = std.mix(color, skin * 0.28, std.saturate(0.5 - brow / fine));
  // The mouth
  const m = p.xy - d.vec2f(0, -0.235);
  const curve = std.max(
    std.abs(m.y - (m.x * m.x * 4.5 - 0.02) * smile) - 0.014,
    std.abs(m.x) - 0.115,
  );
  color = std.mix(color, ink, std.saturate(0.5 - curve / fine) * std.step(gape, 0.3));
  const wide = 0.07 + 0.045 * smile;
  const hole = std.length(m * d.vec2f(1 / wide, 1 / std.max(0.15 * gape, 0.02))) * wide - wide;
  const throat = std.mix(
    d.vec3f(0.09, 0.012, 0.015),
    d.vec3f(0.6, 0.12, 0.12),
    falling(-0.1, -0.02, m.y),
  );
  return std.mix(color, throat, std.saturate(0.5 - hole / fine) * std.step(0.3, gape));
};

/** The dog's face, on its fur. */
export const dogFace = (point: d.v3f, fur: d.v3f, fine: number) => {
  'use gpu';
  const p = point - d.vec3f(0, 1.16 + (who.$.more.w - 1) * 2.4, 0);
  if (p.z < -0.1) {
    return d.vec3f(fur);
  }
  const q = d.vec2f(std.abs(p.x), p.y);
  // A pale blaze, and one brown eye patch
  const pale = std.min(
    std.abs(p.x) - 0.09 - std.max(0, -p.y) * 0.5,
    std.length(p.xy + d.vec2f(0, 0.62)) - 0.3,
  );
  let color = std.mix(fur, d.vec3f(0.92, 0.85, 0.75), std.saturate(0.5 - pale / 0.03));
  const eye = std.length((q - d.vec2f(0.19, 0.08)) * d.vec2f(1.2, 1)) - 0.07;
  color = std.mix(color, d.vec3f(0.015), std.saturate(0.5 - eye / fine));
  const glint = std.length(q - d.vec2f(0.18, 0.11)) - 0.02;
  color = std.mix(color, d.vec3f(1), std.saturate(0.5 - glint / fine));
  const smile = std.max(std.abs(q.y + 0.31 + 0.07 * std.cos(q.x * 22)) - 0.013, q.x - 0.14);
  return std.mix(color, d.vec3f(0.03), std.saturate(0.5 - smile / fine) * std.step(0.3, p.z));
};
