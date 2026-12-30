import { d, std } from 'typegpu';

/**
 * What the sun does in the lens at a point of the picture: a glow, rays, a ring, and ghosts of the
 * seven blades across the middle. Both points run from -1 to 1.
 */
export const flareAt = (at: d.v2f, sun: d.v2f, aspect: number) => {
  'use gpu';
  const p = (at - sun) * d.vec2f(aspect, 1);
  const away = std.length(p);
  const angle = std.atan2(p.y, p.x);
  const rays =
    std.pow(std.abs(std.cos(angle * 4 + 0.3)), 90) +
    0.5 * std.pow(std.abs(std.cos(angle * 7 + 1.1)), 60);
  let flare =
    d.vec3f(1, 0.82, 0.6) *
    (0.5 * std.exp(-away * 13) + 0.024 * std.exp(-away * 2.4) + rays * 0.22 * std.exp(-away * 6.5));
  flare += d.vec3f(1, 0.5, 0.3) * (0.035 * std.exp(-std.pow((away - 0.62) * 26, 2)));
  for (let i = 0; i < 5; i++) {
    const k = d.f32(i);
    const centre = sun * (-0.5 - 0.2 * k - 0.03 * k * k);
    const q = (at - centre) * d.vec2f(aspect, 1);
    const size = 0.035 + 0.028 * std.abs(k - 2.2);
    // Seven blades
    const turn = std.fract(std.atan2(q.y, q.x) / (Math.PI / 3.5)) - 0.5;
    const r = (std.length(q) * std.cos(turn * (Math.PI / 3.5))) / size;
    const disc = std.smoothstep(1, 0.92, r) * (0.35 + 0.65 * std.smoothstep(0.3, 1, r));
    flare +=
      std.mix(d.vec3f(1, 0.45, 0.2), d.vec3f(0.3, 0.8, 0.62), std.fract(k * 0.41)) * (disc * 0.028);
  }
  return flare;
};
