// What flies in front of the sky: the kite on its line, and the flock that spells the warning

import { sdBezier } from '@typegpu/sdf';
import { d, std } from 'typegpu';
import { BIRDS } from './flock.ts';
import { EYE, type Inside } from './inside.ts';

/** Where the panorama shows a point. */
const shownAt = (p: d.v3f) => {
  'use gpu';
  const q = p - EYE;
  return d.vec2f(std.atan2(q.x, -q.z), q.y / std.max(std.length(q.xz), 1e-3));
};

export function createAloft({ world, joints, birds, skyLight }: Inside) {
  /** What flies in front of the sky: the kite on its line, and the flock that spells the warning. */
  const flown = (color: d.v3f, view: d.v2f, light: d.v3f) => {
    'use gpu';
    let result = d.vec3f(color);
    const now = world.$.time;
    const up = world.$.kite;
    const sky = skyLight(d.vec3f(0, 0.4, 1));
    if (up > 0.02) {
      const hand = shownAt(joints.$[3].xyz);
      const sway = d.vec2f(std.sin(now * 0.9) * 0.05, std.sin(now * 1.7) * 0.03);
      const at = std.mix(hand, d.vec2f(-0.62, 0.56) + sway, up);
      const sag = std.mix(hand, at, 0.5) + d.vec2f(0.03, -0.07 * up);
      const line = sdBezier(view, hand, sag, at);
      result = std.mix(result, sky * 0.25, std.smoothstep(0.0028, 0.001, line) * 0.8);
      const q = view - at;
      const turn = 0.45 + sway.x * 4;
      const local = d.vec2f(
        q.x * std.cos(turn) + q.y * std.sin(turn),
        q.y * std.cos(turn) - q.x * std.sin(turn),
      );
      const cloth = std.abs(local.x) / 0.05 + std.max(local.y / 0.055, -local.y / 0.095) - 1;
      const tail = std.abs(local.x - std.sin(local.y * 45 + now * 6) * 0.014) - 0.004;
      const ribbon = std.max(tail, std.max(local.y + 0.08, -local.y - 0.24));
      result = std.mix(
        result,
        d.vec3f(0.9, 0.8, 0.6) * (sky + light * 0.25),
        std.smoothstep(0.0015, -0.0015, ribbon),
      );
      const halves = std.select(
        d.vec3f(0.85, 0.1, 0.05),
        d.vec3f(0.95, 0.62, 0.12),
        local.x * local.y > 0,
      );
      result = std.mix(
        result,
        halves * (sky * 1.4 + light * 0.35),
        std.smoothstep(0.03, -0.03, cloth),
      );
    }
    const box = world.$.flock;
    if (world.$.formed >= 0 && std.all(std.gt(view, box.xy)) && std.all(std.lt(view, box.zw))) {
      let wings = d.f32(1);
      for (let i = d.u32(0); i < BIRDS; i++) {
        const bird = birds.$[i];
        const q = view - bird.xy;
        const span = std.abs(q.x);
        // Wings that rise from the body and bend down to their tips, banked by a turn
        const wing = bird.z * span - 11 * span * span + bird.w * q.x;
        const thick = 0.0135 * (1 - span / 0.033);
        wings = std.min(wings, std.max(std.abs(q.y - wing) - thick, span - 0.0305));
      }
      result = std.mix(result, sky * 0.035, std.smoothstep(0.0012, -0.0012, wings));
    }
    return result;
  };

  return flown;
}
