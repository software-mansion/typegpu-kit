import { sdLine, sdRoundedBox2d } from '@typegpu/sdf';
import { d, std } from 'typegpu';

// The view that comes with a window seat without a window: felt pen on paper, and two bits of tape

const PAPER = d.vec2f(0.125, 0.165);
const TILT = 0.07;

/** Coverage of a pen stroke `wide` metres across at distance `away` from its line. */
const stroke = (away: number, wide: number) => {
  'use gpu';
  return std.smoothstep(wide * 0.62, wide * 0.36, away);
};

/** Colour with coverage in w, and the paper's soft shadow on the wall. */
const Drawn = d.struct({ color: d.vec4f, under: d.f32 });

/** The drawing at `q` metres from its middle. */
export const keepsake = (q: d.v2f) => {
  'use gpu';
  const c = Math.cos(TILT);
  const s = Math.sin(TILT);
  const flat = d.vec2f(q.x * c + q.y * s, q.y * c - q.x * s);
  // An unsteady hand
  const p = flat + d.vec2f(std.sin(flat.y * 71), std.sin(flat.x * 83 + 1)) * 0.0016;
  const sheet = sdRoundedBox2d(flat, PAPER, 0.002);
  const cover = std.smoothstep(0.0008, -0.0008, sheet);
  let color = d.vec3f(1, 0.98, 0.92);

  const pane = sdRoundedBox2d(p - d.vec2f(0, 0.006), d.vec2f(0.078, 0.112), 0.07);
  // Crayon sky, in strokes that miss the edge
  const hatch = std.smoothstep(0.1, 0.45, std.abs(std.fract((p.x + p.y * 0.6) * 88) - 0.5));
  const sky = std.smoothstep(0.002, -0.004, pane) * std.smoothstep(-0.034, -0.026, p.y);
  color = std.mix(color, d.vec3f(0.3, 0.58, 0.86), sky * (0.35 + 0.5 * hatch));

  const sun = p - d.vec2f(0.022, 0.044);
  const r = std.length(sun);
  const ray = std.abs(std.fract((std.atan2(sun.y, sun.x) / (2 * Math.PI)) * 9) - 0.5);
  const rays =
    std.smoothstep(0.14, 0.09, ray) *
    std.smoothstep(0.024, 0.026, r) *
    std.smoothstep(0.04, 0.038, r);
  color = std.mix(color, d.vec3f(0.98, 0.7, 0.08), std.max(rays, std.smoothstep(0.0195, 0.018, r)));

  const ink = d.vec3f(0.09, 0.07, 0.14);
  const eyes = std.length(d.vec2f(std.abs(sun.x) - 0.006, sun.y - 0.003)) - 0.0016;
  const grin = std.max(std.abs(std.length(sun - d.vec2f(0, 0.001)) - 0.0095), sun.y + 0.002);
  let line = std.max(std.smoothstep(0.0006, 0, eyes), stroke(grin, 0.003));
  // Three humps for a cloud
  const cloud = p - d.vec2f(-0.03, -0.004);
  const humps = std.min(
    std.min(std.length(cloud) - 0.017, std.length(cloud - d.vec2f(0.02, -0.004)) - 0.012),
    std.length(cloud + d.vec2f(0.02, 0.005)) - 0.011,
  );
  const puff = std.max(humps, -cloud.y - 0.012);
  color = std.mix(color, d.vec3f(0.96, 0.95, 0.92), std.smoothstep(0.001, -0.001, puff));
  line = std.max(line, stroke(std.abs(puff), 0.004));
  // The sea, and the frame twice round
  const wave = std.abs(p.y + 0.034 + std.sin(p.x * 130) * 0.003);
  const inside = std.smoothstep(0.002, -0.001, pane);
  line = std.max(line, stroke(wave, 0.004) * inside);
  line = std.max(
    line,
    stroke(std.abs(p.y + 0.055 + std.sin(p.x * 110 + 2) * 0.003), 0.003) * inside,
  );
  line = std.max(line, stroke(std.abs(pane), 0.005));
  line = std.max(line, stroke(std.abs(pane - 0.012), 0.0035));
  line = std.max(line, stroke(sdLine(p, d.vec2f(-0.02, 0.1), d.vec2f(0.022, 0.101)), 0.005));
  color = std.mix(color, ink, line);

  const bit = d.vec2f(std.abs(flat.x) - 0.108, flat.y - 0.155);
  const strip = sdRoundedBox2d(
    d.vec2f(bit.x + bit.y, bit.y - bit.x) * Math.SQRT1_2,
    d.vec2f(0.013, 0.032),
    0.001,
  );
  const tape = std.smoothstep(0.001, -0.001, strip);
  color = std.mix(color, d.vec3f(0.95, 0.84, 0.52), tape * 0.75);
  const under = std.smoothstep(
    0.02,
    -0.004,
    sdRoundedBox2d(flat + d.vec2f(0.003, 0.007), PAPER, 0.006),
  );
  return Drawn({ color: d.vec4f(color * 1.35, std.max(cover, tape * 0.85)), under });
};
