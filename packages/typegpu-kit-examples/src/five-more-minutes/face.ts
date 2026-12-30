import { materials } from '@typegpu/kit';
import { srgbToLinear } from '@typegpu/color';
import { d, std } from 'typegpu';

/** The clock's expression. */
export const Face = d.struct({
  /** Where the pupils look, from -1 to 1. */
  gaze: d.vec2f,
  /** How far each eye is shut, from 0 to 1. */
  lids: d.vec2f,
  /** Slant of the brows: above 0 is cross, below 0 worried. */
  brow: d.f32,
  /** How far the mouth is open, from 0 to 1. */
  mouth: d.f32,
  /** How the mouth curves: above 0 is a smile. */
  smile: d.f32,
  /** Pupil size, 1 at rest. */
  pupil: d.f32,
  /** Angles of the hour and minute hands, clockwise from twelve. */
  time: d.vec2f,
});

const paint = (r: number, g: number, b: number) => srgbToLinear(d.vec3f(r, g, b));
const IVORY = paint(0.99, 0.95, 0.86);
const INK = paint(0.13, 0.1, 0.16);
const LID = paint(0.95, 0.62, 0.5);
const BAGS = paint(0.86, 0.66, 0.66);
const TONGUE = paint(0.93, 0.36, 0.33);

const segment = (p: d.v2f, a: d.v2f, b: d.v2f) => {
  'use gpu';
  const pa = p - a;
  const ba = b - a;
  return std.length(pa - ba * std.saturate(std.dot(pa, ba) / std.dot(ba, ba)));
};

/** Distance to an ellipse, near enough for its edge. */
const ellipse = (p: d.v2f, r: d.v2f) => {
  'use gpu';
  const k = std.length(p / r);
  return ((k - 1) * k) / std.max(std.length(p / (r * r)), 1e-5);
};

/** Paints the dial at `p`, from -1 to 1 across it and 1 up at twelve. */
export const drawFace = (p: d.v2f, face: d.Infer<typeof Face>) => {
  'use gpu';
  const soft = std.max(std.length(std.fwidth(p)) * 0.6, 0.002);

  const out = std.length(p);
  let color = IVORY * (1 - 0.14 * std.smoothstep(0.55, 1, out));

  // Marks round the edge, longer every quarter
  const turn = (std.atan2(p.x, p.y) / (Math.PI * 2)) * 12;
  const mark = std.abs(turn - std.round(turn)) * ((Math.PI * 2) / 12) * out;
  const quarter = std.abs(std.fract(std.round(turn) / 3 + 0.25) - 0.25) < 0.01;
  const inner = std.select(d.f32(0.83), d.f32(0.76), quarter);
  const wide = std.select(d.f32(0.014), d.f32(0.026), quarter);
  const ticks = std.max(mark - wide, std.max(inner - out, out - 0.92));
  color = std.mix(color, INK, std.smoothstep(soft, -soft, ticks));

  // The hands meet where a nose would be
  const hour = d.vec2f(std.sin(face.time.x), std.cos(face.time.x));
  const minute = d.vec2f(std.sin(face.time.y), std.cos(face.time.y));
  const hands = std.min(
    segment(p, d.vec2f(), hour * 0.42) - 0.036,
    segment(p, d.vec2f(), minute * 0.7) - 0.024,
  );

  const mirrored = d.vec2f(std.abs(p.x), p.y);
  const left = p.x < 0;
  const lid = std.select(face.lids.y, face.lids.x, left);
  const socket = mirrored - d.vec2f(0.36, 0.17);
  const size = d.vec2f(0.215, 0.25);
  const eye = ellipse(socket, size);
  const side = std.select(d.f32(1), d.f32(-1), left);

  // Bags under the eyes
  const bag = std.abs(ellipse(socket + d.vec2f(0, 0.05), size * 1.12)) - 0.012;
  color = std.mix(
    color,
    BAGS,
    std.smoothstep(soft, -soft, bag) * std.smoothstep(-0.12, -0.2, socket.y) * 0.8,
  );

  const pupil = std.length(
    d.vec2f(socket.x * side, socket.y) - d.vec2f(face.gaze.x * 0.09, face.gaze.y * 0.11),
  );
  const iris = pupil - 0.1 * face.pupil;
  const glint = std.length(
    d.vec2f(socket.x * side, socket.y) -
      d.vec2f(face.gaze.x * 0.09 - 0.035, face.gaze.y * 0.11 + 0.045),
  );
  let look = d.vec3f(1, 0.99, 0.97) * (1 - 0.22 * std.smoothstep(0, 0.2, socket.y));
  look = std.mix(look, INK, std.smoothstep(soft, -soft, iris));
  look = std.mix(look, d.vec3f(1), std.smoothstep(soft, -soft, glint - 0.03));
  // The lid comes down in a shallow curve, and leaves a line where it ends
  const edge = std.mix(size.y * 1.15, -size.y * 0.55, lid) - socket.x * socket.x * 1.5;
  const shut = std.smoothstep(-soft, soft, socket.y - edge);
  look = std.mix(look, LID, shut);
  look = std.mix(look, INK, std.smoothstep(soft, -soft, std.abs(socket.y - edge) - 0.016));
  color = std.mix(color, look, std.smoothstep(soft, -soft, eye));
  color = std.mix(color, INK, std.smoothstep(soft, -soft, std.abs(eye) - 0.014));

  // Brows: one capsule over each eye, its inner end down when cross
  const slant = face.brow * 0.12;
  const lift = 0.5 - std.abs(face.brow) * 0.02 - lid * 0.05;
  const brow =
    segment(mirrored, d.vec2f(0.18, lift - slant), d.vec2f(0.52, lift + slant * 0.6)) - 0.045;
  color = std.mix(color, INK, std.smoothstep(soft, -soft, brow));

  color = std.mix(color, INK, std.smoothstep(soft, -soft, hands));
  color = std.mix(color, TONGUE, std.smoothstep(soft, -soft, out - 0.06));

  const curve = p.y + 0.42 - (p.x * p.x - 0.03) * face.smile * 3;
  const lips = std.max(std.abs(curve) - 0.018, std.abs(p.x) - 0.2);
  const gape = ellipse(
    p + d.vec2f(0, 0.46),
    d.vec2f(0.12 + 0.05 * face.mouth, 0.02 + 0.17 * face.mouth),
  );
  const tongue = ellipse(p + d.vec2f(0, 0.46 + 0.15 * face.mouth), d.vec2f(0.1, 0.08));
  const inside = std.mix(INK, TONGUE, std.smoothstep(soft, -soft, tongue));
  const talks = std.step(0.06, face.mouth);
  color = std.mix(color, INK, std.smoothstep(soft, -soft, lips) * (1 - talks));
  color = std.mix(color, inside, std.smoothstep(soft, -soft, gape) * talks);

  return materials.glossy(color, 0.16);
};
