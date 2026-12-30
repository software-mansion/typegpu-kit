import { d, std } from 'typegpu';
import { EYES, distanceTo, eyeAt, outward, paintAt } from './form.ts';
import type { Patch } from './points.ts';

/** The paper that takes the form's shadow, away from the light. */
export const PATCH: Patch = { x: 0.5, z: -0.42, across: 1.55, deep: 1.3 };
/** Towards the light, over the viewer's left shoulder. */
export const LIGHT = d.vec3f(-0.42, 0.83, 0.42);

/** A place that ink can hold: on the form, turning with it, or on the paper beside it. */
export const Dot = d.struct({
  /** Where it is, in the form's space, or the world's for paper. */
  home: d.vec3f,
  /** Its turn to show, 0 to 1: the darker or nearer the surface, the higher the rank that shows. */
  rank: d.f32,
  normal: d.vec3f,
  /** How open the place is to the sky, 0 to 1. */
  open: d.f32,
  /** Solid ink there, such as an eye's, 0 to 1. */
  paint: d.f32,
  paper: d.u32,
  /** The eye it is in, 1 or 2, or 0. */
  eye: d.u32,
});

/** What the dots read each frame. */
export const Look = d.struct({
  eye: d.vec3f,
  /** World units across a pixel, one unit from the eye. */
  pixel: d.f32,
  /** To the light, a unit vector. */
  light: d.vec3f,
  /** A printed dot's radius in pixels. */
  dot: d.f32,
  /** The cosine and sine of the form's turn. */
  turn: d.vec2f,
  /** A loose bead's radius in world units. */
  bead: d.f32,
  /** How dark the shading is, 1 as drawn. */
  depth: d.f32,
  /** Dots kept per square world unit. */
  density: d.f32,
  /** 1 for light ink on dark paper, which draws the light instead of the dark. */
  chalk: d.f32,
  /** How far the eyes are shut, 0 to 1. */
  blink: d.f32,
  /** Simulated seconds. */
  time: d.f32,
  /** Seconds since the last frame. */
  dt: d.f32,
});
export type Look = d.Infer<typeof Look>;

/** Turns `v` from the form's space to the world's. */
export const turned = (v: d.v3f, turn: d.v2f) => {
  'use gpu';
  return d.vec3f(turn.x * v.x + turn.y * v.z, v.y, turn.x * v.z - turn.y * v.x);
};
/** Turns `v` from the world's space to the form's. */
export const unturned = (v: d.v3f, turn: d.v2f) => {
  'use gpu';
  return d.vec3f(turn.x * v.x - turn.y * v.z, v.y, turn.x * v.z + turn.y * v.x);
};

/** Moves a sampled place onto the form and measures it, once. */
export const measure = (place: d.v4f, rank: number) => {
  'use gpu';
  let home = d.vec3f(place.xyz);
  let normal = d.vec3f(0, 1, 0);
  let open = d.f32(1);
  if (place.w < 0.5) {
    normal = outward(home);
    home -= normal * distanceTo(home);
    normal = outward(home);
    let closed = d.f32(0);
    for (const k of std.range(1, 6)) {
      const far = d.f32(k) * 0.07;
      const at = home + normal * far;
      closed += (far - std.min(distanceTo(at), at.y + 0.02)) * (0.72 / far) * 0.36;
    }
    open = std.saturate(1 - closed);
  }
  return Dot({
    home,
    rank,
    normal,
    open,
    paint: paintAt(home) * std.step(place.w, 0.5),
    paper: d.u32(place.w),
    eye: eyeAt(home),
  });
};

/** How much of the light reaches `p` past the form, in the form's space. */
const sunlit = (p: d.v3f, light: d.v3f) => {
  'use gpu';
  let lit = d.f32(1);
  let far = d.f32(0.05);
  for (let k = 0; k < 18; k++) {
    const gap = distanceTo(p + light * far);
    lit = std.min(lit, 0.5 + (gap * 7) / far);
    if (lit < 0.02 || far > 2.6) {
      break;
    }
    far += std.clamp(gap * 0.9, 0.05, 0.3);
  }
  lit = std.saturate(lit);
  return lit * lit * (3 - 2 * lit);
};

/** How dark the form is at a dot, 0 to 1. */
export const formTone = (look: Look, dot: d.Infer<typeof Dot>, home: d.v3f, normal: d.v3f) => {
  'use gpu';
  const facing = std.dot(normal, look.light);
  let lit = d.f32(0);
  if (facing > 0) {
    const light = unturned(look.light, look.turn);
    lit = facing * sunlit(dot.home + dot.normal * 0.02, light);
  }
  // Light the paper throws back, from below and from the side away from the sun
  const back = std.saturate(0.5 - 0.5 * normal.y) * 0.24 + std.saturate(-facing) * 0.14;
  const sky = (0.5 + 0.5 * normal.y) * 0.16;
  const light = std.saturate(lit * 1.12 + (back + sky) * dot.open);
  let ink = std.pow(1 - light, 1.7) * std.mix(1.15, 0.92, dot.open);
  // A soft edge where the surface turns away, which keeps the outline against the paper
  const toEye = std.normalize(look.eye - home);
  const edge = 1 - std.saturate(std.dot(normal, toEye));
  ink = std.max(ink, edge * edge * edge * 0.62);
  ink = std.saturate(ink * look.depth);
  const lid = std.abs(dot.home.y - EYES.y);
  const shut = dot.eye > 0 && lid > EYES.half * (1 - look.blink) + 0.02;
  const paint = std.select(dot.paint, 0, shut);
  if (look.chalk > 0.5) {
    return (
      std.saturate(std.max(light * light * 0.62 * look.depth, edge * edge * 0.3)) * (1 - paint)
    );
  }
  return std.max(ink, paint);
};

/** How dark the form's shadow is on the paper at `home`, fading out at the patch's rim. */
export const paperTone = (look: Look, home: d.v3f) => {
  'use gpu';
  const out = std.length((home.xz - d.vec2f(PATCH.x, PATCH.z)) / d.vec2f(PATCH.across, PATCH.deep));
  const at = unturned(home, look.turn);
  const gap = distanceTo(at + d.vec3f(0, 0.01, 0));
  if (out > 1 || gap < 0) {
    return 0;
  }
  const shade = 1 - sunlit(at, unturned(look.light, look.turn));
  if (look.chalk > 0.5) {
    const pool = std.smoothstep(1, 0, out);
    return (1 - shade) * std.smoothstep(0, 0.3, gap) * pool * 0.4 * look.depth;
  }
  const crease = 1 - std.smoothstep(0, 0.22, gap);
  const far = std.smoothstep(1, 0.35, out);
  return std.saturate((shade * 0.62 * far + crease * crease * 0.5) * look.depth);
};
