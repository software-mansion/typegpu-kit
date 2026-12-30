import { cameras, passes } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std } from 'typegpu';
import { FLOOR } from './act.ts';
import { EYE, FUR, GOLD, Near, PAPER, PINK, SKIN, WHITE, type Players } from './cast.ts';
import { PIVOT } from './staging.ts';
import { box, TO_LAMP, TURN, WINDOW_CORNER, type Light } from './light.ts';

/** The painted night at the back of the stage. */
const BACK = -1.75;
/** The follow spot's lamp, high at the front of the house. */
const SPOT = d.vec3f(-0.55, 1.75, 1.15);
/** Where the moon hangs across the wide stage. */
const MOON = -0.62;
/** Ray steps, for the picture and for a shadow. */
const STEPS = 72;
const SHADOW_STEPS = 22;
/** World units a performer's nose may stand out from the window. */
const PROUD = 0.75;
/** Height of the sill, on the stage. */
const SILL = -0.9;
/** Depth nothing of the set comes nearer than, for the velvet to hang before it. */
const CURTAIN = 0.3;
/** Footlights along the sill, and the gap between them. */
const LAMPS = 9;

const Pixel = d.struct({ color: d.vec4f, depth: d.f32 });
const Corner = d.struct({ position: d.vec4f, world: d.vec3f });

/** How much of the spot's pool of light falls at `p`. */
const pool = (p: d.v3f) => {
  'use gpu';
  const axis = std.normalize(d.vec3f(0.06, -0.5, -0.75) - SPOT);
  const way = std.normalize(p - SPOT);
  return std.smoothstep(0.9, 0.965, std.dot(axis, way));
};

/** The tiny stage behind the window, ray-marched with its performers. */
export function createStage(players: Players, light: Light) {
  const { mood } = light;

  /** A place on the stage, in the world. */
  const inWorld = (p: d.v3f) => {
    'use gpu';
    return PIVOT + (p - PIVOT) * mood.$.near + d.vec3f(0, mood.$.lift, 0);
  };

  /** How far apart the props hang, for the width of the window. */
  const spread = () => {
    'use gpu';
    return 1.5 * (mood.$.window.x / 1.6) - 0.5;
  };

  /** Moon and stars of gilt card, hung on threads, and the shells of the footlights. */
  const props = (p: d.v3f) => {
    'use gpu';
    // Far from either, their distance is that to the slab or the sill that holds them
    let near = Near({ far: std.max(p.z + 1.3, 0.02), stuff: PAPER });
    if (p.z < -1.28) {
      const sway = std.sin(mood.$.time * 0.7) * 0.02;
      const m = p - d.vec3f(MOON * spread() + sway, 0.36, -1.42);
      const crescent = std.max(
        std.length(m.xy) - 0.2,
        0.17 - std.length(m.xy - d.vec2f(0.09, 0.04)),
      );
      const thread = std.max(std.length(m.xz + d.vec2f(0.1, 0)) - 0.0035, -m.y);
      near.far = std.min(std.max(crescent, std.abs(m.z) - 0.018), thread) * 0.9;
      for (let k = 0; k < 3; k++) {
        const f = d.f32(k);
        const s =
          p -
          d.vec3f(
            (0.12 + f * 0.36) * spread() + std.sin(mood.$.time * 0.8 + f * 2) * 0.015,
            0.52 - std.abs(f - 1) * 0.16,
            -1.35,
          );
        const turn = std.atan2(s.y, s.x) + 0.3 * f;
        const star = std.length(s.xy) - 0.042 - 0.018 * std.cos(turn * 5 - Math.PI / 2);
        const string = std.max(std.length(s.xz) - 0.003, -s.y);
        near.far = std.min(near.far, std.min(std.max(star, std.abs(s.z) - 0.012) * 0.75, string));
      }
    }
    const sill = std.max(p.y - SILL - 0.12, -0.2 - p.z);
    if (sill > 0.02) {
      near.far = std.min(near.far, sill);
    } else {
      // The lamps are the player's: they stay put as the view closes in
      const w = PIVOT + (p - PIVOT) * mood.$.near;
      const gap = (mood.$.window.x * 2) / LAMPS;
      const slot = std.clamp(std.floor(w.x / gap + 0.5), -(LAMPS - 1) / 2, (LAMPS - 1) / 2);
      const q = w - d.vec3f(slot * gap, SILL - 0.006, -0.095);
      // A gilt shell stands between each lamp and the house
      const ribs = std.cos(std.atan2(q.x, q.y) * 14) * 0.0022;
      const shell = std.max(
        std.abs(std.length(q * d.vec3f(0.92, 1, 1)) - 0.072 - ribs) - 0.004,
        -q.z,
      );
      near = Near({ far: (shell * 0.85) / mood.$.near, stuff: GOLD });
    }
    return near;
  };

  const field = (p: d.v3f) => {
    'use gpu';
    const cast = players.field(p);
    const extra = props(p);
    if (extra.far < cast.far) return Near(extra);
    return Near(cast);
  };

  const normalAt = (p: d.v3f) => {
    'use gpu';
    const e = d.vec2f(1, -1) * 0.0015;
    return std.normalize(
      e.xyy * field(p + e.xyy).far +
        e.yyx * field(p + e.yyx).far +
        e.yxy * field(p + e.yxy).far +
        e.xxx * field(p + e.xxx).far,
    );
  };

  /** Share of the spot's light past the cast. */
  const shadow = (p: d.v3f) => {
    'use gpu';
    if (mood.$.awake < 0.5) return d.f32(1);
    const way = std.normalize(SPOT - p);
    let lit = d.f32(1);
    let t = d.f32(0.03);
    for (let i = 0; i < SHADOW_STEPS; i++) {
      const far = players.field(p + way * t).far;
      lit = std.min(lit, 0.5 + (far * 7) / t);
      t += std.clamp(far, 0.025, 0.2);
      if (lit < 0.01 || t > 1.8) break;
    }
    const s = std.saturate(lit);
    return s * s * (3 - 2 * s);
  };

  /** Light on a point of the stage. */
  const shade = (p: d.v3f, n: d.v3f, view: d.v3f, base: d.v3f, stuff: number, lit: number) => {
    'use gpu';
    const show = mood.$.stage;
    const toSpot = std.normalize(SPOT - p);
    const soft = std.saturate((std.dot(n, toSpot) + 0.25) / 1.25);
    let color = base * d.vec3f(1.5, 1.28, 0.98) * (soft * lit * show * std.mix(0.4, 1.35, pool(p)));

    // The footlights glow from the sill
    const down = d.vec3f(0, SILL - 0.02 - p.y, -0.03 - p.z);
    const far = std.length(down);
    const up = std.saturate((std.dot(n, down / far) + 0.3) / 1.3);
    color += base * light.footColor * ((up * mood.$.foot * 0.42) / (0.18 + far * far * 1.9));

    // Blue from the painted night, and the working light when the curtain is shut
    const rim = std.pow(1 - std.saturate(std.dot(n, view)), 3);
    const night = std.saturate(-n.z * 0.5 + 0.5);
    color += (base * night * 0.35 + rim * 0.12) * d.vec3f(0.16, 0.5, 0.62) * (0.25 + show * 0.75);
    color += base * d.vec3f(0.12, 0.1, 0.11) * (0.5 + 0.5 * n.y);

    // Whatever stands out from the window is in the house's light
    const out = std.smoothstep(-0.62, -0.18, p.z);
    if (out > 0) {
      const past =
        light.pastVelvet(inWorld(p), n, d.f32(3), TURN) * light.throughWindow(inWorld(p));
      const facing = std.saturate((std.dot(n, TO_LAMP) + 0.2) / 1.2);
      const room = std.mix(d.vec3f(0.07, 0.05, 0.08), d.vec3f(0.62, 0.55, 0.52), mood.$.house);
      color += base * (light.lamp() * (facing * past) + room * (0.6 + 0.4 * n.y)) * out;
    }

    const middle = std.normalize(toSpot + view);
    const shine = std.pow(std.saturate(std.dot(n, middle)), 48);
    const lamp = std.normalize(TO_LAMP + view);
    const front = std.pow(std.saturate(std.dot(n, lamp)), 40) * out * mood.$.house;
    let gloss = d.f32(0.12);
    if (stuff === GOLD) gloss = 0.9;
    if (stuff === EYE) gloss = 1.2;
    if (stuff === SKIN) gloss = 0.24;
    if (stuff === FUR || stuff === WHITE) gloss = 0.02;
    color += d.vec3f(1, 0.88, 0.7) * (gloss * (shine * lit * show + front));
    if (stuff === SKIN || stuff === PINK) {
      color += base * d.vec3f(0.5, 0.06, 0.03) * (rim * (show + mood.$.house) * 0.8);
    }
    if (stuff === PAPER) color += base * (0.35 * show);
    return color;
  };

  /** The night painted on the backcloth. */
  const night = (p: d.v2f) => {
    'use gpu';
    const h = p.y - FLOOR;
    let color = std.mix(
      d.vec3f(0.05, 0.33, 0.36),
      d.vec3f(0.006, 0.045, 0.1),
      std.saturate(h / 1.7),
    );
    const halo = std.length(p - d.vec2f(MOON * spread(), 0.36));
    color += d.vec3f(0.28, 0.3, 0.2) * std.exp(-halo * halo * 7);
    const brush =
      perlin2d.sample(p * d.vec2f(3, 11)) * 0.12 + perlin2d.sample(p * d.vec2f(16, 40)) * 0.07;
    color *= 1 + brush;
    const far = 0.62 + std.sin(p.x * 2.2 + 0.8) * 0.12 + std.sin(p.x * 5.3) * 0.03;
    const mid = 0.4 + std.sin(p.x * 1.7 - 1.2) * 0.13 + std.sin(p.x * 7.1) * 0.018;
    color = std.mix(
      color,
      d.vec3f(0.022, 0.16, 0.19) * (1 + brush),
      std.smoothstep(0.006, -0.006, h - far),
    );
    color = std.mix(
      color,
      d.vec3f(0.012, 0.075, 0.1) * (1 + brush),
      std.smoothstep(0.006, -0.006, h - mid),
    );
    return color;
  };

  /** The set behind the cast: boards, backcloth and black wings. */
  const set = (from: d.v3f, way: d.v3f, hidden: boolean) => {
    'use gpu';
    const toBack = (BACK - from.z) / way.z;
    const toFloor = std.select(d.f32(1e3), (FLOOR - from.y) / way.y, way.y < -1e-4);
    if (toFloor < toBack) {
      const p = from + way * toFloor;
      const board = std.floor(p.x * 7.5);
      const seam = std.abs(std.fract(p.x * 7.5) - 0.5);
      const tone = 0.95 + 0.4 * perlin2d.sample(d.vec2f(board * 1.37 + 0.5, 0.5));
      const grain = 1 + perlin2d.sample(d.vec2f(p.x * 60, p.z * 5)) * 0.18;
      const wood = d.vec3f(0.36, 0.17, 0.065) * (tone * grain * std.smoothstep(0.5, 0.47, seam));
      // Dark where something stands on the boards
      let clear = d.f32(1);
      let lit = d.f32(1);
      if (!hidden) {
        clear = std.saturate(players.field(p + d.vec3f(0, 0.07, 0)).far / 0.075);
        lit = shadow(p) * std.mix(0.25, 1, clear);
      }
      return d.vec4f(
        shade(p, d.vec3f(0, 1, 0), way * -1, wood * std.mix(0.45, 1, clear), d.f32(0), lit),
        toFloor,
      );
    }
    const p = from + way * toBack;
    const wings = std.smoothstep(1.35, 1.8, std.abs(p.x));
    const glow = std.mix(0.16, 1.15, mood.$.stage) * (0.55 + 0.6 * std.exp(-(p.y - FLOOR) * 1.5));
    let lit = d.f32(1);
    if (!hidden) {
      lit = std.mix(0.55, 1, shadow(p));
    }
    return d.vec4f(night(p.xy) * (glow * lit * (1 - wings * 0.8)), toBack);
  };

  return passes.drawing({
    label: 'stage',
    draw: (pass) => pass.draw(6),
    Vertex: Corner,
    at: (vertex) => {
      'use gpu';
      const x = std.select(d.f32(-1), d.f32(1), vertex === 1 || vertex === 2 || vertex === 4);
      const y = std.select(d.f32(-1), d.f32(1), vertex === 2 || vertex === 4 || vertex === 5);
      // Taller than the window at its foot, for a nose that hangs out over the controls
      const low = -mood.$.window.y - 0.42;
      const high = mood.$.window.y + 0.02;
      const world = d.vec3f(x * (mood.$.window.x + 0.02), std.mix(low, high, y * 0.5 + 0.5), 0);
      return Corner({ position: cameras.toClip(world), world });
    },
    pixelOf: ({ world }) => {
      'use gpu';
      const way = std.normalize(world - cameras.current.$.position);
      const toGlass = std.distance(world, cameras.current.$.position);
      // The ray in the stage's own places, whose lengths are the world's over how near it is
      const near = mood.$.near;
      const eye = PIVOT + (cameras.current.$.position - d.vec3f(0, mood.$.lift, 0) - PIVOT) / near;
      const pixel = (std.fwidth(world.x) * 0.75) / near;
      const inside = box(world.xy, mood.$.window, WINDOW_CORNER) < 0.004;
      const first = (toGlass - PROUD / -way.z) / near;
      const last = std.select(toGlass / near, (BACK + 0.02 - eye.z) / way.z, inside);

      const hidden = mood.$.awake < 0.5 || std.abs(world.x - mood.$.gap.x) > mood.$.gap.y;
      let t = first;
      let hit = false;
      let stuff = d.f32(0);
      /** The nearest the ray came to the cast without meeting it, in pixels, and where. */
      let least = d.f32(1);
      let grazed = d.f32(0);
      let grazedStuff = d.f32(0);
      for (let i = 0; i < STEPS; i++) {
        if (hidden) break;
        const met = field(eye + way * t);
        if (met.far < 0.0009) {
          hit = true;
          stuff = met.stuff;
          break;
        }
        if (met.far < pixel * least) {
          least = met.far / pixel;
          grazed = t;
          grazedStuff = met.stuff;
        }
        t += met.far;
        if (t > last) break;
      }
      if (!hit && !inside && least >= 1) {
        return Pixel({ color: d.vec4f(), depth: 1 });
      }

      let color = d.vec3f();
      let deep = t;
      if (!hit) {
        const back = set(eye, way, hidden);
        color = d.vec3f(back.xyz);
        deep = std.max(back.w, (toGlass - CURTAIN / way.z) / near);
        t = grazed;
        stuff = grazedStuff;
      }
      const cover = std.select(1 - least, d.f32(1), hit);
      if (cover > 0) {
        const p = eye + way * t;
        const n = normalAt(p);
        const lit = shadow(p + n * 0.02);
        const base = players.paint(p, stuff);
        color = std.mix(color, shade(p, n, way * -1, base, stuff, lit), cover);
        if (cover > 0.5) deep = t;
      }
      const clip = cameras.toClip(inWorld(eye + way * deep));
      return Pixel({ color: d.vec4f(color, 1), depth: clip.z / clip.w });
    },
    depthOf: (pixel) => {
      'use gpu';
      return pixel.depth;
    },
  });
}
