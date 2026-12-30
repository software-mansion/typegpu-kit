import { srgbToLinear } from '@typegpu/color';
import { cameras, passes } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuReadonly, type TgpuRoot } from 'typegpu';
import type { Fleet } from './canopy.ts';
import { KINDS, type Entry } from './files.ts';
import { BOUNCE, hazed, SKYLIGHT, SUN, SUNLIGHT } from './light.ts';
import { FILTER, toShade } from './shade.ts';
import { BACK, Corner, createShapes, EAR, EDGE, FLAP, FRONT, SHEETS } from './shapes.ts';

const rgb = (code: number) =>
  srgbToLinear(d.vec3f((code >> 16) / 255, ((code >> 8) & 255) / 255, (code & 255) / 255));

const PAPER = rgb(0xfffaf0);
const INK = rgb(0x3b4a5a);
const FAINT = rgb(0xb9c0c4);
const BLUE = rgb(0x3f7fe8);
const DEEP = rgb(0x2a5fc4);
const YELLOW = rgb(0xffb938);
const AMBER = rgb(0xe8921a);
const GREEN = rgb(0x1f9d63);
const NIGHT = rgb(0x1d2436);
const ROSE = rgb(0xff4f78);
const DUSK = rgb(0xffc27a);
const DAY = rgb(0x5aa9d6);
const HILL = rgb(0x4c7f8f);
const PINES = rgb(0x245a4c);
const CORAL = rgb(0xff5a7a);
const PEACH = rgb(0xff9350);
const MINT = rgb(0x59d6b4);
const PINK = rgb(0xff6f8f);
const INKS = tgpu.const(d.arrayOf(d.vec3f, 3), [YELLOW, MINT, PINK]);
const [PAGE, FOLDER, PICTURE, ZIP, SONG, SHEET, CODE] = KINDS.map((_, k) => k) as [
  number,
  number,
  number,
  number,
  number,
  number,
  number,
];

const Card = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  local: d.vec2f,
  face: d.u32,
  file: d.u32,
});

/** 1 inside a shape at signed distance `distance`, smoothed over `blur`. */
const inside = (distance: number, blur: number) => {
  'use gpu';
  return std.saturate(0.5 - distance / blur);
};

/** Rows of text as bars, ragged at their right. */
const lines = (p: d.v2f, top: number, rows: number, step: number, blur: number) => {
  'use gpu';
  const row = std.floor((top - p.y) / step);
  if (row < 0 || row >= d.f32(rows)) return d.f32(0);
  const y = p.y - (top - (row + 0.5) * step);
  const long = 0.3 + 0.16 * std.sin(row * 2.4 + 1);
  return inside(
    sdRoundedBox2d(d.vec2f(p.x + 0.5 - long, y), d.vec2f(long, step * 0.22), step * 0.2),
    blur,
  );
};

/** The picture on the front of a file. */
const art = (kind: number, p: d.v2f, blur: number) => {
  'use gpu';
  let color = d.vec3f(PAPER);
  if (kind === PAGE) {
    color = std.mix(
      color,
      ROSE,
      inside(sdRoundedBox2d(p - d.vec2f(-0.2, 0.58), d.vec2f(0.3, 0.075), 0.03), blur),
    );
    color = std.mix(color, FAINT, lines(p, 0.36, 6, 0.185, blur));
  } else if (kind === PICTURE) {
    const frame = inside(sdRoundedBox2d(p, d.vec2f(0.67, 0.59), 0.05), blur);
    let view = std.mix(DUSK, DAY, std.smoothstep(-0.3, 0.6, p.y));
    view = std.mix(
      view,
      d.vec3f(1.4, 1.05, 0.5),
      inside(std.length(p - d.vec2f(0.3, 0.2)) - 0.15, blur),
    );
    view = std.mix(
      view,
      HILL,
      inside(p.y + 0.12 - 0.42 * (1 - std.abs(p.x + 0.25) * 1.5), blur * 1.5),
    );
    view = std.mix(
      view,
      PINES,
      inside(p.y + 0.34 - 0.3 * (1 - std.abs(p.x - 0.35) * 1.2), blur * 1.5),
    );
    color = std.mix(color, view, frame);
  } else if (kind === SONG) {
    color = std.mix(CORAL, PEACH, std.saturate(p.y * 0.6 + 0.5));
    let note = std.length((p - d.vec2f(-0.24, -0.3)) * d.vec2f(1, 1.25)) - 0.17;
    note = std.min(note, std.length((p - d.vec2f(0.28, -0.2)) * d.vec2f(1, 1.25)) - 0.17);
    note = std.min(note, sdRoundedBox2d(p - d.vec2f(-0.105, 0.03), d.vec2f(0.035, 0.36), 0.01));
    note = std.min(note, sdRoundedBox2d(p - d.vec2f(0.415, 0.13), d.vec2f(0.035, 0.36), 0.01));
    note = std.min(
      note,
      sdRoundedBox2d(
        d.vec2f(p.x - 0.155, p.y - 0.4 - (p.x - 0.155) * 0.19),
        d.vec2f(0.295, 0.075),
        0.01,
      ),
    );
    color = std.mix(color, PAPER, inside(note, blur));
  } else if (kind === SHEET) {
    color = std.mix(color, GREEN, inside(0.52 - p.y, blur));
    const cell = d.vec2f((p.x + 0.66) / 0.33, (p.y + 0.88) / 0.2);
    const line = std.abs(std.fract(cell + 0.5) - 0.5) * d.vec2f(0.33, 0.2);
    const grid = inside(std.min(line.x, line.y) - 0.012, blur) * std.step(p.y, 0.5);
    color = std.mix(color, FAINT, grid);
    const chosen = std.floor(cell);
    if ((chosen.x === 2 && chosen.y === 3) || (chosen.x === 1 && chosen.y === 5)) {
      color = std.mix(color, GREEN, 0.35);
    }
  } else if (kind === CODE) {
    color = d.vec3f(NIGHT);
    for (let row = 0; row < 6; row++) {
      const y = 0.52 - d.f32(row) * 0.2;
      const indent = std.abs(std.sin(d.f32(row) * 1.9)) * 0.3;
      const long = 0.17 + 0.13 * std.abs(std.sin(d.f32(row) * 3.1 + 1));
      const bar = sdRoundedBox2d(p - d.vec2f(-0.46 + indent + long, y), d.vec2f(long, 0.045), 0.04);
      const ink = INKS.$[row % 3];
      color = std.mix(color, ink, inside(bar, blur));
    }
  }
  return color;
};

/** Two wide eyes that open as fear grows, and look where `mood` says. */
const eyes = (albedo: d.v3f, p: d.v2f, mood: d.v4f, blur: number) => {
  'use gpu';
  if (mood.y < 0.02) return d.vec3f(albedo);
  let color = d.vec3f(albedo);
  const wide = std.smoothstep(0, 0.35, mood.y);
  for (let k = 0; k < 2; k++) {
    const side = d.f32(k) * 2 - 1;
    const q = p - d.vec2f(side * 0.27, -0.08);
    const white = std.length(q * d.vec2f(1.08, 1 / std.max(wide, 0.05))) - 0.235;
    const pupil = std.length(q - d.vec2f(mood.z, mood.w) * 0.105) - 0.085;
    color = std.mix(color, INK * 0.6, inside(white - 0.03, blur));
    color = std.mix(color, PAPER * 1.05, inside(white, blur));
    color = std.mix(color, NIGHT * 0.4, inside(std.max(pupil, white), blur));
    color = std.mix(
      color,
      PAPER,
      inside(
        std.length(q - d.vec2f(mood.z, mood.w) * 0.105 - d.vec2f(-0.03, 0.035)) - 0.026,
        blur,
      ) * wide,
    );
  }
  // A small mouth, open
  const mouth = std.length((p - d.vec2f(0, -0.44)) * d.vec2f(1, 1.3)) - 0.065 * mood.y;
  return std.mix(color, NIGHT * 0.5, inside(mouth, blur) * wide);
};

/** The files themselves, wherever they hang, stand or lie. */
export function createCards(root: TgpuRoot, fleet: Fleet, entries: readonly Entry[]) {
  const { corners, most } = createShapes();
  const mesh = root.createReadonly(d.arrayOf(Corner, corners.length), corners);
  const kinds: TgpuReadonly<d.WgslArray<d.U32>> = root.createReadonly(
    d.arrayOf(d.u32, entries.length),
    entries.map(({ kind }) => KINDS.indexOf(kind)),
  );
  /**
   * For each file: how much it still shines like a screen, 1 in the window and 0 out in the light,
   * how frightened it is, and where its eyes look.
   */
  const moods = root.createReadonly(d.arrayOf(d.vec4f, entries.length));
  const body = fleet.bodies.as('readonly');
  const order = fleet.orders.as('readonly');

  /** A point on a file, from its own `local` place. */
  const placed = (file: number, local: d.v3f) => {
    'use gpu';
    const a = body.$[file].at[0];
    const b = body.$[file].at[1];
    const foot = body.$[file].at[2];
    const head = (a + b) * 0.5;
    const right = std.normalize(b - a);
    const up = std.normalize(head - foot);
    const ahead = std.cross(right, up);
    // A heavy one is squashed on its foot as it hits the ground, and shudders there
    const age = body.$[file].landed;
    const heavy = age > 0 && order.$[file].mass > 5;
    const hit = std.select(d.f32(0), 0.34 * std.exp(-age * 9), heavy);
    const sway = std.select(d.f32(0), 0.3 * std.exp(-age * 3.4) * std.sin(age * 34), heavy);
    const scale = order.$[file].scale;
    const at = local * scale * d.vec3f(1 + hit * 0.6, 1 - hit, 1 + hit);
    // The corners stand 0.86 above the middle
    const middle = head - up * (0.86 * std.min(scale, 1) + 0.66 * scale * hit);
    const across = at.x + sway * (at.y + 0.66 * scale);
    return middle + right * across + up * at.y + ahead * at.z;
  };

  const cardAt = (vertexIndex: number, file: number) => {
    'use gpu';
    const kind = kinds.$[file];
    let shape = d.u32(0);
    if (kind === FOLDER || kind === ZIP) shape = 1;
    if (kind === PICTURE || kind === SONG) shape = 2;
    const corner = Corner(mesh.$[shape * most + vertexIndex]);
    const world = placed(file, corner.at);
    const normal = placed(file, corner.at + corner.normal) - world;
    const gone = order.$[file].scale < 0.01;
    const clip = cameras.toClip(world);
    return Card({
      position: std.select(clip, d.vec4f(2, 2, 2, 1), gone),
      world,
      normal,
      local: corner.at.xy,
      face: corner.face,
      file,
    });
  };

  const parts = {
    Vertex: Card,
    interpolate: { face: 'flat', file: 'flat' },
    at: cardAt,
  } as const;
  const drawing = passes.drawing({
    ...parts,
    label: 'files',
    draw: (pass) => pass.draw(most, entries.length),
    pixelOf: ({ world, normal, local, face, file }) => {
      'use gpu';
      const blur = std.max(std.length(std.fwidth(local)), 0.004);
      const kind = kinds.$[file];
      const holds = kind === FOLDER || kind === ZIP;
      const light = std.select(BLUE, YELLOW, kind === ZIP);
      const deep = std.select(DEEP, AMBER, kind === ZIP);
      let albedo = d.vec3f(PAPER) * 0.86;
      if (holds) {
        albedo = d.vec3f(deep);
        if (face === FLAP) {
          albedo = light * (0.92 + 0.22 * local.y);
          if (kind === ZIP) {
            const tooth = std.step(0.5, std.fract(local.y * 7));
            const side = std.select(-0.05, 0.05, tooth > 0.5);
            const teeth = sdRoundedBox2d(
              d.vec2f(local.x - side, (std.fract(local.y * 14) - 0.5) / 14),
              d.vec2f(0.055, 0.022),
              0.01,
            );
            albedo = std.mix(albedo, INK, inside(teeth, blur) * std.step(-0.3, local.y));
            const tag = sdRoundedBox2d(local - d.vec2f(0, -0.42), d.vec2f(0.1, 0.15), 0.05);
            albedo = std.mix(albedo, INK, inside(tag, blur));
            albedo = std.mix(
              albedo,
              light,
              inside(sdRoundedBox2d(local - d.vec2f(0, -0.47), d.vec2f(0.05, 0.05), 0.03), blur),
            );
          }
        }
        if (face === FLAP) albedo = eyes(albedo, local, moods.$[file], blur);
        if (face === SHEETS) albedo = d.vec3f(PAPER);
      } else if (face === FRONT) {
        albedo = art(kind, local, blur);
      } else if (face === EAR) {
        albedo = std.select(PAPER * 0.72, d.vec3f(0.12, 0.6, 0.36), kind === SHEET);
        if (kind === CODE) albedo = NIGHT * 2.4;
      } else if (face === BACK) {
        // The back shows the same picture, so a file reads whichever way it turns
        albedo = art(kind, local * d.vec2f(-1, 1), blur);
      } else if (face === EDGE && kind === CODE) {
        albedo = d.vec3f(NIGHT);
      }

      const eye = cameras.current.$.position;
      const n = std.normalize(normal);
      const lit = std.dot(n, SUN);
      const up = n.y * 0.5 + 0.5;
      // Paper lets some of a low sun through
      const sheer = std.select(d.f32(0.3), 0.1, holds);
      const sun = SUNLIGHT * (std.saturate(lit) * 0.85 + std.saturate(-lit) * sheer);
      const aired = albedo * (sun + std.mix(BOUNCE, SKYLIGHT, up) * 1.05);
      const screen = albedo * (1.25 + 0.05 * n.y);
      const color = std.mix(hazed(aired, world, eye), screen, moods.$[file].x);
      return d.vec4f(color, 1);
    },
  });

  const shadow = passes.drawing({
    ...parts,
    label: 'shadows of files',
    blend: FILTER,
    at: (vertexIndex, file) => {
      'use gpu';
      const card = cardAt(vertexIndex, file);
      if (order.$[file].scale >= 0.01) card.position = toShade(card.world);
      return card;
    },
    draw: (pass) => pass.draw(most, entries.length),
    pixelOf: () => {
      'use gpu';
      return d.vec4f(0.05, 0.05, 0.06, 1);
    },
  });

  return { drawing, shadow, moods };
}
