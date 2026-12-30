// The sheet as cotton: a shell with real thickness and doubled hems over the simulated points,
// woven, embroidered in red and navy, with a face of two dark eyes and its handle for a mouth

import { cameras, images, passes, shading } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import type { Cloth } from './cloth.ts';
import type { Look } from './face.ts';
import { DRAWN, FACE, HIGH, HOUSE, PAINT, SHEET, SIDE } from './layout.ts';
import { PATCH, type createEmbroidery } from './stitches.ts';

const { columns: COLUMNS, rows: ROWS } = DRAWN;
const DRAWN_POINTS = COLUMNS * ROWS;
/** Half the cloth's thickness, and how much thicker the turned hem is, over what width. */
const THIN = 0.012;
const HEM = { extra: 0.02, wide: 0.17 };
/** Points round the edge of the grid, whose quads close the shell. */
const RIM = 2 * (COLUMNS - 1) + 2 * (ROWS - 1);
const QUADS = (COLUMNS - 1) * (ROWS - 1);
const INDICES = (QUADS * 2 + RIM) * 6;

/** An eyelet's half width and half height, and the handle's half length and half thickness. */
const EYE = d.vec2f(0.125, 0.185);
const MOUTH = d.vec2f(0.4, 0.062);
/** Lamplight through cotton. */
const LAMP = d.vec3f(1.2, 0.52, 0.07);
/** Threads of the weave, and of the satin stitch, per unit. */
const WEAVE = 30;
const SATIN = 34;

export const Face = d.struct({
  /** How far each eye is open. */
  open: d.vec2f,
  gaze: d.vec2f,
  glee: d.f32,
  smile: d.f32,
  gasp: d.f32,
  /** How full the body is, which keeps light from inside the sheet. */
  full: d.f32,
  /** How brightly each of the house's windows shines through. */
  lamps: d.vec2f,
});

const drawnMaterialOf = (index: number) => {
  'use gpu';
  const across = d.f32(index % COLUMNS) * (SHEET.gap / 2) - SIDE;
  return d.vec2f(across, d.f32(std.intdiv(index, COLUMNS)) * (SHEET.gap / 2) + SHEET.low);
};

const Vertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  /** Material coordinates, how deep in a fold it lies, and 1 on the outside or -1 inside. */
  cloth: d.vec4f,
});

/** Lists the shell's triangles: the outside, the inside facing the other way, and the rim. */
function shell() {
  const list = new Uint32Array(INDICES);
  let n = 0;
  const quad = (a: number, b: number, c: number, e: number) => {
    list.set([a, b, c, a, c, e], n);
    n += 6;
  };
  for (let row = 0; row < ROWS - 1; row++) {
    for (let column = 0; column < COLUMNS - 1; column++) {
      const i = row * COLUMNS + column;
      quad(i, i + 1, i + COLUMNS + 1, i + COLUMNS);
      quad(
        DRAWN_POINTS + i,
        DRAWN_POINTS + i + COLUMNS,
        DRAWN_POINTS + i + COLUMNS + 1,
        DRAWN_POINTS + i + 1,
      );
    }
  }
  const rim = (a: number, b: number) => quad(a, DRAWN_POINTS + a, DRAWN_POINTS + b, b);
  const last = (ROWS - 1) * COLUMNS;
  for (let c = 0; c < COLUMNS - 1; c++) {
    rim(c, c + 1);
    rim(last + c + 1, last + c);
  }
  for (let r = 0; r < ROWS - 1; r++) {
    rim((r + 1) * COLUMNS, r * COLUMNS);
    rim(r * COLUMNS + COLUMNS - 1, (r + 1) * COLUMNS + COLUMNS - 1);
  }
  return list;
}

/** Material distance to the nearest hem. */
const fromHem = (m: d.v2f) => {
  'use gpu';
  return std.min(SIDE - std.abs(m.x), m.y - SHEET.low, HIGH - m.y);
};

export interface LinenOptions {
  readonly cloth: Cloth;
  readonly embroidery: ReturnType<typeof createEmbroidery>;
}

/** Draws the sheet in any pass, with dark eyes where they are open. */
export function createLinen(root: TgpuRoot, { cloth, embroidery }: LinenOptions) {
  const points = cloth.position.as('readonly');
  const normals = cloth.normal.as('readonly');
  const indices = root.createBuffer(d.arrayOf(d.u32, INDICES)).$usage('index');
  indices.write(shell().buffer as ArrayBuffer);
  const face = root.createUniform(Face);
  const smooth = images.sampler(root, { wrap: 'clamp-to-edge' });

  /**
   * Distance to the edge of an eye from its middle, negative inside: an ellipse whose lid
   * closes from above, and whose lower edge rises in glee.
   */
  const edgeOf = (p: d.v2f, open: number) => {
    'use gpu';
    const size = d.vec2f(EYE.x * (1 + face.$.gasp * 0.15), EYE.y * std.max(open, 0.02));
    const round = std.length(p / size);
    const oval = (round * (round - 1)) / std.max(std.length(p / (size * size)), 1e-3);
    // A grin pushes a round cheek up from below
    const cheek = 0.24 - std.length(p - d.vec2f(0, -0.24 - EYE.y + face.$.glee * 0.2));
    return std.max(oval, cheek);
  };

  const eyeAt = (m: d.v2f) => {
    'use gpu';
    const side = std.select(d.f32(-1), d.f32(1), m.x > 0);
    const open = std.select(face.$.open.x, face.$.open.y, m.x > 0);
    const middle = d.vec2f(side * FACE.apart, FACE.eyes) + face.$.gaze * d.vec2f(0.1, 0.09);
    return d.vec3f(m - middle, open);
  };

  const cut = (m: d.v2f) => {
    'use gpu';
    const eye = eyeAt(m);
    if (eye.z < 0.08) return d.f32(1);
    return edgeOf(eye.xy, eye.z);
  };

  /** Height of the embroidery's thread at a material place, and in y 1 where it is dark. */
  const threadAt = (m: d.v2f, pixel: number) => {
    'use gpu';
    const uv = d.vec2f((m.x + SIDE) / (SIDE * 2), (PATCH.high - m.y) / (PATCH.high - PATCH.low));
    const letters = std.textureSampleLevel(embroidery.thread.$, smooth.$, uv, 0).x;
    const inside = std.step(PATCH.low, m.y) * std.step(m.y, PATCH.high);
    const words = std.saturate((letters - 0.5) / std.max(std.fwidth(letters), 0.05) + 0.3) * inside;
    let height = d.f32(0);

    // The handle, which bends into a smile and rounds into an o
    const mouth = m - d.vec2f(0, FACE.mouth) - d.vec2f(face.$.gaze.x * 0.05, 0);
    const half = std.mix(MOUTH, d.vec2f(0.14, 0.18), face.$.gasp);
    const bend = face.$.smile * (mouth.x * mouth.x * 1.5 - 0.09);
    const bar = d.vec2f(std.max(std.abs(mouth.x) - half.x + half.y, 0), mouth.y - bend);
    const lip = half.y - std.length(bar);
    height = std.max(height, std.saturate(lip / 0.045));
    const throat = std.saturate((lip - 0.06) / 0.02) * std.saturate(face.$.gasp * 3 - 2);

    // A button stitch round each eyelet, or the slit's own stitch while it is shut
    let round = d.f32(0);
    const eye = eyeAt(m);
    if (eye.z >= 0.08) {
      round = std.saturate((0.036 - edgeOf(eye.xy, eye.z)) / 0.02);
    } else {
      const lash = d.vec2f(std.max(std.abs(eye.x) - 0.1, 0), eye.y + 0.05 - eye.x * eye.x * 5);
      round = std.saturate((0.036 - std.length(lash)) / 0.022);
    }

    // Two running stitches along the hem, dashed
    const hem = fromHem(m);
    const run = std.select(m.x, m.y, SIDE - std.abs(m.x) < hem + 1e-4);
    const dash = std.smoothstep(0.2, 0.3, std.abs(std.fract(run / 0.15) - 0.5));
    const line = std.saturate((0.014 - std.abs(hem - 0.24)) / std.max(pixel, 0.008));
    height = std.max(height, line * dash * 0.8);

    // Lines between the menu's rows
    for (const y of tgpu.unroll([-0.69, -1.35, -2])) {
      const rule = std.saturate((0.011 - std.abs(m.y - y)) / std.max(pixel, 0.008));
      const gap = std.smoothstep(0.2, 0.3, std.abs(std.fract(m.x / 0.13) - 0.5));
      height = std.max(height, rule * gap * 0.55 * std.step(std.abs(m.x), 1.9));
    }
    const dark = std.max(round, words);
    return d.vec2f(std.max(height, dark), std.max(std.step(height, dark), throat));
  };

  /** Cotton in the sun and under the sky. */
  const cotton = (vertex: d.Infer<typeof Vertex>, front: number) => {
    'use gpu';
    const m = vertex.cloth.xy;
    const width = std.length(std.fwidth(m));
    const eye = cameras.towards(cameras.current.$, vertex.world);
    let n = std.normalize(vertex.normal);
    const sewn = threadAt(m, width);
    const stitch = sewn.x;

    // The weave and the satin stitch tilt the normal where a pixel can show them
    const right = std.normalize(std.cross(d.vec3f(0, 1, 0.01), n));
    const up = std.cross(n, right);
    const weave = std.sin(m * (WEAVE * Math.PI * 2)) * std.saturate(1.5 - width * WEAVE * 4);
    n = std.normalize(n + (right * weave.x + up * weave.y) * 0.1);
    const lay = (m.x * 0.5 + m.y) * SATIN;
    const satin =
      std.cos(lay * Math.PI * 2) *
      std.saturate(1.2 - width * SATIN * 1.6) *
      std.saturate(stitch * 2);
    n = std.normalize(n + (up - right * 0.5) * (satin * 0.4));

    const env = shading.settings();
    const sun = shading.towardsSun();
    const lit = std.dot(n, sun);
    // Off the cloth by its own thickness, so that its curve casts no shadow on itself
    const smoothed = std.normalize(vertex.normal);
    const share = shading.sunShare(shading.pointAt(vertex.world + smoothed * 0.03, smoothed));
    let open = d.f32(1);
    if (shading.occlusion.$ !== null) open = shading.occlusion.$(vertex.world);
    // Folds a few threads deep, finer than the occlusion sees
    const crease = std.saturate(1 - std.max(vertex.cloth.z, 0) * 2.6) * open;

    const thread = std.smoothstep(0.1, 0.5, stitch);
    let color = std.mix(
      PAINT.cotton,
      std.mix(PAINT.thread, PAINT.ink, sewn.y) * (0.8 + 0.35 * stitch),
      thread,
    );
    // A hem folded double is a little denser
    color *= 1 - 0.05 * std.smoothstep(HEM.wide + 0.012, HEM.wide, fromHem(m));

    const wrapped = std.saturate((lit + 0.18) / 1.18);
    const direct = wrapped * share * std.smoothstep(-0.18, 0.12, lit);
    // Light through one layer: the point just above it must be in the sun
    const above = shading.pointAt(vertex.world + sun * 0.22, sun);
    const through = std.saturate(0.35 - lit) * shading.sunShare(above) * 0.55;
    const sky = std.mix(env.skyBottom, env.skyTop, n.y * 0.5 + 0.5) * env.skyIntensity;
    const rim = (1 - std.saturate(std.dot(n, eye))) ** 3;

    const sunlight = env.sunColor * env.sunIntensity;
    let light = sunlight * direct * std.mix(0.75, 1, crease);
    light += sunlight * d.vec3f(1, 0.82, 0.66) * (through * (1 - thread) * 0.6);
    // The house's lit windows show through what lies over them
    const house = d.vec3f(HOUSE.x, cloth.place.$.ground + HOUSE.pane.y, HOUSE.z + HOUSE.walls[1]);
    const pane = vertex.world - house;
    const spot = std.abs(d.vec2f(std.abs(pane.x) - HOUSE.pane.x, pane.y));
    const beside = std.length(std.max(spot - d.vec2f(0.17, 0.2), d.vec2f()));
    const bars = std.smoothstep(0.018, 0.036, std.min(spot.x, spot.y));
    const glow =
      std.smoothstep(0.045, 0, beside) * std.mix(0.45, 1, bars) +
      std.smoothstep(0.5, 0.02, beside) * 0.36;
    const lamp =
      std.min(glow, 1) *
      std.smoothstep(1.1, 0.75, pane.z) *
      std.select(face.$.lamps.x, face.$.lamps.y, pane.x > 0);
    // Light that bounces between folds keeps their depths warm
    const bounce = std.mix(d.vec3f(1.0, 0.86, 0.8), d.vec3f(1), crease);
    light += sky * bounce * (std.mix(0.24, 1, crease) + rim * 0.5 * crease);

    // Inside a full sheet the light fades from the hem up
    const inside = std.saturate(-front) * std.saturate(face.$.full * 1.5);
    const shade = std.mix(d.vec3f(0.55, 0.47, 0.54), d.vec3f(1), std.exp(-fromHem(m)));
    const linen = std.mix(
      color * light * std.mix(d.vec3f(1), shade, inside),
      LAMP * std.mix(0.7, 1.1, crease * wrapped),
      std.saturate(lamp * (0.9 - thread * 0.5)),
    );
    // The eyes are ink, a little lighter above, like eyelets with the dark behind them
    const edge = cut(m);
    const dark = PAINT.ink * (0.12 + 0.5 * std.saturate(-edge * 2) * std.saturate(n.y));
    return std.mix(linen, dark, std.saturate(0.5 - edge / std.max(width, 1e-4)));
  };

  const drawing = passes.drawing({
    label: 'bed sheet',
    indices,
    Vertex,
    draw: (pass) => pass.drawIndexed(INDICES),
    at: (vertexIndex) => {
      'use gpu';
      const i = vertexIndex % DRAWN_POINTS;
      const side = std.select(d.f32(1), d.f32(-1), vertexIndex >= DRAWN_POINTS);
      const m = drawnMaterialOf(i);
      const n = normals.$[i];
      const thick = THIN + HEM.extra * std.smoothstep(HEM.wide, HEM.wide - 0.05, fromHem(m));
      const world = points.$[i].xyz + n.xyz * (side * thick);
      return Vertex({
        position: cameras.toClip(world),
        world,
        normal: n.xyz * side,
        cloth: d.vec4f(m, n.w * side, side),
      });
    },
    pixelOf: (vertex) => {
      'use gpu';
      return d.vec4f(cotton(vertex, vertex.cloth.w), 1);
    },
  });

  return {
    drawing,
    /** Shows a face, under a body `full` from 0 to 1, and windows as bright as `lamps`. */
    write(look: Look, full: number, lamps: [number, number]) {
      face.write({
        open: [look.left, look.right],
        gaze: look.gaze,
        glee: look.glee,
        smile: look.smile,
        gasp: look.gasp,
        full,
        lamps,
      });
    },
  };
}
