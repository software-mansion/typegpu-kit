import { passes, pipelines, quads, text, type Font, type Surface } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { PLANETS } from './planets.ts';

const COUNT = PLANETS.length;
/** Rows of the panel's rectangles after the tiles. */
const DIMMER = COUNT;
/** A tile's most width, its height and the gap between tiles, in points. */
const TILE = [108, 84, 8] as const;
const MARGIN = 14;
/** The dimmer's width and height in points. */
const SLIDER = [54, 196] as const;

const Panel = d.struct({
  /** Centre and size of each tile and the dimmer, in points from the top left. */
  rects: d.arrayOf(d.vec4f, COUNT + 1),
  /** How chosen each tile is, from 0 to 1. */
  chosen: d.arrayOf(d.vec4f, COUNT),
  /** The dimmer, from 0 to 1. */
  level: d.f32,
});

const Swatch = d.struct({ lit: d.vec4f, dark: d.vec4f });

/** Share of a pixel inside a signed distance in points. */
const cover = (distance: number) => {
  'use gpu';
  return std.saturate(0.5 - distance * passes.viewport.$.pixelRatio);
};

export type Part = { readonly kind: 'tile'; readonly index: number } | { readonly kind: 'dimmer' };

/** The bulb's app over the room: a tile for each planet, the dimmer and the lamp's name. */
export function createPanel(root: TgpuRoot, surface: Surface, font: Font) {
  const uniform = root.createUniform(Panel);
  const swatches = tgpu.const(
    d.arrayOf(Swatch, COUNT),
    PLANETS.map(({ swatch: [lit, dark] }) => ({
      lit: d.vec4f(lit[0]!, lit[1]!, lit[2]!, 1),
      dark: d.vec4f(dark[0]!, dark[1]!, dark[2]!, 1),
    })),
  );
  const state = {
    rects: Array.from({ length: COUNT + 1 }, () => d.vec4f()),
    chosen: Array.from({ length: COUNT }, () => d.vec4f()),
    level: 0,
  };

  const plates = passes.drawing({
    label: 'lamp app',
    ...quads.each({ capacity: COUNT + 1 }, (row) => {
      'use gpu';
      const rect = uniform.$.rects[row];
      const corner = quads.anchored(d.vec2f(), rect.zw);
      return quads.fringed(quads.moved(corner, d.vec2f(rect.x - rect.z / 2, rect.w / 2 - rect.y)));
    }),
    blend: pipelines.blend.over,
    pixelOf: ({ local, size, row }) => {
      'use gpu';
      const round = std.select(d.f32(20), size.x / 2, row === DIMMER);
      const edge = sdRoundedBox2d(local, size / 2, round);
      const shape = cover(edge);
      const border = cover(std.abs(edge + 0.5) - 0.5);
      if (row === DIMMER) {
        const height = (uniform.$.level - 0.5) * size.y;
        const full = std.smoothstep(0.7, -0.7, local.y - height);
        const warm = std.mix(d.vec3f(1, 0.55, 0.2), d.vec3f(1, 0.93, 0.8), uniform.$.level);
        let color = std.mix(d.vec4f(0.03, 0.03, 0.045, 0.62), d.vec4f(warm * 0.95, 0.95), full);
        // A sun over a horizon, for its height
        const q = local - d.vec2f(0, -size.y / 2 + 27);
        const ball = cover(std.length(q) - 5.5);
        const angle = std.atan2(q.y, q.x);
        const spoke =
          std.abs(std.fract(angle / (Math.PI / 4) + 0.5) - 0.5) * (Math.PI / 4) * std.length(q);
        const rays = cover(std.max(spoke - 1, std.abs(std.length(q) - 10.5) - 2));
        const ink = std.mix(d.vec4f(1, 0.95, 0.88, 1), d.vec4f(0.16, 0.09, 0.04, 1), full);
        color = std.mix(color, ink, std.max(ball, rays) * 0.85);
        color = std.mix(color, d.vec4f(1), border * 0.16);
        return d.vec4f(color.xyz * color.w, color.w) * shape;
      }
      const on = uniform.$.chosen[row].x;
      let color = std.mix(d.vec4f(0.03, 0.03, 0.045, 0.58), d.vec4f(0.95, 0.93, 0.9, 0.96), on);
      // The planet, its day side towards the upper left
      const q = local - d.vec2f(0, 12);
      const r = 17 + on * 2;
      const ball = cover(std.length(q) - r);
      const up = std.sqrt(std.max(1 - std.dot(q, q) / (r * r), 0));
      const sun = std.saturate(
        std.dot(d.vec3f(q / r, up), std.normalize(d.vec3f(-0.6, 0.6, 0.55))),
      );
      const bands = std.sin(q.y * 0.9 + std.sin(q.x * 0.35) * 1.4 + d.f32(row) * 2) * 0.12;
      const dusk = std.mix(
        swatches.$[row].dark.xyz,
        swatches.$[row].lit.xyz,
        std.saturate(sun * 1.3 + bands),
      );
      color = std.mix(color, d.vec4f(dusk * (0.25 + sun * 0.95), 1), ball);
      color = std.mix(color, d.vec4f(1), border * 0.14 * (1 - on));
      return d.vec4f(color.xyz * color.w, color.w) * shape;
    },
  });

  const names = text.create(root, font, { capacity: COUNT + 2, length: 40, place: text.screen });
  const [TITLE, STATUS] = [COUNT, COUNT + 1];
  let laid = '';
  let status = '';
  let title = '';

  /** Lays the app out again when the surface changes. */
  const fit = () => {
    const width = surface.width / (surface.pixelRatio ?? 1);
    const height = surface.height / (surface.pixelRatio ?? 1);
    const key = `${width}x${height}`;
    if (key === laid) return false;
    laid = key;
    status = '';
    const tile = Math.min(TILE[0], (width - MARGIN * 2 - TILE[2] * (COUNT - 1)) / COUNT);
    const all = tile * COUNT + TILE[2] * (COUNT - 1);
    const y = height - MARGIN - TILE[1] / 2;
    const em = tile < 80 ? 11 : 13;
    for (let i = 0; i < COUNT; i++) {
      const x = width / 2 - all / 2 + tile / 2 + i * (tile + TILE[2]);
      state.rects[i] = d.vec4f(x, y, tile, TILE[1]);
      names.write(i, PLANETS[i]!.name, { em, baseline: 'middle' });
      names.labels.patch({ [i]: { position: [x, y + 27, 0] } });
    }
    const slider = Math.min(SLIDER[1], height * 0.3, width * 0.42);
    const x = width - MARGIN - 8 - SLIDER[0] / 2;
    state.rects[DIMMER] = d.vec4f(x, height * (width < height ? 0.27 : 0.42), SLIDER[0], slider);
    names.labels.patch({
      [TITLE]: { position: [22, 14, 0], color: [1, 0.97, 0.93, 1] },
      [STATUS]: { position: [23, 60, 0], color: [1, 0.97, 0.93, 0.62] },
    });
    return true;
  };
  fit();
  /** Whether the tiles' inks and the uniform have been written since the last layout. */
  let inked = false;

  const chosen = new Float32Array(COUNT);
  chosen[0] = 1;
  return {
    plates,
    names: names.drawing,
    update(dt: number, planet: number, level: number, degrees: number) {
      if (fit()) inked = false;
      let settled = true;
      for (let i = 0; i < COUNT; i++) {
        const goal = i === planet ? 1 : 0;
        const gap = goal - chosen[i]!;
        if (gap === 0 && inked) continue;
        const now = Math.abs(gap) < 0.002 ? goal : chosen[i]! + gap * (1 - Math.exp(-dt * 16));
        chosen[i] = now;
        settled = false;
        state.chosen[i] = d.vec4f(now, 0, 0, 0);
        // Black or white at once, since grey vanishes on a tile half lit
        const ink = now > 0.5 ? 0.07 : 1;
        names.labels.patch({ [i]: { color: [ink, ink, ink, 0.95] } });
      }
      const shown = Math.min(Math.max(level, 0), 1);
      const same = inked && settled && Math.abs(shown - state.level) < 1e-4;
      inked = true;
      if (!same) {
        state.level = shown;
        uniform.write(state);
      }
      const turn = Math.round(Math.abs(degrees));
      const line = `Bedside lamp, sun ${turn} degree${turn === 1 ? '' : 's'} ${degrees < -0.5 ? 'down' : 'up'}`;
      if (line !== status) names.write(STATUS, line, { em: 14, align: 'left', baseline: 'top' });
      status = line;
      const { name } = PLANETS[planet]!;
      if (name !== title) names.write(TITLE, name, { em: 38, align: 'left', baseline: 'top' });
      title = name;
    },
    /** What is under a point given in shares of the surface. */
    at(x: number, y: number): Part | undefined {
      const px = (x * surface.width) / (surface.pixelRatio ?? 1);
      const py = (y * surface.height) / (surface.pixelRatio ?? 1);
      for (let i = 0; i <= COUNT; i++) {
        const { x: cx, y: cy, z: w, w: h } = state.rects[i]!;
        if (Math.abs(px - cx) > w / 2 + 4 || Math.abs(py - cy) > h / 2 + 4) continue;
        return i === DIMMER ? { kind: 'dimmer' } : { kind: 'tile', index: i };
      }
      return undefined;
    },
    /** The dimmer's level at a height given in shares of the surface. */
    levelAt(y: number) {
      const py = (y * surface.height) / (surface.pixelRatio ?? 1);
      const { y: cy, w: h } = state.rects[DIMMER]!;
      return 0.5 - (py - cy) / h;
    },
  };
}
