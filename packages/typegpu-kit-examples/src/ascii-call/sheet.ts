// The sheet of tiles: every panel, and on it the glyphs it was matched, which fly out of a mouth
// to form a body and are blown away by a roar

import { passes, pipelines, type Font } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuMutable, type TgpuReadonly, type TgpuUniform } from 'typegpu';
import { ACROSS, DOWN, Glyph } from './alphabet.ts';
import { onPage, onTile, type Page } from './page.ts';
import { FINE, STAGE, type createStage, type Sampler } from './stage.ts';
import { spotOf, tileOf, type Cell, type Tiles } from './tiles.ts';

/** How long a letter takes to fly from the mouth to its place, in tile heights of reach. */
const FLIGHT = 0.42;
/** How large letters are as they leave the mouth, against their cells. */
const SHOUT = 2.2;
/** The weight of the darkest and the brightest glyph, as an offset of its edge in em / 40. */
const WEIGHTS = d.vec2f(-0.055, 0.1);
/** A tile's corner radius and the highlight's width, in points. */
const RADIUS = 14;
const RING = 4;
const SIZE = d.vec2f(...STAGE);

const Mark = d.struct({
  position: d.vec4f,
  /** In the atlas, or in pixels from the panel's middle. */
  uv: d.vec2f,
  /** In pixels from the tile's top left, for its edge to clip. */
  at: d.vec2f,
  color: d.vec4f,
  /** The offset of the glyph's edge, and how free of its tile it is. */
  weight: d.f32,
  free: d.f32,
  tile: d.u32,
  panel: d.u32,
});

export function createSheet(options: {
  readonly tiles: TgpuUniform<typeof Tiles>;
  readonly cells: TgpuMutable<d.WgslArray<typeof Cell>>;
  readonly glyphs: TgpuReadonly<d.WgslArray<typeof Glyph>>;
  readonly font: Font;
  readonly page: TgpuUniform<typeof Page>;
  readonly sampler: Sampler;
  /** The picture the glyphs are matched to. */
  readonly stage: ReturnType<typeof createStage>;
  readonly count: () => number;
}) {
  const { tiles, glyphs, font, page, sampler, stage, count } = options;
  const cells = options.cells.buffer.as('readonly');
  const atlas = font.atlas.createView(d.texture2d(d.f32));
  const atlasSize = d.vec2f(font.data.atlas.width, font.data.atlas.height);
  const range = font.data.atlas.distanceRange;
  const tileAt = tileOf(tiles);
  const clip = onPage(page);
  const behind = onTile(page);

  return passes.drawing({
    label: 'sheet',
    Vertex: Mark,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const which = tileAt(instanceIndex);
      const tile = tiles.$[which];
      const corner = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1));
      const size = tile.rect.zw;
      if (instanceIndex === tile.first) {
        const margin = RING * 2.5 * page.$.scale;
        const at = corner * (size + margin * 2) - margin;
        const out = tile.lift + std.dot(at - size / 2, tile.slope);
        return Mark({
          position: clip(d.vec3f(tile.rect.xy + at, out)),
          uv: at - size / 2,
          at,
          color: d.vec4f(tile.paper),
          weight: 0,
          free: 0,
          tile: which,
          panel: 1,
        });
      }

      const index = instanceIndex - tile.first - 1;
      const spot = spotOf(tile, index);
      const cell = cells.$[instanceIndex];
      const glyph = glyphs.$[cell.glyph];
      const middle = (spot.corner + spot.size / 2) * tile.cell;
      // A beak and eyes are there before any word leaves it
      const ink = std.unpack4x8unorm(cell.ink);
      const away = (std.distance(middle, tile.mouth) / size.y) * std.step(ink.w, 0.25);
      randf.seed2(d.vec2f(d.f32(index), d.f32(which) + 3));
      const chance = randf.sample();
      const other = randf.sample();

      // How far along its way from the mouth it is, a little ragged at the front
      const age = std.select(d.f32(1), (tile.formed - away - chance * 0.09) / FLIGHT, away > 0);
      if (cell.glyph === 0 || age <= 0 || middle.x < tile.bare * size.x) {
        return Mark({
          position: d.vec4f(2, 2, 0, 1),
          uv: d.vec2f(),
          at: d.vec2f(),
          color: d.vec4f(),
          weight: 0,
          free: 0,
          tile: which,
          panel: 0,
        });
      }
      const landed = 1 - (1 - std.saturate(age)) ** 3;
      const fresh = std.exp(-std.max(tile.reach - away, 0) * 9) * std.step(away, tile.reach);
      const flying = 1 - landed;

      const from = tile.mouth;
      const way = middle - from;
      const arc = d.vec2f(way.y, -way.x) * (chance - 0.5) * 0.9 * flying * landed;
      let center = from + way * landed + arc;
      let grown = std.mix(1, SHOUT, flying * flying) * std.saturate(age * 6);
      grown *= 1 + 0.5 * fresh * tile.loud;
      let out = cell.height * page.$.relief * size.y + flying * landed * size.y * 0.5;
      let turn = (other - 0.5) * 2.5 * flying * landed;
      let alpha = d.f32(1);
      let free = d.f32(0);

      // A blast takes the nearest letters first and tumbles them off the page
      // Eyes stay behind, to see who that was
      const left = tile.blown >= 0 && std.abs(ink.w - 0.5) <= 0.2;
      if (tile.blown >= 0 && !left) {
        const apart = tile.rect.xy + middle - tile.blast;
        const far = std.length(apart);
        const t = std.max(tile.blown - (far / page.$.size.x) * 0.35 - other * 0.12, 0);
        const push = std.normalize(apart + d.vec2f(chance - 0.5, other - 0.7) * far * 0.8);
        const speed = page.$.size.x * (0.9 + 1.6 * chance);
        center += push * speed * t * (0.25 + 1.6 * t);
        out += t * size.y * (other * 1.6);
        turn += (other - 0.5) * 16 * t;
        grown *= 1 + t * 2.2 * chance;
        alpha = std.saturate(1.6 - t * 1.5);
        free = std.step(0.0001, t);
      }

      const box = glyph.box;
      const local =
        (std.mix(box.xy, box.zw, corner) * tile.cell.y - tile.cell / 2) * grown * spot.size;
      const c = std.cos(turn);
      const s = std.sin(turn);
      const at = center + d.vec2f(local.x * c - local.y * s, local.x * s + local.y * c);
      const flat = tile.lift + std.dot(at - size / 2, tile.slope);
      const strong = std.saturate(cell.tone * 1.15 + 0.12 + 0.5 * fresh * tile.loud);
      const color = std.mix(
        tile.paper.rgb,
        ink.rgb,
        std.select(std.mix(0.5, 1, std.smoothstep(0.05, 0.7, strong)), d.f32(1), left),
      );
      return Mark({
        position: clip(d.vec3f(tile.rect.xy + at, flat + out)),
        uv: std.mix(glyph.uv.xy, glyph.uv.zw, corner),
        at: behind(d.vec3f(tile.rect.xy + at, flat + out), flat) - tile.rect.xy,
        color: d.vec4f(color, alpha),
        weight: std.mix(WEIGHTS.x, WEIGHTS.y, strong),
        free,
        tile: which,
        panel: 0,
      });
    },
    pixelOf: ({ uv, at, color, weight, free, tile, panel }) => {
      'use gpu';
      const its = tiles.$[tile];
      const half = its.rect.zw / 2;
      const radius = std.min(RADIUS * page.$.scale, std.min(half.x, half.y));
      const edge = sdRoundedBox2d(at - half, half, radius);
      const soft = std.max(std.fwidth(edge), 0.001);
      const inside = std.saturate(0.5 - edge / soft);
      const texel = std.textureSampleLevel(atlas.$, sampler.$, uv, 0);
      const step = std.fwidth(uv) * atlasSize;
      if (panel === 1) {
        // The highlight round whoever has the floor
        const ring = std.abs(edge - RING * 1.5 * page.$.scale) - (RING / 2) * page.$.scale;
        const lit = std.saturate(0.5 - ring / soft) * its.ring.w;
        // Where glyphs give way, the picture itself; on a bad connection, blocks of it under them
        const cell = std.select(std.floor(at / its.cell) + 0.5, at / its.cell, its.blocks <= 0);
        const spot = (its.stage + cell * d.vec2f(ACROSS, DOWN) * FINE) / SIZE;
        // The picture is as coarse as its cells, so its steps are softened
        let tone = d.f32(0);
        let ink = d.vec3f();
        for (let i = d.u32(0); i < 4; i++) {
          const beside = spot + (d.vec2f(d.f32(i & 1), d.f32(i >>> 1)) - 0.5) / SIZE;
          tone += std.textureSampleLevel(stage.form.$, sampler.$, beside, 0).x / 4;
          ink += std.textureSampleLevel(stage.ink.$, sampler.$, beside, 0).rgb / 4;
        }
        const edgeAt = its.bare * its.rect.z;
        const bare = std.select(its.blocks * 0.5, d.f32(1), at.x < edgeAt);
        const wipe =
          std.step(std.abs(at.x - edgeAt), 1.5 * page.$.scale) * std.step(0.001, its.bare);
        const ground = std.mix(std.mix(color.rgb, ink, tone * bare), d.vec3f(1), wipe);
        return d.vec4f(ground, 1) * inside + d.vec4f(its.ring.rgb, 1) * lit * (1 - inside);
      }
      const sharp = std.max(std.min(texel.x, texel.y), std.min(std.max(texel.x, texel.y), texel.z));
      // Texels a pixel covers, the glyph being condensed across
      const perPixel = std.max((step.x + step.y) / 2, 0.0001);
      const cover = std.saturate(((sharp - 0.5 + weight) * range) / perPixel + 0.5);
      return d.vec4f(color.rgb, 1) * cover * color.w * std.max(inside, free);
    },
    interpolate: { color: 'flat', weight: 'flat', free: 'flat' },
    primitive: { topology: 'triangle-strip' },
    blend: pipelines.blend.over,
    draw: (pass) => pass.draw(4, count()),
  });
}
