// 2D: pictures as rounded cards you can pan over, with shadows, captions and a panel (sprites, UI, layers).
import { sdRoundedBox2d } from '@typegpu/sdf';
import {
  cameras,
  images,
  passes,
  pipelines,
  quads,
  sdf,
  table,
  text,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';

export interface Options {
  /** Pictures of one size, such as `images.decode` returns. */
  readonly pictures: readonly images.Picture[];
  /** What to write under each. */
  readonly captions: readonly string[];
  /** `text.read(json, atlas)` of the kit's font, or `text.bake(…)` of one the page has. */
  readonly font: text.Baked;
}

const CARD = d.vec2f(3.2, 2);
const ACROSS = 3;
/** How far a shadow fades to either side of its card's edge. */
const SOFT = 0.3;

const Card = table.define('Card', {
  host: { position: d.vec3f, turn: d.f32, layer: d.u32 },
});

export async function createScene(root: TgpuRoot, surface: Surface, options: Options) {
  const { pictures, captions } = options;
  // World units across a flat view, so the cards keep their layout on any screen
  const view = cameras.flat(root, { size: surface, height: 9 });
  // Drawn straight to the surface, so the colours stay encoded as they are
  const album = images.array(root, pictures, { color: 'linear' });
  const layers = album.createView(d.texture2dArray(d.f32));
  const smooth = images.sampler(root, { wrap: 'clamp-to-edge' });
  const cards = table.create(root, Card, { capacity: pictures.length });
  const { position, turn, layer } = cards.gpu;

  /** The card of a row, which its picture, shadow and caption all lie on. */
  const cardOf = (row: number) => {
    'use gpu';
    return quads.turned(quads.facing(position(row), CARD), turn(row));
  };

  const shadows = passes.drawing({
    label: 'shadows',
    ...quads.each(cards.live(), (row) => {
      'use gpu';
      const quad = quads.moved(cardOf(row), d.vec2f(0, -0.12));
      quad.reach = d.vec2f(SOFT);
      return quad;
    }),
    blend: pipelines.blend.over,
    pixelOf: ({ local, size }) => {
      'use gpu';
      const away = std.length(std.max(std.abs(local) - size * 0.5 + SOFT, d.vec2f()));
      return d.vec4f(0, 0, 0, 0.6 * std.smoothstep(2 * SOFT, 0, away));
    },
  });

  const pictured = passes.drawing({
    label: 'pictures',
    ...quads.each(cards.live(), (row) => {
      'use gpu';
      return quads.fringed(cardOf(row));
    }),
    blend: pipelines.blend.over,
    pixelOf: ({ local, size, row }) => {
      'use gpu';
      const picture = std.textureSample(layers.$, smooth.$, quads.uvOf(local, size), layer(row));
      return picture * sdf.fill(sdRoundedBox2d(local, size / 2, 0.16));
    },
  });

  const font = text.font(root, options.font);
  const captioned = text.create(root, font, {
    capacity: pictures.length,
    length: 64,
    // On the card, so it turns with it
    place: (_position, offset, glyph) => {
      'use gpu';
      return quads.toClip(cardOf(glyph.label), offset - d.vec2f(0, CARD.y / 2 + 0.2));
    },
  });
  pictures.forEach((_, i) => {
    const x = ((i % ACROSS) - (ACROSS - 1) / 2) * (CARD.x + 0.5);
    const y = (Math.floor(i / ACROSS) - 0.5) * -(CARD.y + 1.1) + 0.5;
    const id = cards.add({ position: [x, y, 0], turn: Math.sin(i * 5) * 0.05, layer: i });
    captioned.write(cards.slotOf(id), captions[i], { em: 0.24, baseline: 'top', wrap: CARD.x });
  });

  // On the screen, in points: a panel as wide as its title, in the top left corner at any size
  const panelSize = root.createUniform(d.vec2f);
  const panelOf = () => {
    'use gpu';
    return quads.moved(quads.anchored(d.vec2f(), panelSize.$), d.vec2f(14, -14));
  };
  const title = text.create(root, font, {
    capacity: 1,
    length: 32,
    place: (_position, offset) => {
      'use gpu';
      return quads.toClip(panelOf(), offset);
    },
  });
  const { width } = title.write(0, 'Album', { em: 18 });
  panelSize.write(d.vec2f(width + 28, 36));
  const panel = passes.drawing({
    label: 'panel',
    ...quads.each({ capacity: 1 }, () => {
      'use gpu';
      return quads.fringed(panelOf());
    }),
    blend: pipelines.blend.over,
    pixelOf: ({ local, size }) => {
      'use gpu';
      const edge = sdRoundedBox2d(local, size / 2, 18);
      const border = sdf.stroke(edge, 1);
      const color = std.mix(d.vec3f(0.1, 0.12, 0.17), d.vec3f(0.55, 0.7, 0.95), border);
      return d.vec4f(color, 1) * sdf.fill(edge);
    },
  });

  const canvas = passes.create(root, {
    color: surface,
    camera: view,
    clearColor: [0.2, 0.23, 0.29, 1],
  });
  // Layers are the order you add them in
  canvas.add(shadows, pictured, captioned.drawing, panel, title.drawing);
  await pipelines.compile([canvas]);

  return {
    view,
    frame(frame: Frame) {
      view.update(frame.dt);
      canvas.record(frame);
    },
    destroy() {
      for (const made of [canvas, title, captioned, cards, font, album]) made.destroy();
    },
  };
}
