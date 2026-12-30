import { srgbToLinear } from '@typegpu/color';
import { passes, pipelines, text, type Font, type Frame, type Surface } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';

/** Height of the menu bar in points, on a screen `TALL` points high. */
const BAR = 30;
const TALL = 800;
const WIDE = 900;
const WORDS = ['Loft', 'File', 'Edit', 'View', 'Go'] as const;
const BIN_NAME = 6;
const CLOCK = 5;

const Screen = d.struct({
  size: d.vec2f,
  /** Pixels per point of the menu bar. */
  scale: d.f32,
  /** How far the shown cursor is pressed, and how much of it shows. */
  pressed: d.f32,
  cursor: d.vec2f,
  shown: d.f32,
});

const cover = (distance: number, blur: number) => {
  'use gpu';
  return std.saturate(0.5 - distance / blur);
};

/** Signed distance to the arrow of a cursor whose tip is at the origin, y down. */
const arrow = (p: d.v2f) => {
  'use gpu';
  // The wedge between its two long edges, notched at the back, and its tail
  const left = -p.x;
  const right = (p.x - p.y) * Math.SQRT1_2;
  const back = p.y * 0.924 + p.x * 0.383 - 16.4;
  const wedge = std.max(std.max(left, right), back);
  const q = p - d.vec2f(6.6, 17);
  const tail = sdRoundedBox2d(
    d.vec2f(q.x * 0.924 - q.y * 0.383, q.x * 0.383 + q.y * 0.924),
    d.vec2f(1.9, 5.2),
    0.6,
  );
  return std.min(wedge, tail);
};

/** What the desktop draws over its wallpaper: the menu bar, the bin's name and a cursor. */
export function createOverlay(root: TgpuRoot, font: Font, surface: Surface) {
  const screen = root.createUniform(Screen);
  const pass = passes.create(root, { color: surface, label: 'desktop' });
  const over = {
    blend: pipelines.blend.over,
    depthStencil: undefined,
  } as const;

  const bar = passes.drawing({
    ...passes.fullScreen,
    label: 'menu bar',
    blend: over.blend,
    pixelOf: ({ position }) => {
      'use gpu';
      const y = position.y / screen.$.scale;
      const share = cover(y - BAR, 1 / screen.$.scale);
      const line = cover(std.abs(y - BAR) - 0.4, 1 / screen.$.scale);
      const alpha = share * 0.62;
      return d.vec4f(d.vec3f(1, 0.965, 0.91) * alpha * (1 - line * 0.25), alpha);
    },
  });
  const cursor = passes.drawing({
    ...passes.fullScreen,
    label: 'cursor',
    blend: over.blend,
    pixelOf: ({ position }) => {
      'use gpu';
      const size = screen.$.scale * 1.45 * (1 - 0.14 * screen.$.pressed);
      const p = (position.xy - screen.$.cursor) / size;
      const shape = arrow(p);
      const soft = 1 / size;
      const shadow = std.smoothstep(5, -2, arrow(p - d.vec2f(1, 2.5))) * 0.4;
      const rim = cover(shape - 1.3, soft);
      const fill = cover(shape, soft);
      const alpha = std.max(rim, shadow * (1 - rim)) * screen.$.shown;
      return d.vec4f(
        d.vec3f(1) * (rim - fill) * screen.$.shown +
          d.vec3f(0.02, 0.02, 0.03) * fill * screen.$.shown,
        alpha,
      );
    },
  });

  const words = text.create(root, font, {
    capacity: WORDS.length + 2,
    length: 10,
    place: text.screen,
    label: 'menu words',
    shade: (fragment) => {
      'use gpu';
      const ink = std.saturate(fragment.distance + 0.5) * fragment.color.w;
      if (fragment.label !== BIN_NAME) return d.vec4f(fragment.color.xyz * ink, ink);
      const halo =
        std.smoothstep(-0.8, 0.3, fragment.round / std.max(fragment.reach, 1)) *
        0.5 *
        fragment.color.w;
      return d.vec4f(fragment.color.xyz * ink, std.max(ink, halo));
    },
  });
  pass.add(bar, words.drawing, cursor);

  const INK = d.vec4f(srgbToLinear(d.vec3f(0.17, 0.15, 0.17)), 1);
  let width = 0;
  let height = 0;
  let scale = 1;
  const state = { size: d.vec2f(), scale: 1, pressed: 0, cursor: d.vec2f(), shown: 0 };

  const layOut = () => {
    width = surface.width;
    height = surface.height;
    scale = Math.max(Math.min(height / TALL, width / WIDE), 0.42 * surface.pixelRatio);
    state.size = d.vec2f(width, height);
    state.scale = scale;
    const points = scale / surface.pixelRatio;
    let x = 18;
    for (const [k, word] of WORDS.entries()) {
      const set = words.write(k, word, {
        em: 14.5 * points,
        align: 'left',
        tracking: k ? 0 : 0.01,
      });
      words.labels.patch({ [k]: { position: [x * scale, (BAR / 2) * scale, 0], color: INK } });
      x += set.width / points + 22;
    }
    words.write(CLOCK, 'Wed 18:42', { em: 14.5 * points, align: 'right' });
    words.labels.patch({
      [CLOCK]: { position: [width - 18 * scale, (BAR / 2) * scale, 0], color: INK },
    });
    words.write(BIN_NAME, 'Bin', { em: 17 * points });
  };

  return {
    pass,
    initAsync: pass.initAsync,
    /** Puts the cursor at a point of the surface, 0 to 1, or hides it, and names the bin. */
    update(
      pointer: { x: number; y: number; pressed: number; shown: number },
      bin: ArrayLike<number>,
      named: number,
    ) {
      if (width !== surface.width || height !== surface.height) layOut();
      state.cursor = d.vec2f(pointer.x * width, pointer.y * height);
      state.pressed = pointer.pressed;
      state.shown = pointer.shown;
      screen.write(state);
      words.labels.patch({
        [BIN_NAME]: {
          position: [bin[0]! * width, bin[1]! * height + 12 * scale, 0],
          color: d.vec4f(1, 1, 1, named),
        },
      });
    },
    record(frame: Frame) {
      pass.record(frame, { clear: false });
    },
  };
}
