import { srgbToLinear } from '@typegpu/color';
import { passes, pipelines, text, type Font, type Frame, type Surface } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRenderCommands, type TgpuRoot } from 'typegpu';

/** Height of the menu bar in points, on a screen `TALL` points high. */
const BAR = 30;
const TALL = 800;
const WIDE = 560;
const WORDS = ['Loft', 'File', 'Edit', 'View', 'Go'] as const;
const BIN_NAME = 6;
const CLOCK = 5;
const NOTE = 7;
const DETAIL = 8;
/** A note's height, its margin from the menu bar and the right edge, and the seconds it stays. */
const NOTE_TALL = 74;
const MARGIN = 16;
const STAYS = 3.4;
const SHOWING = 0.14;

const Screen = d.struct({
  size: d.vec2f,
  /** Pixels per point of the menu bar. */
  scale: d.f32,
  /** How far the shown cursor is pressed, and how much of it shows. */
  pressed: d.f32,
  cursor: d.vec2f,
  shown: d.f32,
  /** Middle of the note in pixels, half its width in points, and how much of it shows. */
  note: d.vec4f,
});

const Spot = d.struct({ position: d.vec4f });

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

/** Corner `index` of a strip over the rectangle `low` to `high`, in pixels of a picture of `size`. */
const boxed = (index: number, size: d.v2f, low: d.v2f, high: d.v2f) => {
  'use gpu';
  const at = std.mix(low, high, d.vec2f(d.f32(index & 1), d.f32(index >>> 1)));
  const share = at / size;
  return Spot({ position: d.vec4f(share.x * 2 - 1, 1 - share.y * 2, 0, 1) });
};

/** What the desktop draws over its wallpaper: the menu bar, the bin's name and a cursor. */
export function createOverlay(root: TgpuRoot, font: Font, surface: Surface) {
  const screen = root.createUniform(Screen);
  const pass = passes.create(root, { color: surface, label: 'desktop' });
  const over = {
    Vertex: Spot,
    primitive: { topology: 'triangle-strip' },
    blend: pipelines.blend.over,
    draw: (commands: TgpuRenderCommands) => commands.draw(4),
  } as const;

  const bar = passes.drawing({
    ...over,
    label: 'menu bar',
    at: (index) => {
      'use gpu';
      return boxed(
        index,
        screen.$.size,
        d.vec2f(0),
        d.vec2f(screen.$.size.x, (BAR + 2) * screen.$.scale),
      );
    },
    pixelOf: ({ position }) => {
      'use gpu';
      const y = position.y / screen.$.scale;
      const share = cover(y - BAR, 1 / screen.$.scale);
      const line = cover(std.abs(y - BAR) - 0.4, 1 / screen.$.scale);
      const alpha = share * 0.96;
      return d.vec4f(d.vec3f(1, 0.965, 0.91) * alpha * (1 - line * 0.25), alpha);
    },
  });
  const note = passes.drawing({
    ...over,
    label: 'note',
    at: (index) => {
      'use gpu';
      const reach =
        d.vec2f(screen.$.note.z + 20, NOTE_TALL) *
        (screen.$.scale * std.step(1e-3, screen.$.note.w));
      return boxed(index, screen.$.size, screen.$.note.xy - reach, screen.$.note.xy + reach);
    },
    pixelOf: ({ position }) => {
      'use gpu';
      const p = (position.xy - screen.$.note.xy) / screen.$.scale;
      const half = d.vec2f(screen.$.note.z, NOTE_TALL / 2);
      const pill = cover(sdRoundedBox2d(p, half, 16), 1 / screen.$.scale);
      const shadow = std.smoothstep(14, -6, sdRoundedBox2d(p - d.vec2f(0, 4), half, 16)) * 0.28;
      const alpha = std.max(pill * 0.9, shadow) * screen.$.note.w;
      return d.vec4f(d.vec3f(0.018, 0.016, 0.024) * alpha, alpha);
    },
  });
  const cursor = passes.drawing({
    ...over,
    label: 'cursor',
    at: (index) => {
      'use gpu';
      const reach = d.vec2f(44 * screen.$.scale * std.step(1e-3, screen.$.shown));
      return boxed(index, screen.$.size, screen.$.cursor - reach, screen.$.cursor + reach);
    },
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
    capacity: WORDS.length + 4,
    length: 36,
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
  pass.add(bar, note, words.drawing, cursor);

  const INK = d.vec4f(srgbToLinear(d.vec3f(0.17, 0.15, 0.17)), 1);
  let width = 0;
  let height = 0;
  let scale = 1;
  const state = {
    size: d.vec2f(),
    scale: 1,
    pressed: 0,
    cursor: d.vec2f(),
    shown: 0,
    note: d.vec4f(),
  };
  let said: readonly [string, string] = ['', ''];
  /** Seconds the note has left. */
  let left = 0;
  let half = 0;
  /** How much of the bin's name shows, none under a crowd. */
  let named = 1;

  const write = () => {
    const points = scale / surface.pixelRatio;
    const title = words.write(NOTE, said[0], { em: 28 * points, align: 'left', tracking: -0.01 });
    const detail = words.write(DETAIL, said[1], { em: 16 * points, align: 'left' });
    half = Math.max(title.width, detail.width) / points / 2 + 20;
  };

  const layOut = () => {
    width = surface.width;
    height = surface.height;
    scale = Math.max(Math.min(height / TALL, width / WIDE), 0.5 * surface.pixelRatio);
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
    write();
  };

  return {
    /** Shows a note at the top right of the desktop for a while, in place of the last one. */
    say(title: string, detail: string) {
      said = [title, detail];
      left = left > SHOWING ? STAYS - SHOWING : STAYS;
      write();
    },
    /** Puts the cursor and the bin's name at points of the surface, 0 to 1, `dt` seconds on. */
    update(
      pointer: { x: number; y: number; pressed: number; shown: number },
      bin: ArrayLike<number>,
      crowded: boolean,
      dt: number,
    ) {
      if (width !== surface.width || height !== surface.height) layOut();
      state.cursor = d.vec2f(pointer.x * width, pointer.y * height);
      state.pressed = pointer.pressed;
      state.shown = pointer.shown;
      left -= dt;
      named += ((crowded ? 0 : 1) - named) * (1 - Math.exp(-dt * 5));
      const fade = Math.min(Math.max(left / 0.3, 0), Math.max((STAYS - left) / SHOWING, 0), 1);
      const x = width - (MARGIN + half - (1 - fade) * 24) * scale;
      const y = (BAR + MARGIN + NOTE_TALL / 2) * scale;
      const start = x - (half - 20) * scale;
      state.note = d.vec4f(x, y, half, fade);
      screen.write(state);
      words.labels.patch({
        [BIN_NAME]: {
          position: [bin[0]! * width, bin[1]! * height + 12 * scale, 0],
          color: d.vec4f(1, 1, 1, named),
        },
        [NOTE]: { position: [start, y - 12 * scale, 0], color: d.vec4f(1, 0.96, 0.9, fade) },
        [DETAIL]: { position: [start, y + 18 * scale, 0], color: d.vec4f(1, 0.82, 0.62, fade) },
      });
    },
    record(frame: Frame) {
      pass.record(frame, { clear: false });
    },
  };
}
