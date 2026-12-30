import { srgbToLinear } from '@typegpu/color';
import { cameras, text, type Font } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Fleet } from './canopy.ts';
import type { createCards } from './cards.ts';
import type { Entry } from './files.ts';
import {
  BOTTOM,
  BUTTON_Y,
  BUTTONS,
  FOOT,
  HEAD,
  LEFT,
  RIGHT,
  TOP,
  WINDOW,
  type ButtonName,
} from './layout.ts';

const INK = srgbToLinear(d.vec3f(0.2, 0.2, 0.25));
const SOFT = srgbToLinear(d.vec3f(0.5, 0.45, 0.4));
const [TITLE, ALL, DELETE, UNDO, COUNT] = [0, 1, 2, 3, 4] as const;
const SIGNS = 5;
const EM = 0.47;
/** Letters in the longest name. */
const LONGEST = 16;
/** Distance within which a name grows no larger. */
const NEAREST = 15;

const Kept = d.struct({ file: d.i32, others: d.f32 });

/** Middle of a button, across. */
const across = (name: ButtonName) => WINDOW.x + (BUTTONS[name][0] + BUTTONS[name][1]) / 2;

/** The words in the window, and each file's name, which stays under it wherever it goes. */
export function createSigns(
  root: TgpuRoot,
  font: Font,
  fleet: Fleet,
  cards: ReturnType<typeof createCards>,
  entries: readonly Entry[],
) {
  const body = fleet.bodies.as('readonly');
  const order = fleet.orders.as('readonly');
  const { moods } = cards;
  /** The file whose name stays in a crowd, or -1, and how much of the others' names shows. */
  const kept = root.createUniform(Kept, { file: -1, others: 1 });

  const names = text.create(root, font, {
    capacity: entries.length,
    length: LONGEST,
    label: 'file names',
    place: (_, offset, glyph) => {
      'use gpu';
      const file = glyph.label;
      const middle = (body.$[file].at[0] + body.$[file].at[1]) * 0.5;
      const down = body.$[file].at[2] - middle;
      const span = std.normalize(body.$[file].at[1] - body.$[file].at[0]);
      const view = cameras.current.$;
      // No larger in the picture than on a file some way off
      const scale = order.$[file].scale * std.min(1, std.length(view.position - middle) / NEAREST);
      // Under the file as the picture sees it, whichever way it has turned
      const low =
        std.abs(std.dot(span, view.up)) * 0.92 +
        std.abs(std.dot(std.normalize(down), view.up)) * 0.86;
      const at =
        middle +
        down * 0.5 +
        view.right * (offset.x * scale * 1.25) +
        view.up * (-low * order.$[file].scale - scale * 0.4 + offset.y * scale * 1.25);
      const toEye = std.normalize(view.position - at);
      return cameras.toClip(at + toEye * 0.12);
    },
    shade: (fragment) => {
      'use gpu';
      const file = fragment.label;
      const ink = std.saturate(fragment.distance + 0.5);
      const matters = kept.$.file === d.i32(file);
      // A name over the window keeps its dark ink while its file is carried across
      const foot = body.$[file].at[2];
      const before =
        foot.x < RIGHT &&
        foot.y > BOTTOM + 1 &&
        foot.y < TOP &&
        std.abs(foot.z - WINDOW.z - 2.5) < 4.5;
      const shows = std.select(kept.$.others, 1, matters);
      const parked = std.max(moods.$[file].x, std.select(d.f32(0), shows, before));
      const far = std.length(cameras.current.$.position - body.$[file].at[2]);
      const aired =
        std.saturate(1 - body.$[file].landed * 6) *
        std.select(std.smoothstep(31, 23, far) * kept.$.others, 1, matters);
      const halo =
        std.smoothstep(-0.75, 0.2, fragment.round / std.max(fragment.reach, 1)) *
        0.5 *
        (1 - parked);
      const color = std.mix(d.vec3f(1.5, 1.42, 1.3), INK, parked) * ink;
      const alpha =
        std.max(ink, halo) * std.max(aired, parked) * std.step(0.05, order.$[file].scale);
      return d.vec4f(color * alpha, alpha);
    },
  });
  for (const [k, { name }] of entries.entries()) {
    names.write(k, name, { em: EM });
  }

  const signs = text.create(root, font, {
    capacity: SIGNS,
    length: 18,
    label: 'window signs',
    place: (position, offset) => {
      'use gpu';
      return cameras.toClip(position + d.vec3f(offset, 0));
    },
  });
  const button = WINDOW.y + BUTTON_Y;
  const z = WINDOW.z + 0.03;
  signs.write(TITLE, 'Documents', { em: 0.78, align: 'left', tracking: -0.01 });
  signs.write(ALL, 'Select all', { em: 0.5 });
  const place = (sign: number, x: number, y: number, color: d.v3f, alpha: number) =>
    signs.labels.patch({ [sign]: { position: [x, y, z], color: d.vec4f(color, alpha) } });
  place(TITLE, LEFT + 0.75, TOP - HEAD / 2, INK, 1);
  place(ALL, across('all'), button, INK, 1);
  place(COUNT, LEFT + 0.75, WINDOW.y - WINDOW.height / 2 + FOOT / 2, SOFT, 1);

  let undoing: boolean | undefined;
  let counted = -1;
  let others = 1;
  return {
    drawings: [names.drawing, signs.drawing] as const,
    /** Keeps the name of `file` while the others in the air fade out in a crowd. */
    point(file: number, crowded: boolean, dt: number) {
      others += ((crowded ? 0 : 1) - others) * (1 - Math.exp(-dt * 5));
      kept.write({ file, others });
    },
    /** Shows how many files are left, and whether the second button deletes or undoes. */
    show(count: number, undo: boolean) {
      if (undo !== undoing) {
        undoing = undo;
        signs.write(DELETE, undo ? '' : 'Delete', { em: 0.56 });
        signs.write(UNDO, undo ? 'Undo' : '', { em: 0.56 });
        place(DELETE, across('bin'), button, d.vec3f(1), 1);
        place(UNDO, across('bin'), button, d.vec3f(1), 1);
      }
      if (count !== counted) {
        counted = count;
        signs.write(
          COUNT,
          count === 0 ? 'Nothing here' : `${count} ${count === 1 ? 'file' : 'files'}`,
          {
            em: 0.42,
            align: 'left',
          },
        );
      }
    },
  };
}
