import { clock, text, type Font } from '@typegpu/kit';
import { d, type TgpuRoot } from 'typegpu';
import { APPS, badgeOf, type BoardGpu, type BoardPlan } from './board.ts';
import { Badge } from './skin.ts';

/** Half a badge's height with one digit, what each further power of ten adds, and its text. */
const HALF = 0.0148;
const GROWTH = 0.0024;
const EM = 1.36;
/** Room beside the number, as a share of half the height. */
const PAD = 0.62;
/** Seconds between two changes of the numbers, so that they can be read. */
const PACE = 0.07;

const format = (count: number) =>
  count < 1000 ? `${count}` : `${Math.floor(count / 1000)} ${`${count % 1000}`.padStart(3, '0')}`;

/** The badges: plates that swell with their counts, and the numbers on them. */
export function createBadges(root: TgpuRoot, font: Font, { board }: BoardGpu) {
  const plates = root.createReadonly(d.arrayOf(Badge, APPS.length));
  const numbers = text.create(root, font, {
    capacity: APPS.length,
    length: 5,
    label: 'badge numbers',
    // `position.z` scales the number with its plate
    place: (position, offset) => {
      'use gpu';
      const at = d.vec2f(position.x, -position.y) + offset * position.z;
      return d.vec4f(at / board.$.half, 0, 1);
    },
  });

  const states = APPS.map(({ unread }) => ({
    /** The count the number was last written for. */
    shown: 0,
    width: 0,
    half: HALF,
    scale: clock.spring({ stiffness: 420, damping: 22, value: unread > 0 ? 1 : 0 }),
  }));

  /** The counts on the badges, all from one moment so that they add up, and their age. */
  const latest = APPS.map(({ unread }) => unread);
  let age = 0;

  return {
    plates,
    drawing: numbers.drawing,

    /** Moves the badges towards `counts`; `twitchOf` gives an app's twitch from -1 to 1. */
    update(
      dt: number,
      plan: BoardPlan,
      counts: ArrayLike<number>,
      twitchOf: (app: number) => { readonly turn: number; readonly swell: number },
    ) {
      age += dt;
      if (age >= PACE) {
        age = 0;
        for (const app of latest.keys()) latest[app] = counts[app];
      }
      const rows = states.map((state, app) => {
        const count = latest[app];
        if (count > 0 && count !== state.shown) {
          state.half = HALF + GROWTH * Math.log10(count);
          const style = { em: state.half * EM, baseline: 'middle', tracking: -0.01 } as const;
          state.width = numbers.write(app, format(count), style).width;
          state.shown = count;
        }
        const twitch = twitchOf(app);
        const scale = Math.max(0, state.scale.step(count > 0 ? 1 + twitch.swell : 0, dt));
        const at = badgeOf(plan, app);
        const half = state.half * scale;
        const wide = Math.max(half, (state.width / 2 + state.half * PAD) * scale);
        // A badge that leaves takes no number with it
        const digits = count > 0 ? scale : 0;
        return { at, half: d.vec2f(wide, half), turn: twitch.turn, digits };
      });
      plates.write(rows.map(({ at, half, turn }) => ({ at, half, turn })));
      numbers.labels.write(
        rows.map(({ at, digits }) => ({
          position: d.vec3f(at.x, at.y, digits),
          color: d.vec4f(1, 1, 1, 1),
        })),
      );
    },
  };
}
