import { text, type Font } from '@typegpu/kit';
import { d, type TgpuRoot } from 'typegpu';
import { APPS, iconOf, type BoardGpu, type BoardPlan } from './board.ts';
import { hex } from './home.ts';

const INK = d.vec4f(hex(0x17303a), 0.92);
const DAY = d.vec4f(hex(0x1d2f3a), 1);
const PAPER = d.vec4f(1, 1, 1, 1);
/** Labels after the apps' names. */
const [TIME, BUTTON, DATE, WEEKDAY] = [0, 1, 2, 3].map((k) => APPS.length + k);
const COUNT = APPS.length + 4;

/** The words on the home screen: names, the time, the date and the button. */
export function createLabels(root: TgpuRoot, font: Font, { board }: BoardGpu) {
  const words = text.create(root, font, {
    capacity: COUNT,
    length: 18,
    label: 'home labels',
    place: (position, offset) => {
      'use gpu';
      const at = d.vec2f(position.x, -position.y) + offset;
      return d.vec4f(at / board.$.half, 0, 1);
    },
  });

  return {
    drawing: words.drawing,

    write(plan: BoardPlan) {
      const { half, icon, button } = plan;
      const labels = Array.from({ length: COUNT }, () => ({ position: d.vec3f(), color: INK }));
      const put = (
        label: number,
        words_: string,
        [x, y]: readonly [number, number],
        em: number,
        color = INK,
        align: 'left' | 'center' = 'center',
      ) => {
        words.write(label, words_, { em, align });
        labels[label] = { position: d.vec3f(x, y, 0), color };
      };
      APPS.forEach(({ name }, app) => {
        const at = iconOf(plan, app);
        put(app, name, [at.x, at.y + icon + 0.0155], 0.0168);
      });
      put(TIME, '9:12', [-half.x + 0.03, 0.026 - half.y], 0.0205, INK, 'left');
      put(BUTTON, 'Mark all as read', [button.x, button.y], 0.0215);
      const days = iconOf(plan, 1);
      put(DATE, '30', [days.x, days.y + icon * 0.24], icon * 1.02, DAY);
      put(WEEKDAY, 'WED', [days.x, days.y - icon * 0.72], icon * 0.34, PAPER);
      words.labels.write(labels);
    },
  };
}
