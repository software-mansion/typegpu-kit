import { buttons } from '../ui.ts';

export const ui = {
  counter: buttons(
    {
      compare: { label: 'by brightness', keys: ['KeyB'], held: true, latch: true },
      send: { label: 'send it', keys: ['Enter'] },
    },
    { right: [['compare', 'send']] },
    { mouse: true },
  ),
};
