import { buttons } from '../ui.ts';

export const ui = {
  hand: buttons(
    {
      write: { label: 'write', keys: ['Digit1'] },
      wall: { label: 'wall', keys: ['Digit2'] },
      dig: { label: 'dig', keys: ['Digit3'] },
    },
    { left: [['write', 'wall', 'dig']] },
    { mouse: true },
  ),
};
