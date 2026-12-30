import { buttons, type Button } from '../ui.ts';

/** Every character the field takes from a keyboard, by the key that types it. */
const KEYS: Record<string, string> = {
  ...Object.fromEntries([...'abcdefghijklmnopqrstuvwxyz'].map((c) => [c, `Key${c.toUpperCase()}`])),
  ' ': 'Space',
  "'": 'Quote',
  '.': 'Period',
  ',': 'Comma',
};

export const ERASE = 'erase';
export const SEND = 'send';

/** The reader's own keyboard types into the field. */
export const ui = {
  keyboard: buttons(
    {
      ...Object.fromEntries(
        Object.entries(KEYS).map(([label, key]): [string, Button] => [
          label,
          { label, keys: [key] },
        ]),
      ),
      [ERASE]: { label: '⌫', name: 'erase', keys: ['Backspace'] },
      [SEND]: { label: '⏎', name: 'send', keys: ['Enter'] },
    } as Record<string, Button>,
    {},
  ),
};
