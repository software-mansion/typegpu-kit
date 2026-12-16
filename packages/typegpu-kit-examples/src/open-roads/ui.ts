import { buttons, text } from '../ui.ts';

export const ui = {
  /** What a stroke paints. */
  brush: text({ corner: 'top-left' }),
  paints: buttons(
    {
      auto: { label: 'auto', keys: ['Digit1'] },
      town: { label: 'town', keys: ['Digit2'] },
      lake: { label: 'lake', keys: ['Digit3'] },
      mountains: { label: 'mountains', keys: ['Digit4'] },
      woods: { label: 'woods', keys: ['Digit5'] },
      desert: { label: 'desert', keys: ['Digit6'] },
      snow: { label: 'snow', keys: ['Digit7'] },
      plain: { label: 'plain', keys: ['Digit8'] },
      narrower: { label: '−', name: 'narrower', keys: ['BracketLeft'] },
      wider: { label: '+', name: 'wider', keys: ['BracketRight'] },
    },
    {
      left: [
        ['auto', 'town'],
        ['lake', 'mountains'],
      ],
      right: [
        ['woods', 'desert'],
        ['snow', 'plain'],
        ['narrower', 'wider'],
      ],
    },
    { mouse: true },
  ),
};
