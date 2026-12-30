import { DURATION, SWAP } from './act.ts';
import type { Director } from './director.ts';

/** The video's title, and what it turns out to have been once the magician is gone. */
export const TITLES = { before: 'Man pulls rabbit from hat', after: 'Rabbit pulls man into hat' };
/** The beat at which he is. */
export const GULPED = 8;

/** What the captions say as the act passes each beat. */
const LINES: readonly (readonly [number, string])[] = [
  [0, '[expectant hush]'],
  [1.5, '[rummaging]'],
  [2.6, '[grunting]'],
  [4.4, '[slide whistle]'],
  [5.2, ''],
  [6.1, '[muffled alarm]'],
  [7.2, '[gulp]'],
  [8.2, '[confused silence]'],
  [10.7, '[wild applause]'],
];

/** The caption for what can be heard now. */
export function captionOf(state: Director['state']) {
  const { off } = state;
  if (state.changing) return '[furniture being moved]';
  if (!state.playing && !state.scrubbing) {
    if (state.muffled > 0.1) return '[muffled click]';
    if (state.honked > 0.1) return '[honk]';
    if (state.mending) return '[hooks being counted]';
    if (off.wave > 0.4) return '[awkward silence]';
    if (off.fright > 0.4) return '[shriek]';
    if (state.snatched > 0.2) return '[offended rustling]';
    if (off.poke > 0.5) return state.beat < SWAP ? '[suspicious sniffing]' : '[smug silence]';
    return state.falling > 0.3 ? '[disappointed groan]' : '';
  }
  if (state.hauled < 0.4) return '[pulley squeaks]';
  if (state.show >= DURATION - 0.1) return '';
  return LINES.filter(([at]) => state.beat >= at).at(-1)?.[1] ?? '';
}
