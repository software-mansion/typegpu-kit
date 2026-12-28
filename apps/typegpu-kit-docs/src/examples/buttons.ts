// A `buttons` element on the web: keys press its buttons, and touch pads show them

import * as web from '@typegpu/kit/web';
import type { AnyButtonsKind, Held, PadRows as Rows, Tap } from 'typegpu-kit-examples/ui.ts';
import { onKeys } from '../components/viz/figure.ts';

/** A touch pad's button: its label, and what it does as a finger presses it and lets go. */
export interface Pad {
  readonly label: string;
  /** What a screen reader says, when the label is a symbol. */
  readonly name?: string;
  readonly press: () => void;
  readonly release?: () => void;
  /** A tap presses it and the next tap releases it. */
  readonly latch?: boolean;
  /** Whether it is the one in use among others to pick from. */
  readonly chosen?: () => boolean;
}

/** A side of a touch pad: rows of buttons, `null` leaving a gap. */
export type PadRows = readonly (readonly (Pad | null)[])[];

/** The handlers a scene binds to a `buttons` element, by button name. */
export type Pressed = Readonly<Record<string, Tap | Held>>;

/**
 * Presses a button as one of its keys goes down, until `signal` aborts. A held button is released
 * as the last of its keys comes up; others press on every key repeat.
 */
export function listenKeys(declared: AnyButtonsKind, bound: Pressed, signal: AbortSignal) {
  const { buttons } = declared;
  const bindings = Object.fromEntries(
    Object.entries(buttons).map(([name, { keys = [] }]) => [name, keys]),
  );
  const keys = web.keys(bindings, {
    down(name, { repeat }) {
      if (!repeat || !buttons[name]?.held) bound[name]?.press();
    },
    up(name) {
      if (buttons[name]?.held) (bound[name] as Held).release();
    },
  });
  signal.addEventListener('abort', keys.destroy);
}

/**
 * Connects a pad's button: pressed while a finger that landed on it, or Space or Enter while it
 * has focus, stays down, or from tap to tap when it latches. A click with neither, as assistive
 * technology sends, taps it.
 */
export function connectPad(button: HTMLElement, pad: Pad) {
  button.addEventListener('contextmenu', (event) => event.preventDefault());
  /** The pointers and key holding it down; the first presses it and the last releases it. */
  const holders = new Set<number | 'key'>();
  const show = (down: boolean) => {
    button.classList.toggle('held', down);
    if (pad.latch) button.setAttribute('aria-pressed', String(down));
    if (down) pad.press();
    else pad.release?.();
  };
  const press = (holder: number | 'key') => {
    if (pad.latch) show(!button.classList.contains('held'));
    else if (!holders.has(holder)) {
      holders.add(holder);
      if (holders.size === 1) show(true);
    }
  };
  const release = (holder: number | 'key') => {
    if (pad.latch || !holders.delete(holder)) return;
    if (holders.size === 0) show(false);
  };

  if (pad.latch) button.setAttribute('aria-pressed', 'false');
  button.addEventListener('pointerdown', (event) => {
    event.preventDefault();
    if (!pad.latch) button.setPointerCapture(event.pointerId);
    press(event.pointerId);
  });
  const up = (event: PointerEvent) => release(event.pointerId);
  button.addEventListener('pointerup', up);
  button.addEventListener('pointercancel', up);
  button.addEventListener('lostpointercapture', up);
  onKeys(button, { down: () => press('key'), up: () => release('key') });
  button.addEventListener('click', (event) => {
    if (event.detail !== 0 || holders.size > 0) return;
    press('key');
    release('key');
  });
}

/** The pads of a `buttons` element, each pressing its button's handler. */
export function padsOf(
  declared: AnyButtonsKind,
  bound: Pressed,
): { readonly left?: PadRows; readonly right?: PadRows } {
  const side = (rows: Rows<string> | undefined) =>
    rows?.map((row) =>
      row.map((name): Pad | null => {
        if (name === null) return null;
        const { label, name: spoken, held, latch } = declared.buttons[name];
        const handler = bound[name];
        return {
          label,
          ...(spoken ? { name: spoken } : {}),
          press: () => handler.press(),
          ...('chosen' in handler && handler.chosen ? { chosen: handler.chosen } : {}),
          ...(held ? { release: () => (handler as Held).release() } : {}),
          ...(held && latch ? { latch: true } : {}),
        };
      }),
    );
  const left = side(declared.pads.left);
  const right = side(declared.pads.right);
  return { ...(left ? { left } : {}), ...(right ? { right } : {}) };
}
