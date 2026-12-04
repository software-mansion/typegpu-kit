// The app-wide frame rate and resolution, kept in a file and read before the first render

import { File, Paths } from 'expo-file-system';
import { useSyncExternalStore } from 'react';
import { PixelRatio } from 'react-native';
import { createSynchronizable } from 'react-native-worklets';
import { display, type DisplayState } from '../modules/display';

export interface Preferences {
  /** `display` runs scenes at the display's top rate, `60` caps them. */
  readonly rate: '60' | 'display';
  /** `standard` draws examples at most 2 pixels per point, `full` at the display's own. */
  readonly resolution: 'standard' | 'full';
  /** Whether the reader answered the first-start ask. */
  readonly asked: boolean;
}

const DEFAULTS: Preferences = { rate: '60', resolution: 'standard', asked: false };

/** The most pixels per point a standard example draws, the kit's default. */
const STANDARD_RATIO = 2;

const file = new File(Paths.document, 'preferences.json');

/** Frames per second every scene in the app may run, read on each scene's runtime. */
const cap = createSynchronizable(60, { fixedType: true });

let preferences = read();
let screen: DisplayState = display?.read() ?? { maxRate: 60, lowPower: false };
const listeners = new Set<() => void>();

cap.setBlocking(capOf(preferences));
display?.addListener('onChange', (next) => {
  screen = next;
  publish();
});

/** Returns the frame rate every scene may run, for `useScene`'s `maxRate`. */
export function maxRate(): number {
  'worklet';
  return cap.getDirty();
}

/** What the reader chose, and what the display offers. */
export interface Settings extends Preferences {
  /** The display's top refresh rate, such as 120. */
  readonly displayRate: number;
  readonly lowPower: boolean;
  /** Whether the display offers more than 60 frames per second. */
  readonly offersRate: boolean;
  /** Whether full resolution draws more pixels than standard. */
  readonly offersResolution: boolean;
  /** Pixels per point for an example at the chosen resolution. */
  readonly pixelRatio: number;
}

let snapshot = settingsOf();

/** The app's settings, updating when they or the display change. */
export function useSettings(): Settings {
  return useSyncExternalStore(subscribe, () => snapshot);
}

/** Changes some preferences and saves them. */
export function setPreferences(change: Partial<Preferences>) {
  preferences = { ...preferences, ...change };
  cap.setBlocking(capOf(preferences));
  file.write(JSON.stringify(preferences)).catch(() => {});
  publish();
}

function settingsOf(): Settings {
  const full = PixelRatio.get();
  return {
    ...preferences,
    displayRate: screen.maxRate,
    lowPower: screen.lowPower,
    offersRate: screen.maxRate > 60,
    offersResolution: full > STANDARD_RATIO,
    pixelRatio: preferences.resolution === 'full' ? full : STANDARD_RATIO,
  };
}

function publish() {
  snapshot = settingsOf();
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function capOf({ rate }: Preferences) {
  return rate === 'display' ? Infinity : 60;
}

/** The saved preferences, or the defaults when the file is missing or unreadable. */
function read(): Preferences {
  try {
    if (!file.exists) return DEFAULTS;
    const saved = JSON.parse(file.textSync()) as Partial<Preferences>;
    return {
      rate: saved.rate === 'display' ? 'display' : '60',
      resolution: saved.resolution === 'full' ? 'full' : 'standard',
      asked: saved.asked === true,
    };
  } catch {
    return DEFAULTS;
  }
}
