// The app-wide frame rate and resolution, kept in a file and read before the first render

import { File, Paths } from 'expo-file-system';
import { useSyncExternalStore } from 'react';
import { PixelRatio, Platform } from 'react-native';
import { createSynchronizable } from 'react-native-worklets';

export interface Preferences {
  /** `display` runs scenes at the display's top rate, `60` caps them. */
  readonly rate: '60' | 'display';
  /** `standard` draws examples at most 2 pixels per point, `full` at the display's own. */
  readonly resolution: 'standard' | 'full';
  /** Whether the reader answered the first-start ask. */
  readonly asked: boolean;
}

/** What the reader chose, and what this device offers. */
export interface AppSettings extends Preferences {
  /** Whether the app shows these settings: Android's sheet has no section for them yet. */
  readonly offered: boolean;
  /** Whether full resolution draws more pixels than standard. */
  readonly offersResolution: boolean;
  /** Pixels per point for an example at the chosen resolution. */
  readonly pixelRatio: number;
}

const DEFAULTS: Preferences = { rate: '60', resolution: 'standard', asked: false };

/** The most pixels per point a standard example draws, the kit's default. */
const STANDARD_RATIO = 2;

const OFFERED = Platform.OS === 'ios';

const file = new File(Paths.document, 'preferences.json');

let preferences = read();
let snapshot = settingsOf();
const listeners = new Set<() => void>();

/** Frames per second every scene in the app may run, read on each scene's runtime. */
const cap = createSynchronizable(capOf(), { fixedType: true });

/** Returns the frame rate every scene may run, for `useScene`'s `maxRate`. */
export function maxRate(): number {
  'worklet';
  return cap.getDirty();
}

/** The app's settings, updating when they change. */
export function useSettings(): AppSettings {
  return useSyncExternalStore(subscribe, getSnapshot);
}

/** Changes some preferences and saves them. */
export function setPreferences(change: Partial<Preferences>) {
  preferences = { ...preferences, ...change };
  try {
    file.writeSync(JSON.stringify(preferences));
  } catch {
    // An unsaved choice applies until the app quits
  }
  snapshot = settingsOf();
  cap.setBlocking(capOf());
  for (const listener of listeners) listener();
}

function settingsOf(): AppSettings {
  const full = PixelRatio.get();
  const offersResolution = OFFERED && full > STANDARD_RATIO;
  return {
    ...preferences,
    offered: OFFERED,
    offersResolution,
    pixelRatio: offersResolution && preferences.resolution === 'full' ? full : STANDARD_RATIO,
  };
}

/** 60 when chosen; otherwise every refresh, which a 60 Hz display runs at anyway. */
function capOf() {
  return OFFERED && preferences.rate === '60' ? 60 : Infinity;
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function getSnapshot() {
  return snapshot;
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
