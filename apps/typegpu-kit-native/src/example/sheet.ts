// What the settings sheet lists, shared by its iOS and Android controls

import { useEffect, useState } from 'react';
import type { Readings, Shape } from 'typegpu-kit-examples/hosts';
import type { Knob, Value, Values } from 'typegpu-kit-examples/settings.ts';
import type { Ui } from 'typegpu-kit-examples/ui.ts';
import { elementsOf } from './overlay.ts';

export interface SettingsProps {
  readonly title: string;
  readonly open: boolean;
  readonly onOpenChange: (open: boolean) => void;
  readonly settings: Shape['settings'];
  readonly ui: Ui | undefined;
  readonly readings: Readings | undefined;
  readonly write: (key: string, value: Value) => void;
  readonly act: (name: string) => void;
  readonly pick: (element: string) => void;
  /** The camera element streaming, if any. */
  readonly filming: string | undefined;
  /** Turns camera element `element` on, or off when it streams. */
  readonly film: (element: string) => void;
}

/** The knobs' shown values, the sections they fall in, and the buttons and readouts under them. */
export function useSheet({ settings, ui, readings, write }: SettingsProps) {
  const [values, setValues] = useState<Values>(settings?.values ?? {});

  // The sheet can open before the scene is up, then shows its values once they arrive
  useEffect(() => {
    if (settings) setValues(settings.values);
  }, [settings]);

  // Live knobs follow the scene, such as the hex isle clock
  const live = readings?.values;
  useEffect(() => {
    if (!settings || !live) return;
    setValues((shown) => {
      const next = { ...shown };
      for (const [key, knob] of Object.entries(settings.knobs)) {
        if (knob.live && live[key] !== undefined) next[key] = live[key];
      }
      return next;
    });
  }, [settings, live]);

  const change = (key: string, value: Value) => {
    setValues((shown) => ({ ...shown, [key]: value }));
    write(key, value);
  };

  const knobs: [string, Knob][] = Object.entries(settings?.knobs ?? {});
  return {
    values,
    change,
    knobs,
    folders: [...new Set(knobs.map(([, knob]) => knob.folder))],
    images: elementsOf(ui, 'image'),
    cameras: elementsOf(ui, 'camera'),
    actions: settings?.actions ?? [],
    readouts: Object.entries(readings?.readouts ?? {}),
  };
}

/** Up to three decimals, without trailing zeros. */
export const format = (value: Value) =>
  typeof value === 'number' ? String(Math.round(value * 1000) / 1000) : String(value);
