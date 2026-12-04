import { Platform } from 'react-native';

/** Inter Display SemiBold, which the kit ships for its baked font. Loaded in the root layout. */
export const DISPLAY = 'InterDisplay';

export const fonts = {
  display: { fontFamily: DISPLAY },
  mono: { fontFamily: Platform.OS === 'android' ? 'monospace' : 'Menlo' },
} as const;
