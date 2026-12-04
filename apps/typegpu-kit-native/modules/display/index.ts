import { requireOptionalNativeModule, type NativeModule } from 'expo';

export interface DisplayState {
  /** The display's top refresh rate in frames per second, such as 120 on ProMotion. */
  readonly maxRate: number;
  /** Whether Low Power Mode is on, which holds a ProMotion display at 60 Hz. */
  readonly lowPower: boolean;
}

declare class Display extends NativeModule<{ onChange: (state: DisplayState) => void }> {
  read(): DisplayState;
}

/** The app's display module, absent on platforms it doesn't build for yet, such as Android. */
export const display = requireOptionalNativeModule<Display>('Display');
