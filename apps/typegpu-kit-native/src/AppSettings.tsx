import { BottomSheet, Form, Group, Host, Picker, Section, Text } from '@expo/ui/swift-ui';
import {
  pickerStyle,
  presentationDetents,
  presentationDragIndicator,
  tag,
} from '@expo/ui/swift-ui/modifiers';
import { StyleSheet } from 'react-native';
import { setPreferences, useSettings, type Settings } from './preferences.ts';
import { colors } from './theme.ts';

/** Whether the app has any setting to show on this device. */
export const hasAppSettings = (settings: Settings) =>
  settings.offersRate || settings.offersResolution;

/** The frame rate and resolution rows, for every example, as a section of a settings form. */
export function AllExamples() {
  const settings = useSettings();
  if (!hasAppSettings(settings)) return null;
  const { offersRate, offersResolution, displayRate, lowPower } = settings;

  return (
    <Section
      title="all examples"
      footer={
        <Text>{footerOf(offersRate, offersResolution, displayRate, lowPower && offersRate)}</Text>
      }
    >
      {offersRate ? (
        <Picker
          label="frame rate"
          selection={settings.rate}
          onSelectionChange={(rate: Settings['rate']) => setPreferences({ rate, asked: true })}
          modifiers={[pickerStyle('segmented')]}
        >
          <Text modifiers={[tag('60')]}>60</Text>
          <Text modifiers={[tag('display')]}>{String(displayRate)}</Text>
        </Picker>
      ) : null}
      {offersResolution ? (
        <Picker
          label="resolution"
          selection={settings.resolution}
          onSelectionChange={(resolution: Settings['resolution']) => setPreferences({ resolution })}
          modifiers={[pickerStyle('segmented')]}
        >
          <Text modifiers={[tag('standard')]}>standard</Text>
          <Text modifiers={[tag('full')]}>full</Text>
        </Picker>
      ) : null}
    </Section>
  );
}

interface AppSheetProps {
  readonly open: boolean;
  readonly onOpenChange: (open: boolean) => void;
}

/** The gallery's settings: the all-examples section alone, in a short sheet. */
export function AppSheet({ open, onOpenChange }: AppSheetProps) {
  return (
    <Host style={styles.host} colorScheme="dark">
      <BottomSheet isPresented={open} onIsPresentedChange={onOpenChange}>
        <Group
          modifiers={[
            presentationDetents([{ fraction: 0.3 }]),
            presentationDragIndicator('visible'),
          ]}
        >
          <Form>
            <AllExamples />
          </Form>
        </Group>
      </BottomSheet>
    </Host>
  );
}

function footerOf(rate: boolean, resolution: boolean, displayRate: number, lowPower: boolean) {
  const line =
    rate && resolution
      ? `${displayRate} and full look better, run warmer and eat battery.`
      : rate
        ? `${displayRate} is smoother, runs warmer and eats battery.`
        : 'Full is sharper, runs warmer and eats battery.';
  return lowPower ? `${line} Low Power Mode holds the display at 60 Hz.` : line;
}

const styles = StyleSheet.create({
  // The sheet presents itself; its host takes no room
  host: { position: 'absolute', width: 0, height: 0, backgroundColor: colors.ground },
});
