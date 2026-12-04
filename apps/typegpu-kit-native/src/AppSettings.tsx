import {
  BottomSheet,
  Form,
  Group,
  Host,
  LabeledContent,
  Picker,
  Section,
  Text,
} from '@expo/ui/swift-ui';
import {
  fixedSize,
  labelsHidden,
  pickerStyle,
  presentationDetents,
  presentationDragIndicator,
  tag,
} from '@expo/ui/swift-ui/modifiers';
import { StyleSheet } from 'react-native';
import { setPreferences, useSettings, type AppSettings } from './preferences.ts';
import { colors } from './theme.ts';

/** The frame rate and resolution rows, for every example, as a section of a settings form. */
export function AllExamples() {
  const settings = useSettings();
  if (!settings.offered) return null;
  const { offersResolution } = settings;

  return (
    <Section
      title="all examples"
      footer={
        <Text>
          {offersResolution
            ? "Max is the display's top rate. Max and full run warmer and eat battery."
            : "Max is the display's top rate. It runs warmer and eats battery."}
        </Text>
      }
    >
      {/* A segmented picker hides its own label in a form, so the row carries it */}
      <LabeledContent label="frame rate">
        <Picker
          selection={settings.rate}
          onSelectionChange={(rate: AppSettings['rate']) => setPreferences({ rate, asked: true })}
          modifiers={SEGMENTS}
        >
          <Text modifiers={[tag('60')]}>60</Text>
          <Text modifiers={[tag('display')]}>max</Text>
        </Picker>
      </LabeledContent>
      {offersResolution ? (
        <LabeledContent label="resolution">
          <Picker
            selection={settings.resolution}
            onSelectionChange={(resolution: AppSettings['resolution']) =>
              setPreferences({ resolution })
            }
            modifiers={SEGMENTS}
          >
            <Text modifiers={[tag('standard')]}>standard</Text>
            <Text modifiers={[tag('full')]}>full</Text>
          </Picker>
        </LabeledContent>
      ) : null}
    </Section>
  );
}

const SEGMENTS = [pickerStyle('segmented'), labelsHidden(), fixedSize()];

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

const styles = StyleSheet.create({
  // The sheet presents itself; its host takes no room
  host: { position: 'absolute', width: 0, height: 0, backgroundColor: colors.ground },
});
