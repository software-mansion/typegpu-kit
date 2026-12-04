import {
  BottomSheet,
  Button,
  Form,
  Group,
  HStack,
  Host,
  LabeledContent,
  Picker,
  Section,
  Slider,
  Spacer,
  Text,
  Toggle,
  VStack,
} from '@expo/ui/swift-ui';
import {
  disabled as disable,
  foregroundStyle,
  monospacedDigit,
  pickerStyle,
  presentationBackgroundInteraction,
  presentationDetents,
  presentationDragIndicator,
  tag,
} from '@expo/ui/swift-ui/modifiers';
import { StyleSheet } from 'react-native';
import type { Knob, Range, Value } from 'typegpu-kit-examples/settings.ts';
import { AllExamples } from '../AppSettings.tsx';
import { colors } from '../theme.ts';
import { format, useSheet, type SettingsProps } from './sheet.ts';

/** Choices up to this many show as segments, more as a menu. */
const SEGMENTS = 4;

const SECONDARY = { type: 'hierarchical', style: 'secondary' } as const;

/** The example's settings as native controls in a sheet over its canvas. */
export function Settings(props: SettingsProps) {
  const { title, open, onOpenChange, act, pick, filming, film } = props;
  const { values, change, knobs, folders, images, cameras, actions, readouts } = useSheet(props);

  return (
    <Host style={styles.host} colorScheme="dark">
      <BottomSheet isPresented={open} onIsPresentedChange={onOpenChange}>
        <Group
          modifiers={[
            presentationDetents([{ fraction: 0.4 }, 'large']),
            presentationBackgroundInteraction({
              type: 'enabledUpThrough',
              detent: { fraction: 0.4 },
            }),
            presentationDragIndicator('visible'),
          ]}
        >
          <Form>
            {folders.map((folder) => (
              <Section key={folder ?? ''} title={folder ?? title}>
                {knobs
                  .filter(([, knob]) => knob.folder === folder)
                  .map(([key, knob]) => (
                    <Control
                      key={key}
                      name={key}
                      knob={knob}
                      value={values[key]}
                      onChange={(value) => change(key, value)}
                    />
                  ))}
              </Section>
            ))}
            {actions.length + images.length + cameras.length > 0 ? (
              <Section title="actions">
                {actions.map((name) => (
                  <Button key={name} label={name} onPress={() => act(name)} />
                ))}
                {images.map(([name, image]) => (
                  <Button key={name} label={image.label} onPress={() => pick(name)} />
                ))}
                {cameras.map(([name, camera]) => (
                  <Button
                    key={name}
                    label={filming === name ? 'stop camera' : camera.label}
                    onPress={() => film(name)}
                  />
                ))}
              </Section>
            ) : null}
            {readouts.length > 0 ? (
              <Section title="readouts">
                {readouts.map(([name, value]) => (
                  <LabeledContent key={name} label={name}>
                    <Text modifiers={[monospacedDigit(), foregroundStyle(SECONDARY)]}>
                      {format(value)}
                    </Text>
                  </LabeledContent>
                ))}
              </Section>
            ) : null}
            <AllExamples />
          </Form>
        </Group>
      </BottomSheet>
    </Host>
  );
}

interface ControlProps {
  readonly name: string;
  readonly knob: Knob;
  readonly value: Value | undefined;
  readonly onChange: (value: Value) => void;
}

function Control({ name, knob, value, onChange }: ControlProps) {
  const label = knob.label ?? name;
  const off = knob.disabled === undefined ? [] : [disable()];
  const reason = knob.disabled ? (
    <Text modifiers={[foregroundStyle(SECONDARY)]}>{knob.disabled}</Text>
  ) : null;

  if (typeof value === 'boolean') {
    return (
      <VStack alignment="leading" spacing={2}>
        <Toggle label={label} isOn={value} onIsOnChange={onChange} modifiers={off} />
        {reason}
      </VStack>
    );
  }

  if (value !== undefined && 'options' in knob) {
    const options = knob.options as readonly (string | number)[];
    return (
      <VStack alignment="leading" spacing={2}>
        <Picker
          label={label}
          selection={value}
          onSelectionChange={onChange}
          modifiers={[pickerStyle(options.length <= SEGMENTS ? 'segmented' : 'menu'), ...off]}
        >
          {options.map((option) => (
            <Text key={option} modifiers={[tag(option)]}>
              {format(option)}
            </Text>
          ))}
        </Picker>
        {reason}
      </VStack>
    );
  }

  if (typeof value === 'number' && 'min' in knob) {
    const { min, max, step } = knob as Range;
    return (
      <VStack alignment="leading" spacing={4}>
        <HStack>
          <Text>{label}</Text>
          <Spacer />
          <Text modifiers={[monospacedDigit(), foregroundStyle(SECONDARY)]}>{format(value)}</Text>
        </HStack>
        <Slider
          value={value}
          min={min}
          max={max}
          step={step}
          onValueChange={onChange}
          modifiers={off}
        />
        {reason}
      </VStack>
    );
  }

  return null;
}

const styles = StyleSheet.create({
  // The sheet presents itself; its host takes no room
  host: { position: 'absolute', width: 0, height: 0, backgroundColor: colors.ground },
});
