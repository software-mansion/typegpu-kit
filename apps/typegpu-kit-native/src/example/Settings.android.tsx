import {
  BottomSheet,
  Button,
  Column,
  FieldGroup,
  Host,
  Picker,
  Row,
  Slider,
  Spacer,
  Switch,
  Text,
} from '@expo/ui';
import { StyleSheet } from 'react-native';
import type { Knob, Range, Value } from 'typegpu-kit-examples/settings.ts';
import { colors } from '../theme.ts';
import { format, useSheet, type SettingsProps } from './sheet.ts';

const SECONDARY = { color: colors.muted } as const;

/** The example's settings as Material controls in a sheet over its canvas. */
export function Settings(props: SettingsProps) {
  const { title, open, onOpenChange, act, pick, filming, film } = props;
  const { values, change, knobs, folders, images, cameras, actions, readouts } = useSheet(props);

  return (
    <Host style={styles.host} colorScheme="dark" seedColor={colors.accent}>
      <BottomSheet
        isPresented={open}
        onDismiss={() => onOpenChange(false)}
        snapPoints={['half', 'full']}
      >
        <FieldGroup>
          {folders.map((folder) => (
            <FieldGroup.Section key={folder ?? ''} title={folder ?? title}>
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
            </FieldGroup.Section>
          ))}
          {actions.length + images.length + cameras.length > 0 ? (
            <FieldGroup.Section title="actions">
              {actions.map((name) => (
                <Button key={name} label={name} variant="text" onPress={() => act(name)} />
              ))}
              {images.map(([name, image]) => (
                <Button key={name} label={image.label} variant="text" onPress={() => pick(name)} />
              ))}
              {cameras.map(([name, camera]) => (
                <Button
                  key={name}
                  label={filming === name ? 'stop camera' : camera.label}
                  variant="text"
                  onPress={() => film(name)}
                />
              ))}
            </FieldGroup.Section>
          ) : null}
          {readouts.length > 0 ? (
            <FieldGroup.Section title="readouts">
              {readouts.map(([name, value]) => (
                <Row key={name}>
                  <Text>{name}</Text>
                  <Spacer flexible />
                  <Text textStyle={SECONDARY}>{format(value)}</Text>
                </Row>
              ))}
            </FieldGroup.Section>
          ) : null}
        </FieldGroup>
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
  const off = knob.disabled !== undefined;
  const reason = knob.disabled ? <Text textStyle={SECONDARY}>{knob.disabled}</Text> : null;

  if (typeof value === 'boolean') {
    return (
      <Column alignment="start" spacing={2}>
        <Switch label={label} value={value} onValueChange={onChange} disabled={off} />
        {reason}
      </Column>
    );
  }

  if (value !== undefined && 'options' in knob) {
    const options = knob.options as readonly (string | number)[];
    return (
      <Column alignment="start" spacing={2}>
        <Row alignment="center">
          <Text>{label}</Text>
          <Spacer flexible />
          <Picker selectedValue={value} onValueChange={onChange} enabled={!off}>
            {options.map((option) => (
              <Picker.Item key={option} label={format(option)} value={option} />
            ))}
          </Picker>
        </Row>
        {reason}
      </Column>
    );
  }

  if (typeof value === 'number' && 'min' in knob) {
    const { min, max, step } = knob as Range;
    return (
      <Column alignment="start" spacing={4}>
        <Row>
          <Text>{label}</Text>
          <Spacer flexible />
          <Text textStyle={SECONDARY}>{format(value)}</Text>
        </Row>
        <Slider
          value={value}
          min={min}
          max={max}
          step={step}
          onValueChange={onChange}
          disabled={off}
        />
        {reason}
      </Column>
    );
  }

  return null;
}

const styles = StyleSheet.create({
  // The sheet presents itself; its host takes no room
  host: { position: 'absolute', width: 0, height: 0, backgroundColor: colors.ground },
});
