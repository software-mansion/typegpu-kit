import { Pressable, StyleSheet, Text, View } from 'react-native';
import Animated, { FadeOut } from 'react-native-reanimated';
import { setPreferences, useSettings, type Preferences } from '../preferences.ts';
import { colors } from '../theme.ts';

/** Milliseconds the ask takes to fade once answered. */
const FADE = 250;

/**
 * Asks once which frame rate scenes run at, in the gallery's banner. 60 is already on; a pill
 * saves the answer. Shows only on a display above 60 Hz, and waits while Low Power Mode is on.
 */
export function Ask() {
  const { asked, offersRate, lowPower, displayRate } = useSettings();
  if (asked || !offersRate || lowPower) return null;

  return (
    <Animated.View exiting={FadeOut.duration(FADE)} style={styles.ask}>
      <Text style={styles.text}>
        {`Stick with 60 fps to save battery and keep the phone cool. ${displayRate} is smoother and eats battery. Change it later under ⋯.`}
      </Text>
      <View style={styles.pills}>
        <Pill
          label="Keep 60 fps"
          spoken="Keep 60 frames per second"
          keep
          onPress={() => answer('60')}
        />
        <Pill
          label={`Use ${displayRate} fps`}
          spoken={`Use ${displayRate} frames per second`}
          onPress={() => answer('display')}
        />
      </View>
    </Animated.View>
  );
}

const answer = (rate: Preferences['rate']) => setPreferences({ rate, asked: true });

interface PillProps {
  readonly label: string;
  readonly spoken: string;
  /** Marks the choice already on. Default false. */
  readonly keep?: boolean;
  readonly onPress: () => void;
}

function Pill({ label, spoken, keep = false, onPress }: PillProps) {
  return (
    <Pressable
      onPress={onPress}
      accessibilityRole="button"
      accessibilityLabel={spoken}
      style={({ pressed }) => [styles.pill, keep && styles.keep, pressed && styles.pressed]}
    >
      <Text style={styles.label}>{label}</Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  ask: { marginTop: 18, marginBottom: 14, maxWidth: 520 },
  text: { color: colors.text2, fontSize: 15, lineHeight: 21 },
  pills: { flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 14 },
  pill: {
    flexGrow: 1,
    flexBasis: 140,
    minHeight: 44,
    paddingHorizontal: 16,
    borderRadius: 22,
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 1,
    borderColor: colors.ruleStrong,
    backgroundColor: colors.ground3,
  },
  keep: { borderColor: colors.accent, backgroundColor: '#1d2843' },
  pressed: { opacity: 0.72 },
  label: { color: colors.text, fontSize: 15, fontWeight: '600' },
});
