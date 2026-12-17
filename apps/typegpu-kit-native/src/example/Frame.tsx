import { Host, Icon, type IconName } from '@expo/ui';
import { router } from 'expo-router';
import type { ReactNode } from 'react';
import { Image, Pressable, StyleSheet, Text, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import type { Example } from 'typegpu-kit-examples';
import { Veil } from '../chrome/Veil.tsx';
import { posterOf } from '../files.ts';
import { fonts } from '../fonts.ts';
import { colors } from '../theme.ts';

interface FrameProps {
  readonly example: Example;
  /** What the example is doing while it loads, then undefined once it is ready. */
  readonly status: string | undefined;
  /** Compilation progress from 0 to 1, shown as a bar under the status. */
  readonly progress: number | undefined;
  readonly error: Error | undefined;
  readonly onRestart: () => void;
  /** The bar over the top of the screen. */
  readonly bar: ReactNode;
  /** The canvas and what sits on it. */
  readonly children: ReactNode;
}

/** The canvas's surroundings: the veil until the example is ready, its error, and the top bar. */
export function Frame({ example, status, progress, error, onRestart, bar, children }: FrameProps) {
  const insets = useSafeAreaInsets();
  return (
    <View style={styles.screen}>
      {children}
      {error ? (
        <Failure example={example} error={error} onRestart={onRestart} />
      ) : (
        <Veil example={example} ready={status === undefined}>
          <View style={[styles.cover, { paddingBottom: insets.bottom + 40 }]} pointerEvents="none">
            <Text style={styles.status}>{status}</Text>
            {progress === undefined ? null : (
              <View style={styles.track}>
                <View style={[styles.fill, { width: `${progress * 100}%` }]} />
              </View>
            )}
          </View>
        </Veil>
      )}
      {bar}
    </View>
  );
}

interface FailureProps {
  readonly example: Example;
  readonly error: Error;
  readonly onRestart: () => void;
}

/** The error over the example's blurred poster, with a button that restarts it. */
function Failure({ example, error, onRestart }: FailureProps) {
  const poster = posterOf(example.key);
  return (
    <View style={styles.cover}>
      {poster !== undefined ? (
        <Image source={poster} style={styles.poster} blurRadius={6} resizeMode="cover" />
      ) : null}
      <View style={styles.dim} />
      <View style={styles.failure}>
        <Text style={styles.message}>{error.message}</Text>
        <Pressable onPress={onRestart} style={styles.restart}>
          <Text style={styles.restartText}>Restart</Text>
        </Pressable>
      </View>
    </View>
  );
}

interface TopBarProps {
  readonly title: string;
  readonly debugging: boolean;
  readonly onDebug: () => void;
  /** Toggles the settings sheet; without it the bar has no settings button. */
  readonly onSettings: (() => void) | undefined;
}

/** Back, the example's title, and the debug panel and settings toggles. */
export function TopBar({ title, debugging, onDebug, onSettings }: TopBarProps) {
  const insets = useSafeAreaInsets();
  return (
    <View
      style={[
        styles.bar,
        { top: insets.top + 4, left: insets.left + 12, right: insets.right + 12 },
      ]}
      pointerEvents="box-none"
    >
      <Chip icon={BACK} onPress={() => router.back()} label="Back" />
      <Text style={styles.title} numberOfLines={1}>
        {title}
      </Text>
      <Chip
        icon={DEBUG}
        on={debugging}
        onPress={onDebug}
        label={debugging ? 'Hide the GPU debug panel' : 'Show the GPU debug panel'}
      />
      {onSettings ? <Chip icon={MORE} onPress={onSettings} label="Settings" /> : null}
    </View>
  );
}

const BACK = Icon.select({
  ios: 'chevron.left',
  android: import('@expo/material-symbols/chevron_left.xml'),
});
const DEBUG = Icon.select({
  ios: 'chart.bar.xaxis',
  android: import('@expo/material-symbols/bar_chart.xml'),
});
export const MORE = Icon.select({
  ios: 'ellipsis',
  android: import('@expo/material-symbols/more_horiz.xml'),
});

interface ChipProps {
  /** An SF Symbol on iOS, a Material Symbol on Android. */
  readonly icon: IconName;
  readonly onPress: () => void;
  /** Outlines the chip in the accent. Default false. */
  readonly on?: boolean;
  /** What a screen reader says. */
  readonly label: string;
}

/** A round button in the top bar, showing its icon natively. */
export function Chip({ icon, onPress, on = false, label }: ChipProps) {
  return (
    <Pressable
      onPress={onPress}
      hitSlop={12}
      style={[styles.chip, on && styles.chipOn]}
      accessibilityRole="button"
      accessibilityLabel={label}
    >
      <View pointerEvents="none">
        <Host matchContents>
          <Icon name={icon} size={17} color={colors.text} />
        </Host>
      </View>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: '#000' },
  cover: { ...StyleSheet.absoluteFill, alignItems: 'center', justifyContent: 'center' },
  poster: { ...StyleSheet.absoluteFill, width: undefined, height: undefined },
  dim: { ...StyleSheet.absoluteFill, backgroundColor: 'rgba(10, 13, 18, 0.55)' },
  status: { ...fonts.mono, color: colors.text2, fontSize: 13, letterSpacing: 0.5 },
  track: {
    width: 120,
    height: 2,
    marginTop: 10,
    borderRadius: 1,
    overflow: 'hidden',
    backgroundColor: colors.ruleStrong,
  },
  fill: { height: '100%', backgroundColor: colors.accent },
  failure: { alignItems: 'center', gap: 16, padding: 32 },
  message: { color: colors.exception, fontSize: 15, textAlign: 'center' },
  restart: {
    paddingHorizontal: 20,
    paddingVertical: 10,
    borderRadius: 999,
    borderWidth: 1,
    borderColor: colors.ruleStrong,
    backgroundColor: colors.ground3,
  },
  restartText: { color: colors.link, fontSize: 15, fontWeight: '600' },
  bar: {
    position: 'absolute',
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
  },
  title: { ...fonts.display, flex: 1, color: colors.text, fontSize: 17 },
  chip: {
    width: 40,
    height: 40,
    borderRadius: 20,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: 'rgba(20, 24, 31, 0.72)',
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: colors.ruleStrong,
  },
  chipOn: { borderColor: colors.accent },
});
