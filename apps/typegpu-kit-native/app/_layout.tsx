import { useFonts } from 'expo-font';
import { DarkTheme, Stack, ThemeProvider } from 'expo-router';
import { StatusBar } from 'expo-status-bar';
import { StyleSheet } from 'react-native';
import { GestureHandlerRootView } from 'react-native-gesture-handler';
import { SafeAreaProvider } from 'react-native-safe-area-context';
import { GpuGate } from '../src/gpu.tsx';
import { DISPLAY } from '../src/fonts.ts';
import { colors } from '../src/theme.ts';

export default function Layout() {
  const [loaded] = useFonts({
    [DISPLAY]: require('@typegpu/kit/fonts/InterDisplay-SemiBold.ttf') as number,
  });
  if (!loaded) return null;

  return (
    <SafeAreaProvider>
      <GestureHandlerRootView style={styles.fill}>
        <StatusBar style="light" />
        <GpuGate>
          <ThemeProvider value={theme}>
            <Stack screenOptions={{ headerShown: false }} />
          </ThemeProvider>
        </GpuGate>
      </GestureHandlerRootView>
    </SafeAreaProvider>
  );
}

// The stack paints screens and, on iOS 26, the corners around them in transitions
const theme = { ...DarkTheme, colors: { ...DarkTheme.colors, background: colors.ground } };

const styles = StyleSheet.create({
  fill: { flex: 1, backgroundColor: colors.ground },
});
