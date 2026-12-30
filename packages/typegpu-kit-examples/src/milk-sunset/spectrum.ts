// Light as eight wavelengths: how the milk scatters each, and what the eye makes of them.
// No imports from TypeGPU, so the menu's swatches use the same numbers on the CPU

/** Wavelengths in nanometres, the first four in one vector and the last four in another. */
export const WAVELENGTHS = [430, 465, 495, 525, 560, 595, 630, 670] as const;

/** The wavelength at which the coefficients below are given. */
const GREEN = 550;
/** Colour temperature of the torch's filament, in kelvin. */
const FILAMENT = 5400;

/**
 * Casein micelles are far smaller than a wavelength and scatter as air does, by λ⁻⁴. Fat globules
 * are larger than one and scatter every colour much alike, mostly straight on.
 */
export const MICELLES = WAVELENGTHS.map((nm) => (GREEN / nm) ** 4);
export const GLOBULES = WAVELENGTHS.map((nm) => (GREEN / nm) ** 0.6);
/** What the liqueur under the horizon absorbs, an inky blue-green. */
export const LIQUEUR = [1.25, 0.95, 0.8, 0.85, 1.4, 2.4, 3.2, 3.6];

/** A lobe of the CIE 1931 observer, by Wyman, Sloan and Shirley's fit. */
const lobe = (nm: number, height: number, peak: number, below: number, above: number) => {
  const t = (nm - peak) * (nm < peak ? below : above);
  return height * Math.exp(-0.5 * t * t);
};
const observer = (nm: number) => [
  lobe(nm, 0.362, 442, 0.0624, 0.0374) +
    lobe(nm, 1.056, 599.8, 0.0264, 0.0323) +
    lobe(nm, -0.065, 501.1, 0.049, 0.0382),
  lobe(nm, 0.821, 568.8, 0.0213, 0.0247) + lobe(nm, 0.286, 530.9, 0.0613, 0.0322),
  lobe(nm, 1.217, 437, 0.0845, 0.0278) + lobe(nm, 0.681, 459, 0.0385, 0.0725),
];

/** Rows of linear sRGB from CIE XYZ. */
const TO_RGB = [
  [3.2406, -1.5372, -0.4986],
  [-0.9689, 1.8758, 0.0415],
  [0.0557, -0.204, 1.057],
];

/** Planck's law, up to a factor that `EYE` divides out. */
const planck = (nm: number) => nm ** -5 / (Math.exp(1.4388e7 / (nm * FILAMENT)) - 1);

/**
 * Linear sRGB for one unit of the torch's own light at each wavelength, balanced as a camera is, so
 * that the bare torch is white.
 */
export const EYE = (() => {
  const raw = WAVELENGTHS.map((nm) => {
    const xyz = observer(nm);
    return TO_RGB.map((row) => row.reduce((sum, k, i) => sum + k * xyz[i]!, 0) * planck(nm));
  });
  const white = [0, 1, 2].map((c) => raw.reduce((sum, rgb) => sum + rgb[c]!, 0));
  return raw.map((rgb) => rgb.map((v, c) => v / white[c]!));
})();

/** Linear sRGB of light with `power` at each wavelength. */
export const colorOf = (power: readonly number[]) =>
  [0, 1, 2].map((c) => power.reduce((sum, p, i) => sum + p * EYE[i]![c]!, 0));

/**
 * The light scattered once out of a straight beam, in a glass with `milk` optical depths of green
 * across it: what the menu paints its swatches with.
 */
export const skyThrough = (milk: number, fat: number) =>
  colorOf(
    WAVELENGTHS.map((_, i) => {
      const depth = milk * (MICELLES[i]! + fat * GLOBULES[i]!);
      return depth * Math.exp(-depth);
    }),
  );
