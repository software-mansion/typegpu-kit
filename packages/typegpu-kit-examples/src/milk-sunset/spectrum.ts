// Light as eight wavelengths: how the milk scatters each, and what the eye makes of them.
// No imports from TypeGPU, so the menu's swatches use the same numbers on the CPU

/** Wavelengths in nanometres, the first four in one vector and the last four in another. */
export const WAVELENGTHS = [430, 465, 495, 525, 560, 595, 630, 670] as const;

/** The wavelength at which the coefficients below are given. */
const GREEN = 550;
/** Colour temperatures in kelvin: the torch, and the white the camera is balanced for. */
const TORCH = 4700;
const CAMERA = 5600;

/**
 * Casein micelles are far smaller than a wavelength and scatter as air does, by λ⁻⁴. Fat globules
 * are larger than one and scatter every colour much alike, mostly straight on.
 */
export const MICELLES = WAVELENGTHS.map((nm) => (GREEN / nm) ** 4);
export const GLOBULES = WAVELENGTHS.map((nm) => (GREEN / nm) ** 0.6);
/**
 * Crème de violette, dissolved in the spirit, absorbs green and yellow a unit of path. Ozone does the
 * same to a real sky, whose blue it keeps from going green and its evenings from going brown.
 */
export const VIOLETTE = WAVELENGTHS.map((nm) => Math.exp(-(((nm - 562) / 48) ** 2)));
/** What the liqueur under the horizon absorbs, which leaves it an inky blue. */
export const LIQUEUR = [0.75, 0.62, 0.72, 1.15, 2.1, 2.9, 3.3, 3.5];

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

/** Planck's law against its own value in green. */
const planck = (nm: number, kelvin: number) => {
  const at = (l: number) => l ** -5 / (Math.exp(1.4388e7 / (l * kelvin)) - 1);
  return at(nm) / at(GREEN);
};

/**
 * Linear sRGB for one unit of the torch's own light at each wavelength, balanced as a camera is for
 * the room, so that the bare torch is a warm white.
 */
export const EYE = (() => {
  const lit = (kelvin: number) =>
    WAVELENGTHS.map((nm) => {
      const xyz = observer(nm);
      const power = planck(nm, kelvin);
      return TO_RGB.map((row) => row.reduce((sum, k, i) => sum + k * xyz[i]!, 0) * power);
    });
  const room = lit(CAMERA);
  const white = [0, 1, 2].map((c) => room.reduce((sum, rgb) => sum + rgb[c]!, 0));
  return lit(TORCH).map((rgb) => rgb.map((v, c) => v / white[c]!));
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
