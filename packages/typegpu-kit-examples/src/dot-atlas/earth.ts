// Our own coastlines, drawn by hand in degrees east and north and rasterized into a small map

import { d, std, type TgpuRoot } from 'typegpu';

const WIDTH = 512;
const HEIGHT = 256;
/** Texels either side of a coast over which the map runs from sea to land. */
const COAST = 3;
/** Degrees north and east that face the front: all of Africa, with Europe above it. */
const FACING = { north: 7, east: 14 };
const [SINE, COSINE] = [Math.sin, Math.cos].map((f) => f((FACING.north * Math.PI) / 180));

/** Outlines as east, north pairs. Later outlines marked `sea` cut lakes and inland seas. */
const LAND: readonly (readonly number[])[] = [
  // Africa
  [
    -6, 35.8, 3, 36.9, 10, 37.3, 11, 33.5, 15.5, 32.2, 20, 31, 22, 32.8, 29, 31, 32.5, 31.2, 34,
    27.8, 37, 21.5, 39.5, 15.5, 43, 11.6, 51, 11.8, 47.5, 4.5, 41.5, -1.8, 39, -6, 40.7, -14.8, 35,
    -20, 35.3, -24, 32.8, -26.5, 31, -30, 26, -34, 19.5, -34.8, 17.5, -30.5, 14.5, -22.5, 12, -17,
    13.6, -11, 9.2, -1.5, 9.5, 3.8, 5, 5.2, -1, 5, -8, 4.4, -13, 8.8, -17.3, 14.6, -16.2, 20, -13.5,
    27.7, -9.8, 30.5,
  ],
  // Madagascar
  [49.3, -12, 50.3, -15.8, 47.3, -24.8, 44.5, -25, 43.6, -21.5, 44.6, -16.3],
  // Europe and Asia
  [
    -9, 37, -9.3, 43.2, -1.8, 43.5, -1.3, 46, -4.6, 48.4, 1.5, 50.3, 5, 53, 8.3, 54, 8.2, 57, 10.6,
    57.6, 10.8, 54.2, 14, 54, 19.5, 54.5, 21.2, 57.4, 24, 57.4, 23.6, 59.3, 30, 60, 22.5, 60.2,
    21.4, 62.8, 25.3, 65.2, 22, 65.7, 17.2, 61.6, 18.6, 60, 16.3, 56.7, 12.8, 55.5, 10.8, 59.2, 7,
    58, 5, 61, 11.5, 65, 16, 69, 25.5, 71, 32, 69.8, 41, 67, 33.5, 66.6, 37.5, 64, 44, 66.2, 45,
    68.3, 60, 69.2, 68.5, 72.8, 73, 69, 81, 73.4, 104, 77.5, 113, 73.8, 130, 71.2, 141, 72.7, 160,
    69.8, 180, 68.8, 180, 65, 171, 60.2, 163, 59.5, 162, 56, 156.8, 51.2, 156, 57, 163.5, 62, 155,
    59.3, 142.5, 59.2, 135.5, 54.6, 141, 52.5, 135, 43.5, 130.5, 42.4, 127.6, 39.6, 129.4, 36,
    126.4, 34.6, 126.4, 37.8, 121.8, 39, 118, 39, 122.4, 37, 119.3, 35, 121.8, 31.5, 120, 26.5,
    114.5, 22.5, 108.5, 21.6, 106, 19, 109, 12.5, 105, 8.8, 100.6, 13.4, 99.4, 9.5, 103.4, 4, 103.6,
    1.4, 101, 3, 98.3, 8.5, 97.7, 16.4, 94.3, 16, 91.5, 22.6, 87, 21.3, 80.2, 15.5, 79.8, 10.4,
    77.6, 8.1, 74.4, 14.5, 72.7, 21, 69, 22.3, 66.6, 25.2, 57.3, 25.8, 56.4, 27.1, 51.4, 28, 48.2,
    30, 50.2, 26.5, 51.6, 24.6, 56.2, 26, 59.6, 22.5, 55, 17, 45, 12.8, 42.8, 15, 39, 21.4, 35, 28,
    34.4, 31.5, 36, 36.6, 30.5, 36.5, 27.2, 37, 26.4, 40, 29.3, 41.1, 35, 42, 41.5, 41.4, 37.5, 45,
    39, 47.1, 35, 46.2, 33.5, 44.5, 30.7, 46.4, 28, 43.5, 28.6, 41.2, 24, 40.7, 23, 36.6, 21.4, 37,
    19.4, 41.5, 13.7, 45.5, 12.4, 44.4, 18.4, 40.2, 16, 38, 15.6, 40, 10.3, 43.5, 7, 43.5, 3.2, 43,
    -0.3, 39.2, -2.2, 36.8, -5.5, 36.1,
  ],
  // Great Britain, Ireland, Iceland, Sicily, Sardinia, Crete
  [
    -5.5, 50.1, 1.2, 51.2, 1.6, 52.8, -1.8, 55.3, -2, 57.6, -5, 58.6, -5.4, 55.2, -3, 54, -4.6,
    52.8,
  ],
  [-10, 51.7, -6.3, 52.2, -5.8, 54.6, -8.3, 55.2, -9.8, 53.6],
  [-22.5, 64, -18.5, 63.4, -13.8, 65, -16, 66.5, -22.5, 66.2],
  [12.5, 37.9, 15.5, 38.2, 15, 36.8],
  [8.2, 41, 9.7, 41, 9.5, 39.1, 8.4, 39],
  // Japan, Taiwan, Sri Lanka, Hainan, Sakhalin
  [
    130, 31.4, 132, 33.5, 135.6, 33.6, 140, 35.2, 142, 39.6, 145.5, 43.3, 141.8, 45.4, 140, 42,
    139.8, 39, 136.6, 37.2, 132, 35.4, 130, 33.6,
  ],
  [120.2, 23, 121.5, 25.2, 121, 22],
  [79.8, 8, 80.2, 9.7, 81.8, 7.4, 80.5, 6],
  [142, 46.1, 143.5, 49.3, 142.8, 54.3, 142, 51],
  // Sumatra, Java, Borneo, Sulawesi, New Guinea, the Philippines
  [95.4, 5.6, 98.6, 3.8, 104, -1.8, 106, -5.8, 102.3, -4, 98.7, 1.5],
  [105.3, -6.6, 110.8, -6.4, 114.4, -7.8, 114.3, -8.7, 108, -7.8],
  [109, 1.5, 111.5, 2.8, 117, 7, 119, 5, 117.6, 0.8, 116, -4, 110.2, -2.9],
  [119, -5.5, 119.5, 0.6, 125, 1.6, 120.5, 0.2, 123, -1, 121.4, -2, 122.5, -5],
  [131, -0.8, 135, -3.3, 141, -2.6, 147.8, -6, 150.7, -10.5, 143, -9, 138, -8.3, 133, -4],
  [120.3, 16, 121, 18.5, 122.3, 18.4, 121.7, 14.2, 126.2, 7.2, 122.2, 7, 123.5, 10.5],
  // Australia and Tasmania, New Zealand
  [
    114, -22, 122.2, -18, 129, -14.9, 132.6, -11.3, 136.8, -12.2, 135.6, -14.9, 140.8, -17.5, 142.4,
    -10.8, 146, -18.9, 153, -25.3, 152.6, -32, 150, -37.4, 146.3, -39, 140.4, -37.9, 138, -34,
    131.5, -31.5, 124, -33, 118, -35, 115.1, -34.3, 115.6, -31.6,
  ],
  [144.7, -40.8, 148.3, -40.9, 147, -43.5],
  [172.8, -34.5, 178.4, -37.7, 175, -41.6, 171, -46, 166.6, -46, 172.6, -40.6, 174.8, -38.8],
  // North and Central America
  [
    -168, 65.6, -156.6, 71.3, -128, 70, -115, 68.2, -95.5, 68.5, -94.6, 72, -86, 69.6, -81.5, 69.6,
    -87, 65, -94.5, 60.5, -92.4, 57, -82.3, 55.2, -80, 51.3, -78.6, 54.6, -77.4, 60, -77.8, 62.4,
    -69.6, 61, -64.6, 60.3, -61.5, 56.8, -55.7, 52.7, -60, 50.2, -66.4, 50.2, -64.5, 48.4, -61, 46,
    -65.8, 43.6, -70.2, 43.6, -70.5, 41.6, -74, 40.5, -76, 36, -81.2, 31.6, -80.2, 25.5, -82.8,
    28.4, -84.2, 30, -89.6, 30, -94.6, 29.4, -97.4, 26.8, -97.7, 22, -95.8, 18.8, -91, 18.6, -90.2,
    21.2, -87, 21.4, -88.6, 15.9, -83.4, 15, -83.6, 11, -79.8, 9.5, -77.4, 8.6, -80.2, 7.4, -83.6,
    8.6, -87.6, 12.8, -94, 16.1, -101.6, 17.6, -105.6, 20.4, -109.4, 26, -113, 31.2, -114.6, 31.6,
    -110, 24, -110, 22.9, -115, 28.6, -117.2, 32.8, -120.7, 34.6, -124.2, 40.3, -124, 47, -130,
    54.6, -136, 58.6, -146, 60.8, -152, 59.2, -164.6, 54.8, -157.6, 58.6, -165, 61.6,
  ],
  // Greenland, Baffin, Victoria, Ellesmere, Newfoundland, Cuba, Hispaniola
  [
    -44, 60, -51.4, 64, -54, 70, -68, 76, -60, 82, -34, 83.4, -19, 80, -21, 72.4, -24, 69.4, -38,
    65.8,
  ],
  [-65, 62, -73, 65, -72, 67.6, -90, 73.6, -78, 73.6, -62, 66.6],
  [-116, 69, -105, 69, -106, 73, -118, 72],
  [-88, 77, -76, 78.6, -64, 82.6, -90, 81.6],
  [-59, 47.8, -53, 47, -55.6, 51.4],
  [-84.6, 22, -80, 23, -74.6, 20.2, -78, 20.4],
  [-74.2, 18.6, -72, 19.9, -68.6, 18.6],
  // South America
  [
    -77.4, 8.6, -72, 12, -62, 10.6, -51.4, 4.4, -50, 0, -44, -2.6, -35.2, -5.4, -35, -9, -39, -13,
    -39.4, -18, -42, -22.8, -48.4, -26, -53.6, -33.8, -58.4, -34, -57.4, -38, -62.3, -39.4, -65.2,
    -43.6, -67.4, -46.4, -69, -52, -68.4, -55, -74.6, -51.6, -73.6, -40, -71.4, -30, -70.2, -18.4,
    -76.2, -14, -81.2, -6, -80, -2.6, -80, 0.8, -77.4, 4,
  ],
  // Antarctica
  [
    -180, -78, -150, -77, -120, -74, -100, -73, -76, -73, -58, -63.6, -62, -74, -40, -78, -20, -73,
    0, -70, 40, -69, 70, -68, 110, -66.4, 140, -67, 165, -71, 170, -78, 180, -78, 180, -90, -180,
    -90,
  ],
];
const SEA: readonly (readonly number[])[] = [
  // Caspian Sea, Great Lakes, Victoria
  [47.5, 45, 51.5, 46.8, 53, 45, 50.6, 40.4, 53.8, 37, 49.4, 37.6, 49.2, 41],
  [-92, 46.8, -85, 46.8, -84.6, 45.8, -87.4, 42, -86.4, 42, -84, 46, -80, 43.4, -79.4, 45, -84, 48],
  [31.8, -0.5, 34, 0.2, 33.4, -2.6, 32, -2.4],
];

/** Whether a point is inside an outline of east, north pairs. */
function inside(outline: readonly number[], east: number, north: number) {
  let within = false;
  for (let k = 0, last = outline.length - 2; k < outline.length; last = k, k += 2) {
    const [x, y, lastX, lastY] = [outline[k], outline[k + 1], outline[last], outline[last + 1]];
    if (y > north !== lastY > north && east < ((lastX - x) * (north - y)) / (lastY - y) + x) {
      within = !within;
    }
  }
  return within;
}

function rasterize() {
  const land = new Float32Array(WIDTH * HEIGHT);
  for (let y = 0; y < HEIGHT; y++) {
    const north = 90 - ((y + 0.5) / HEIGHT) * 180;
    const over = LAND.filter((outline) => outline.some((n, k) => k % 2 === 1 && n > north));
    for (let x = 0; x < WIDTH; x++) {
      const east = ((x + 0.5) / WIDTH) * 360 - 180;
      const dry = over.some((outline) => inside(outline, east, north));
      land[y * WIDTH + x] = dry && !SEA.some((lake) => inside(lake, east, north)) ? 1 : 0;
    }
  }
  return land;
}

/** Blurs the map along one axis, round the world east to west. */
function blur(map: Float32Array, dx: number, dy: number) {
  const out = new Float32Array(map.length);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      let sum = 0;
      let weights = 0;
      for (let k = -COAST; k <= COAST; k++) {
        const row = Math.min(Math.max(y + k * dy, 0), HEIGHT - 1);
        const weight = COAST + 1 - Math.abs(k);
        sum += map[row * WIDTH + ((x + k * dx + WIDTH) % WIDTH)] * weight;
        weights += weight;
      }
      out[y * WIDTH + x] = sum / weights;
    }
  }
  return out;
}

/** The map of the Earth, and how much of a direction's surroundings is land, from 0 to 1. */
export function createEarth(root: TgpuRoot) {
  const map = blur(blur(rasterize(), 1, 0), 0, 1);
  const texture = root
    .createTexture({ size: [WIDTH, HEIGHT], format: 'r8unorm' })
    .$usage('sampled');
  texture.write(Uint8Array.from(map, (share) => Math.round(share * 255)));
  const view = texture.createView();
  const sampler = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'repeat',
  });

  const landAt = (direction: d.v3f) => {
    'use gpu';
    const pole = direction.y * COSINE + direction.z * SINE;
    const equator = direction.z * COSINE - direction.y * SINE;
    const east = std.atan2(direction.x, equator) / (Math.PI * 2) + FACING.east / 360;
    const south = 0.5 - std.asin(std.clamp(pole, -1, 1)) / Math.PI;
    return std.textureSampleLevel(view.$, sampler.$, d.vec2f(east + 0.5, south), 0).x;
  };
  return { landAt };
}
