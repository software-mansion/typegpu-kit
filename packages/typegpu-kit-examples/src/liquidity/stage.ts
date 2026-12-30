import { cameras, type CustomCamera, type Surface } from '@typegpu/kit';
import { hexToRgb, srgbToLinear } from '@typegpu/color';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { mat4 } from 'wgpu-matrix';

/** Linear colour of an sRGB hex code. */
export const hex = tgpu.comptime((code: string) => srgbToLinear(hexToRgb(code)));

/**
 * World size of the relief. The chart is its front face, in the plane z = 0: x is time, y is price.
 * The land goes away from the viewer to `DEPTH`, and widens by `FLARE` of its width a unit.
 */
export const WIDTH = 16;
export const DEPTH = 8;
export const FLARE = 0.1;
/** How far back the candles reach. */
export const CANDLE_DEPTH = 0.42;

export const UP = hex('#19d394');
export const DOWN = hex('#ff3b58');
export const AMBER = hex('#ffc24a');
export const NIGHT = hex('#0a0d14');

export const Stage = d.struct({
  eye: d.vec3f,
  time: d.f32,
  /** Where the world's origin lies on screen, in points from the top left. */
  origin: d.vec2f,
  /** World units a point spans in the plane of the chart. */
  scale: d.f32,
  pixelRatio: d.f32,
  /** The screen in points. */
  size: d.vec2f,
  /** Width of the order book in points, and how far it has slid away, 0 to 1. */
  book: d.f32,
  gone: d.f32,
  /** 0 while the chart is flat, 1 once it is a landscape. */
  lift: d.f32,
  /** Height of the support line, and 1 once it gave way. */
  support: d.f32,
  broken: d.f32,
  /** How far the crash has pulled the land down, 0 to 1. */
  crash: d.f32,
  /**
   * The whale: where it lies along the chart, the height of its middle, below `AWAY` while away,
   * whether it is stranded, and how far its eye is shut.
   */
  whale: d.vec4f,
  /** How scared whoever swims is, 0 to 1. */
  scared: d.f32,
  /** Brightness of the support line while it is held or alarmed. */
  hot: d.f32,
  /** The moon: world x and y in the plane of the chart, and its radius. */
  moon: d.vec3f,
  /** Points per design point: the interface grows on large screens. */
  unit: d.f32,
});

/** Where things are on screen, in points. `unit` scales the interface. */
export interface Layout {
  readonly width: number;
  readonly height: number;
  readonly unit: number;
  readonly tall: boolean;
  /** World units a point spans in the chart's plane. */
  readonly scale: number;
  /** The world's origin. */
  readonly origin: readonly [number, number];
  readonly book: number;
  readonly header: number;
  /** Rows under the chart: volume, then the keys. Each is top and bottom. */
  readonly volume: readonly [number, number];
  readonly buy: Box;
  readonly sell: Box;
  readonly field: Box | undefined;
  /** Height the eye rises to over the land. */
  readonly rise: number;
}

/** Left, top, width and height in points. */
export type Box = readonly [number, number, number, number];

export function layoutFor(width: number, height: number): Layout {
  const tall = width / height < 0.85;
  const fit = Math.min(width / 1280, height / 800);
  const unit = tall
    ? Math.min(Math.max(width / 390, 0.7), 2)
    : Math.min(Math.max(fit, Math.min(fit * 1.28, 0.4)), 3);
  const margin = 14 * unit;
  const keys = (tall ? 62 : 74) * unit;
  const keysTop = height - margin * (tall ? 2.2 : 1.2) - keys;
  const strip = (tall ? 58 : 64) * unit;
  const base = keysTop - margin - strip;
  // A phone looks at the right part of the chart, where the deepest dip is
  const seen = tall ? 7.4 : WIDTH;
  const scale = seen / width;
  const origin = [(seen - WIDTH / 2) / scale, base] as const;
  const field = tall ? 0 : width * 0.2;
  const left = margin + field;
  const key = (width - left - margin * 2) / 2;
  return {
    width,
    height,
    unit,
    tall,
    scale,
    origin,
    book: tall ? 0 : Math.round(116 * unit),
    header: 58 * unit,
    volume: [base, base + strip],
    buy: [left, keysTop, key, keys],
    sell: [left + key + margin, keysTop, key, keys],
    field: tall ? undefined : [margin, keysTop, field - margin, keys],
    rise: tall ? 12.5 : 11,
  };
}

/** Where the whale lies along the chart: further right on a phone, so it leaves room by its nose. */
const whaleAt = ({ tall }: Layout) => (tall ? 4.1 : 2.5);

/** Height of the whale's middle while it is under the ground. */
export const AWAY = -0.8;

/** Distances from the eye to the chart: far enough to look flat, and near. */
const FLAT = 420;
const NEAR = 11.5;

/** Where a point of the land lies on the grid, 0 to 1, from its world x and z. */
export const gridAt = (x: number, z: number) => {
  'use gpu';
  return d.vec2f(x / (1 - z * FLARE) / WIDTH + 0.5, -z / DEPTH);
};

/** World x and z of a point of the grid. */
export const landAt = (uv: d.v2f) => {
  'use gpu';
  const back = uv.y * DEPTH;
  return d.vec2f((uv.x - 0.5) * WIDTH * (1 + back * FLARE), -back);
};

/**
 * The screen as a window into the relief. The camera never turns: its lens shifts, so the plane
 * of the chart keeps its place on screen to the pixel while the eye climbs and the land behind it
 * comes into view.
 */
export function createStage(root: TgpuRoot, surface: Surface) {
  const uniform = root.createUniform(Stage);
  const camera: CustomCamera = cameras.custom(root);
  let layout = layoutFor(surface.width / surface.pixelRatio, surface.height / surface.pixelRatio);
  const eye = [0, 0, FLAT] as [number, number, number];
  const view = mat4.identity();
  const projection = mat4.identity();

  /** What the frame writes to the uniform, as numbers. */
  const state = {
    time: 0,
    gone: 0,
    lift: 0,
    support: 2.3,
    broken: 0,
    crash: 0,
    whaleX: whaleAt(layout),
    whaleUp: AWAY,
    stranded: 0,
    blink: 0,
    scared: 0,
    hot: 0,
    moon: [0, 0, 1] as [number, number, number],
  };

  return {
    uniform,
    camera,
    state,
    /** Drawing-buffer pixels a point. */
    get ratio() {
      return surface.pixelRatio;
    },
    get layout() {
      return layout;
    },
    fit() {
      layout = layoutFor(surface.width / surface.pixelRatio, surface.height / surface.pixelRatio);
      state.whaleX = whaleAt(layout);
    },
    /** World x and y in the chart's plane under a point of the surface. */
    chartAt(x: number, y: number): [number, number] {
      return [
        (x * layout.width - layout.origin[0]) * layout.scale,
        (layout.origin[1] - y * layout.height) * layout.scale,
      ];
    },
    /** Moves the eye by the state's `lift`, and `sway` sideways and up in world units. */
    look(sway: readonly [number, number]) {
      const { lift } = state;
      const { width, height, scale, origin, rise } = layout;
      const left = -origin[0] * scale;
      const right = (width - origin[0]) * scale;
      const top = origin[1] * scale;
      const bottom = (origin[1] - height) * scale;
      const middle = (left + right) / 2;
      eye[0] = middle + sway[0] * lift;
      eye[1] = 2.2 + (rise - 2.2) * lift + sway[1] * lift;
      eye[2] = 1 / (1 / FLAT + (1 / NEAR - 1 / FLAT) * lift);
      // It rises to stand on the right shoulder of the picture
      const radius = (right - left) * (layout.tall ? 0.13 : 0.075);
      state.moon = [
        left + (right - left) * 0.72,
        top * (layout.tall ? 0.74 : 0.8) - (1 - lift) ** 0.7 * 7.5,
        radius,
      ];
      const near = eye[2] * 0.4;
      const shrink = near / eye[2];
      mat4.translation([-eye[0], -eye[1], -eye[2]], view);
      mat4.frustum(
        (left - eye[0]) * shrink,
        (right - eye[0]) * shrink,
        (bottom - eye[1]) * shrink,
        (top - eye[1]) * shrink,
        near,
        eye[2] + 14,
        projection,
      );
      camera.write(view, projection);
      uniform.write({
        eye,
        time: state.time,
        origin: [...origin],
        scale,
        pixelRatio: surface.pixelRatio,
        size: [width, height],
        book: layout.book,
        gone: state.gone,
        lift,
        support: state.support,
        broken: state.broken,
        crash: state.crash,
        whale: [state.whaleX, state.whaleUp, state.stranded, state.blink],
        scared: state.scared,
        hot: state.hot,
        moon: state.moon,
        unit: layout.unit,
      });
    },
  };
}

export type StageView = ReturnType<typeof createStage>;

/** Depth state of what lies over or under everything. */
export const LAYER = { depthWriteEnabled: false, depthCompare: 'always' } as const;

/** Coverage of a pixel `thin` wide by a shape at signed distance `distance`. */
export const cover = (distance: number, thin: number) => {
  'use gpu';
  return std.saturate(0.5 - distance / thin);
};
