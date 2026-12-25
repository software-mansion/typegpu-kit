/**
 * `@typegpu/kit` root entry.
 *
 * Specialist and platform modules live on dedicated subpaths:
 * - `@typegpu/kit/gltf` — glTF 2.0 / GLB model reader
 * - `@typegpu/kit/poses` — skeletal animation, blending clips on the GPU
 * - `@typegpu/kit/impostors` — octahedral billboard impostor baking and drawing
 * - `@typegpu/kit/splats` — 3D Gaussian splats, SOG v2/v3 and streamed multi-LOD rendering
 * - `@typegpu/kit/coroutines` — sequences that wait at `yield*` and go on in a later frame
 * - `@typegpu/kit/video` — video frame textures
 * - `@typegpu/kit/geometry` — procedural meshes and curves
 * - `@typegpu/kit/web`, `@typegpu/kit/native` — browser and React Native hosts, surfaces and input
 * - `@typegpu/kit/testing`, `@typegpu/kit/debug` — headless testing (`recordingRoot`) and GPU debug HUD
 */
export * as bindings from './bindings.ts';
export type { Part as BindingPart, Shareable, Shared as SharedBindings } from './bindings.ts';

export * as cameras from './cameras.ts';
export {
  Camera,
  type CpuView,
  type CustomCamera,
  type FlatCamera,
  type LayeredCamera,
  type OrbitCamera,
} from './cameras.ts';

export * as clock from './clock.ts';
export type { Cadence, FixedStep, Spring, VectorSpring } from './clock.ts';

export * as lists from './lists.ts';
export type { IndirectDrawer, Lists } from './lists.ts';

export * as frames from './frames.ts';
export type { Frame, Frames, LoopFrame, ManualFrames, Outcome } from './frames.ts';

export * as history from './history.ts';

export {
  byStage,
  unfilled,
  type Accept,
  type Checked,
  type Inject,
  type Injectable,
  type Produces,
} from './inject.ts';

export * as machines from './machines.ts';
export type { AnyDefinition, Definition, Running, State } from './machines.ts';

export { owner, type Cleanup, type Freeable, type Ownable, type Owner } from './owner.ts';

export { scope, type Scope } from './scope.ts';

export { memo } from './memo.ts';

export * as passes from './passes.ts';
export type { Drawing, Drawn, Output, Pass } from './passes.ts';

export * as picker from './picker.ts';
export type { Picker } from './picker.ts';

export * as pipelines from './pipelines.ts';
export type { Compile, Warmable } from './pipelines.ts';

export * as profiler from './profiler.ts';
export type { Profiler, Timer, Timing } from './profiler.ts';

export * as readback from './readback.ts';
export type { Counters, Readback } from './readback.ts';

export * as rows from './rows.ts';
export type { Each, List, Live, Slots } from './rows.ts';

export * as table from './table.ts';
export type { AnyTableDef, HistoryTable, RowId, RowOf, Table, TableDef } from './table.ts';

export * as grid from './grid.ts';
export type { Grid } from './grid.ts';

export * as workgroup from './workgroup.ts';
export type { Monoid } from './workgroup.ts';

export * as sorter from './sorter.ts';
export type { Sorter } from './sorter.ts';

export * as targets from './targets.ts';
export type {
  Depth,
  FixedSize,
  FloatTexture,
  Pair,
  Rendered,
  Resolution,
  SizeSource,
  Surface,
  Target,
  Targets,
} from './targets.ts';

export * as mipmaps from './mipmaps.ts';
export type { Mipmaps } from './mipmaps.ts';

export * as images from './images.ts';
export type { Baker, EncodedImage, Picture } from './images.ts';

export * as bloom from './post/bloom.ts';
export type { Bloom } from './post/bloom.ts';
export * as dof from './post/dof.ts';
export type { Dof, Gather } from './post/dof.ts';
export * as finish from './post/finish.ts';
export type { Exposure, Finish } from './post/finish.ts';
export * as post from './post/post.ts';
export type { Effect, Fxaa } from './post/post.ts';
export * as taa from './post/taa.ts';
export type { Taa } from './post/taa.ts';
export * as tone from './post/tone.ts';
export type { Tone } from './post/tone.ts';

export * as particles from './particles/particles.ts';
export { Particle, type Particles } from './particles/particles.ts';
export * as trails from './particles/trails.ts';
export type { Trails } from './particles/trails.ts';

export * as areaLights from './render/areaLights.ts';
export * as clips from './render/clips.ts';
export * as environment from './render/environment.ts';
export * as instances from './render/instances.ts';
export * as lighting from './render/lighting.ts';
export * as lines from './render/lines.ts';
export * as materials from './render/materials.ts';
export * as meshPool from './render/meshPool.ts';
export * as ao from './render/ao.ts';
export * as shading from './render/shading.ts';
export * as skies from './render/skies.ts';
export * as skins from './render/skins.ts';
export type { AreaLights } from './render/areaLights.ts';
export type { ChannelData, ClipData } from './render/clips.ts';
export type { Environment } from './render/environment.ts';
export type { Instances, Renderer } from './render/instances.ts';
export type { Lighting, PointShadow } from './render/lighting.ts';
export type { Lines } from './render/lines.ts';
export type { Mesh, MeshPool } from './render/meshPool.ts';
export type { Ao } from './render/ao.ts';
export type { JointData, SkinData } from './render/skins.ts';

export * as text from './text/text.ts';
export type {
  Baked,
  Font,
  FontData,
  GlyphData,
  Metrics,
  Place,
  TextSet,
  Typesetter,
} from './text/text.ts';
