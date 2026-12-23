import { d, isTexture, type TgpuRoot, type TgpuCommandEncoder, type TgpuTexture } from 'typegpu';
import { share, type Shared, type Shareable } from './bindings.ts';
import { encoderOf, type Frame } from './frames.ts';
import type { Accept, Produces } from './inject.ts';
import { textureOfView, type Attachable, type SizeSource, type Spec } from './targets.ts';
import type {
  AttachmentRef,
  BeginOptions,
  Output,
  OutputKind,
  Plan,
  Screen,
  Write,
} from './passes.ts';
import { recordOf } from './passShaders.ts';

export const token = /* @__PURE__ */ Symbol('output');
const FITTED = /* @__PURE__ */ Symbol.for('typegpu-kit:target-fitted');
export interface TargetHandle extends Produces<TgpuTexture> {
  readonly name: string;
  readonly spec: Spec;
  readonly format: GPUTextureFormat;
  readonly region: SizeSource;
  readonly [FITTED]?: () => boolean;
}

type Candidate = TargetHandle | ((...args: never[]) => unknown);
type Extra = NonNullable<Plan['outputs']>[string];
type ExtraInput = Omit<Extra, 'target' | 'resolve'> & {
  readonly target: Candidate;
  readonly resolve?: Candidate | Screen;
};
export type Input = {
  readonly color?: Candidate | Screen | undefined;
  readonly resolve?: Candidate | Screen | undefined;
  readonly depth?: Candidate | undefined;
  readonly depthTest?: Candidate | undefined;
  readonly outputs?: Readonly<Record<string, ExtraInput>> | undefined;
  readonly shared?: Shared | readonly (Shareable | Candidate)[] | undefined;
};
type Check<T, Depth extends boolean> = [T] extends [never]
  ? never
  : Candidate extends T
    ? never
    : T extends (...args: never[]) => unknown
      ? 'Pass a target instead of a function'
      : T extends TargetHandle
        ? T['spec'] extends { render: false }
          ? 'a storage-only target is not an attachment'
          : T['format'] extends `depth${string}` | 'stencil8'
            ? Depth extends true
              ? never
              : 'color needs a color format'
            : Depth extends true
              ? GPUTextureFormat extends T['format']
                ? never
                : 'depth needs a depth format'
              : never
        : never;
type FormatKind<F> = GPUTextureFormat extends F
  ? OutputKind
  : F extends `${string}uint`
    ? 'uint'
    : F extends `${string}sint`
      ? 'sint'
      : 'float';
type CheckWrite<W, Target> = Target extends TargetHandle
  ? W extends Output<never, never, infer K>
    ? OutputKind extends K
      ? never
      : K extends FormatKind<Target['format']>
        ? never
        : `output writes ${K} values, but target format is ${Target['format']}`
    : never
  : never;
type CheckedExtra<T> = {
  readonly [K in keyof T]: K extends 'target' | 'resolve'
    ? Accept<T[K], Check<T[K], false>>
    : K extends 'write'
      ? T extends { readonly target: infer Target }
        ? Accept<T[K], CheckWrite<T[K], Target>>
        : T[K]
      : K extends keyof Extra
        ? T[K]
        : `${K & string} is not an option here`;
};
type CheckedParts<T> = T extends readonly unknown[]
  ? {
      readonly [I in keyof T]: Accept<
        T[I],
        T[I] extends Shareable ? never : "add `sampled: true` to this target's spec"
      >;
    }
  : T;
export type Safe<A, _P = Plan> = {
  readonly [K in keyof A]: K extends 'color' | 'resolve'
    ? Accept<A[K], Check<A[K], false>>
    : K extends 'depth' | 'depthTest'
      ? Accept<
          A[K],
          K extends 'depthTest'
            ? A extends { depth: unknown }
              ? 'choose depth or depthTest'
              : Check<A[K], true>
            : Check<A[K], true>
        >
      : K extends 'outputs'
        ? { readonly [O in keyof A[K]]: CheckedExtra<A[K][O]> }
        : K extends 'shared'
          ? CheckedParts<A[K]>
          : K extends keyof Plan
            ? Plan[K]
            : `${K & string} is not an option here`;
};

const screen = (target: AttachmentRef): target is Screen => !('spec' in target);
const size = (target: AttachmentRef) => (screen(target) ? target : target.region);
const samplesOf = (target: AttachmentRef) => (screen(target) ? 1 : (target.spec.samples ?? 1));
const layersOf = (target: AttachmentRef) => (screen(target) ? 1 : (target.spec.layers ?? 1));
const storeOf = (target: AttachmentRef): GPUStoreOp =>
  !screen(target) && target.transient ? 'discard' : 'store';
const schemaOf = (format: GPUTextureFormat) =>
  format.endsWith('uint') ? d.vec4u : format.endsWith('sint') ? d.vec4i : d.vec4f;
const formatKind = (format: GPUTextureFormat): OutputKind =>
  format.endsWith('uint') ? 'uint' : format.endsWith('sint') ? 'sint' : 'float';
const schemaKind = (type: string): OutputKind =>
  type === 'u32' || type.endsWith('u')
    ? 'uint'
    : type === 'i32' || type.endsWith('i')
      ? 'sint'
      : 'float';
const unfitted = () =>
  new Error(
    'The targets do not match the size or resolution they follow. Call `fit()` on the set once a frame, before recording into it.',
  );
const view = (target: AttachmentRef, frame: Frame | undefined, at: number) =>
  screen(target) ? target.view(frame!) : target.layers[at];

function check(target: AttachmentRef, depth = false) {
  if (typeof target !== 'object' || !target || !('format' in target))
    throw new Error('passes: pass the attachment handle directly.');
  if (!screen(target) && target.spec.render === false)
    throw new Error(`passes: storage-only target '${target.name}' cannot be attached.`);
  if ((target.format.startsWith('depth') || target.format === 'stencil8') !== depth)
    throw new Error(
      `passes: expected a ${depth ? 'depth' : 'color'} format, got ${target.format}.`,
    );
}
function checkSizes(all: readonly AttachmentRef[]) {
  const first = all[0];
  const width = screen(first) ? first.width : first.output.props.size[0];
  const height = screen(first) ? first.height : first.output.props.size[1];
  const active = size(first);
  for (const target of all) {
    const w = screen(target) ? target.width : target.output.props.size[0];
    const h = screen(target) ? target.height : target.output.props.size[1];
    if (w !== width || h !== height)
      throw new Error(
        `passes: attachments must match in size, got ${width}×${height} and ${w}×${h}.`,
      );
    if (size(target).width !== active.width || size(target).height !== active.height)
      throw new Error('passes: attachment active regions must match.');
  }
  return active.width < width || active.height < height;
}

function groupFor(
  root: TgpuRoot,
  shared: Shared,
  writable: readonly (TargetHandle & Attachable)[],
  at: number,
) {
  const snapshot = shared.resolve();
  for (const target of writable) {
    const raw = root.unwrap(target.output);
    const layer = target.layers[at];
    for (const value of snapshot) {
      if (
        value === raw ||
        value === layer ||
        (isTexture(value) && root.unwrap(value) === raw) ||
        (typeof value === 'object' &&
          value !== null &&
          textureOfView(value as GPUTextureView) === raw)
      ) {
        throw new Error(`passes: writable attachment '${target.name}' is also in shared.`);
      }
    }
  }
  return shared.groupFor(snapshot);
}

function load(clear: NonNullable<BeginOptions['clear']>, target: AttachmentRef): GPULoadOp {
  if (clear === true || (clear !== false && clear.includes(target))) return 'clear';
  if (storeOf(target) === 'discard')
    throw new Error('passes: cannot load a transient target. Set transient: false to preserve it.');
  return 'load';
}

export type Layout = ReturnType<typeof normalize>;
export function normalize(root: TgpuRoot, plan: Plan) {
  const { color, outputs = {}, depthTest, camera, label } = plan;
  if (
    camera?.reversed !== undefined &&
    plan.reversed !== undefined &&
    camera.reversed !== plan.reversed
  )
    throw new Error('passes: reversed disagrees with camera.reversed.');
  const reversed = plan.reversed ?? camera?.reversed ?? false;
  const depthCompare = plan.depthCompare ?? (reversed ? 'greater' : 'less');
  const depthClear = plan.depthClear ?? (reversed ? 0 : 1);
  const bias = { constant: plan.bias?.constant ?? 0, slope: plan.bias?.slope ?? 0 };
  if (plan.depth && depthTest) throw new Error('passes: choose depth or depthTest.');
  if (plan.resolve && !color) throw new Error('passes: resolve requires color.');
  const deep = plan.depth ?? depthTest;
  if (deep) check(deep, true);
  if (depthTest?.transient)
    throw new Error('passes: depthTest cannot load a transient attachment.');
  const depth = deep && { name: deep.name, format: deep.format, readOnly: !!depthTest };
  const all: AttachmentRef[] = [];
  const clearable = new Set<AttachmentRef>();
  function attach(
    key: string,
    target: AttachmentRef,
    resolve: AttachmentRef | undefined,
    clear: readonly [number, number, number, number] | GPUColor | undefined,
    write?: Write,
    blend?: GPUBlendState,
  ) {
    check(target);
    all.push(target);
    clearable.add(target);
    if (resolve) {
      check(resolve);
      if (samplesOf(target) === 1) throw new Error(`passes: '${key}' is not multisampled.`);
      if (samplesOf(resolve) !== 1 || layersOf(resolve) !== 1 || storeOf(resolve) === 'discard')
        throw new Error(
          'passes: resolve needs a persistent single-sample, single-layer destination.',
        );
      if (target.format !== resolve.format)
        throw new Error('passes: resolve destination must have the same format.');
      all.push(resolve);
    }
    const writer = write && recordOf(write);
    if (writer) {
      const actual = schemaKind(writer.schema.type);
      const expected = formatKind(target.format);
      if (actual !== expected) {
        throw new Error(
          `passes: output '${key}' writes ${actual} values into ${target.format}, which holds ${expected}.`,
        );
      }
    }
    return {
      key,
      primary: key === 'color',
      target,
      resolve,
      format: target.format,
      schema: schemaOf(target.format),
      write: writer,
      blend,
      clear: clear ?? writer?.clear ?? [0, 0, 0, 0],
    };
  }
  const attachments = color ? [attach('color', color, plan.resolve, plan.clearColor)] : [];
  for (const [key, extra] of Object.entries(outputs)) {
    if (
      !/^[A-Za-z_][A-Za-z0-9_]*$/.test(key) ||
      ['color', 'fragDepth', 'sampleMask', '__proto__'].includes(key)
    )
      throw new Error(`passes: invalid output name '${key}'.`);
    attachments.push(
      attach(key, extra.target, extra.resolve, extra.clearColor, extra.write, extra.blend),
    );
  }
  if (deep) {
    all.push(deep);
    if (!depthTest) clearable.add(deep);
  }
  if (!all.length) throw new Error('passes: supply at least one attachment.');
  if (new Set(all).size !== all.length) throw new Error('passes: duplicate attachment.');
  const first = all[0];
  const region = size(first);
  const samples = samplesOf(first);
  const layers = layersOf(first);
  for (const target of [...clearable, ...(depthTest ? [depthTest] : [])]) {
    if (samplesOf(target) !== samples)
      throw new Error('passes: attachments require the same sample count.');
    if (layersOf(target) !== layers)
      throw new Error('passes: attachments require the same layers.');
  }
  // Unfitted handles have no backing yet. Recheck every extent after acquiring surfaces.
  const targets = all.filter((target): target is TargetHandle & Attachable => !screen(target));
  if (targets.length && targets.every((target) => target.region.width > 0)) checkSizes(targets);
  const framed = all.length !== targets.length;
  const writable = targets.filter((target) => target !== depthTest);
  const parts = plan.shared;
  const shared =
    parts && ('resolve' in parts ? parts : parts.length ? share(root, parts) : undefined);
  const writers = Object.fromEntries(
    attachments.filter((a) => !a.primary).map((a) => [a.key, a.write]),
  );
  const refs = Object.fromEntries(Object.keys(outputs).map((key) => [key, { [token]: key }]));
  const out = attachments.length
    ? Object.fromEntries(attachments.map((a) => [a.key, a.schema]))
    : undefined;
  const state = {
    ...(out && {
      targets: Object.fromEntries(
        attachments.map(({ key, format, write, blend = write?.blend }) => [
          key,
          { format, ...(blend && { blend }) },
        ]),
      ),
    }),
    ...(deep && {
      depthStencil: {
        format: deep.format,
        depthCompare,
        depthWriteEnabled: !depthTest,
        ...(bias.constant && { depthBias: bias.constant }),
        ...(bias.slope && { depthBiasSlopeScale: bias.slope }),
      },
    }),
    ...(samples > 1 && { multisample: { count: samples } }),
  };
  const labels = Array.from({ length: layers }, (_, at) =>
    label && layers > 1 ? `${label} ${at}` : label,
  );
  function open(
    target: Frame | TgpuCommandEncoder,
    clear: NonNullable<BeginOptions['clear']>,
    at: number,
    timestampWrites: GPURenderPassTimestampWrites | undefined,
  ) {
    if (!Number.isInteger(at) || at < 0 || at >= layers)
      throw new RangeError(`passes: cannot draw layer ${at} of ${layers}.`);
    const frame = 'encoder' in target ? target : undefined;
    if (framed && !frame) throw new Error('passes: a surface requires begin(frame).');
    if (typeof clear !== 'boolean')
      for (const ref of clear)
        if (!clearable.has(ref))
          throw new Error(
            'passes: clear requires a writable attachment of this pass, excluding depthTest and resolves.',
          );
    const colorAttachments = attachments.map((a) => ({
      view: view(a.target, frame, at),
      ...(a.resolve && { resolveTarget: view(a.resolve, frame, at) }),
      loadOp: load(clear, a.target),
      storeOp: storeOf(a.target),
      clearValue: a.clear,
    }));
    const stencil = deep?.format.includes('stencil');
    const depthStencilAttachment = deep && {
      view: deep.layers[at],
      ...(depthTest
        ? { depthReadOnly: true, ...(stencil && { stencilReadOnly: true }) }
        : {
            ...(deep.format !== 'stencil8' && {
              depthLoadOp: load(clear, deep),
              depthStoreOp: storeOf(deep),
              depthClearValue: depthClear,
            }),
            ...(stencil && {
              stencilLoadOp: load(clear, deep),
              stencilStoreOp: storeOf(deep),
              stencilClearValue: plan.stencilClear ?? 0,
            }),
          }),
    };
    // Acquiring a surface can commit a resize.
    for (const each of targets) {
      if (each[FITTED]?.() === false) throw unfitted();
    }
    const cropped = checkSizes(all);
    const group = shared && groupFor(root, shared, writable, at);
    const begun = encoderOf(target).beginRenderPass({
      label: labels[at],
      colorAttachments,
      ...(depthStencilAttachment && { depthStencilAttachment }),
      ...(timestampWrites && { timestampWrites }),
    });
    if (cropped) {
      begun.setViewport(0, 0, region.width, region.height, 0, 1);
      begun.setScissorRect(0, 0, region.width, region.height);
    }
    if (shared && group) begun.setBindGroup(shared.layout, group);
    return begun;
  }
  return {
    root,
    plan,
    color,
    depth,
    depthCompare,
    bias,
    reversed,
    attachments,
    region,
    samples,
    layers,
    shared,
    writers,
    refs,
    out,
    state,
    open,
  };
}
