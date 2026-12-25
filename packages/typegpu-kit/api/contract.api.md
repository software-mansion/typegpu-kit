# The contract

Snapshot of the kit's core protocol declarations, checked by `tests/contract.test.ts`.
Update with `pnpm vitest run --project='!*(gpu)' -u packages/typegpu-kit/tests/contract.test.ts`.

## frames.ts

```ts
export interface Frames extends Disposable {
    run(seconds: number): boolean;
    readonly seconds: number | undefined;
    destroy(): void;
}

export interface ManualFrames {
    begin(encoder: TgpuCommandEncoder, seconds: number): Frame;
    settle(frame: Frame, outcome: Outcome): void;
}

export declare function create(root: TgpuRoot, record: (frame: LoopFrame) => void): Frames;

export declare function manual(): ManualFrames;

export declare const encoderOf: (target: Frame | TgpuCommandEncoder) => TgpuCommandEncoder;

export declare const dtOf: (target: Frame | TgpuCommandEncoder, dt?: number) => number;

export declare function onSettle(target: Frame | TgpuCommandEncoder, callback: (outcome: Outcome) => void): void;

export interface Frame {
    readonly encoder: TgpuCommandEncoder;
    readonly time: number;
    readonly dt: number;
    readonly index: number;
    afterSubmit(callback: () => void): void;
    onSettle(callback: (outcome: Outcome) => void): void;
    with(options: {
        dt: number;
    }): Frame;
}

export interface LoopFrame extends Frame {
    with(options: {
        dt: number;
    }): LoopFrame;
    submit(): void;
}

export type Outcome = 'submitted' | 'discarded';
```

## owner.ts

```ts
export interface Owner extends Disposable {
    <T extends Ownable | undefined>(item: T): T;
    readonly destroyed: boolean;
    readonly warmables: readonly Warmable[];
    usable(): void;
    destroy(): void;
}

export declare function owner(message?: string): Owner;
```

## inject.ts

```ts
export type Inject = (cfg: Configurable) => Configurable;

export interface Injectable {
    inject(): Inject;
}

export declare const byStage: <T extends d.AnyWgslData>(buffer: TgpuBuffer<T> & StorageFlag) => TgpuAccessor.In<T>;

export declare const unfilled: (what: string, instance: string, origin: string) => () => never;

export type Checked<O, S> = O extends S ? O extends KnownOptions<O, S> ? O : KnownOptions<O, S> : S;

type KnownOptions<T, S> = {
    readonly [K in keyof T]: K extends KeysOf<NonNullable<S>> ? Known<T[K], PropOf<NonNullable<S>, K>> : `${K & string} is not an option here`;
};

export type Accept<T, E> = [E] extends [never] ? T : E;

export interface Produces<T> {
    readonly output: T;
}
```

## passes.ts

```ts
export interface Pass<O extends Outputs = Record<never, never>> extends Injectable, Disposable {
    readonly outputs: O;
    readonly state: PassState;
    readonly layers: number;
    readonly reversed: boolean;
    readonly biased: boolean;
    readonly region: SizeSource;
    active(layer?: number): boolean;
    inject(): Inject;
    pipe(fill: Inject): Pass<O>;
    pipeline<V extends VertexStruct, P extends Pixel>(shaders: Shaders<V, P>): TgpuRenderPipeline;
    add(...drawings: ((pass: Pass<O>) => Drawn)[]): void;
    remove(drawing: (pass: Pass<O>) => Drawn): void;
    initAsync(compile?: pipelines.Compile): Promise<void>;
    record(frame: Frame | TgpuCommandEncoder, options?: RecordOptions<O>): void;
    prepare(pass: TgpuComputePass, drawing: (pass: Pass<O>) => Drawn, layer?: number): void;
    begin(frame: Frame | TgpuCommandEncoder, options?: BeginOptions): TgpuRenderPass;
    draw(pass: TgpuRenderCommands, drawing: (pass: Pass<O>) => Drawn, layer?: number): void;
    destroy(): void;
}

export interface Plan<O extends Outputs = Outputs> {
    readonly color?: ColorTarget | Screen;
    readonly resolve?: ColorTarget | Screen;
    readonly clearColor?: ClearColor;
    readonly depth?: DepthTarget;
    readonly depthReadOnly?: boolean;
    readonly motion?: ColorTarget;
    readonly outputs?: O & {
        readonly [K in 'color' | 'motion']?: never;
    };
    readonly camera?: View;
    readonly shared?: readonly bindings.Shareable[];
    readonly jitter?: (position: d.v4f) => d.v4f;
    readonly bias?: {
        readonly constant?: number;
        readonly slope?: number;
    };
    readonly active?: (layer: number) => boolean;
    readonly label?: string;
}

export interface PassState {
    readonly targets?: Record<string, GPUColorTargetState>;
    readonly depthStencil?: GPUDepthStencilState;
    readonly multisample?: GPUMultisampleState;
}

export type Drawing<X = never, P = Unsaid<X>> = (pass: Pass<Outputs<X, P>>) => Drawn;

export interface Fillable<X = never, P = Unsaid<X>> extends Drawing<X, P> {
    pipe(fill: Inject): this;
}

export interface Drawn {
    prepare?(pass: TgpuComputePass): void;
    draw(pass: TgpuRenderCommands, layer: number): void;
    initAsync(compile?: pipelines.Compile): Promise<void>;
    destroy?(): void;
}

export interface Output<X = never, P = Unsaid<X>> {
    readonly target: ColorTarget;
    readonly write?: (color: d.v4f, vertex: X, pixel: P) => d.v4f | d.v4u | d.v4i;
    readonly resolve?: ColorTarget;
    readonly blend?: GPUBlendState;
    readonly clearColor?: ClearColor;
}
```

## cameras.ts

```ts
export interface View extends Injectable {
    readonly reversed?: boolean;
    readonly layers?: number;
}

export declare const current: TgpuAccessor<d.WgslStruct<{
    viewProjection: d.Mat4x4f;
    position: d.Vec3f;
    right: d.Vec3f;
    up: d.Vec3f;
}>>;

export declare const project: TgpuSlot<(world: d.v3f) => d.v4f>;

export declare const Camera: d.WgslStruct<{
    viewProjection: d.Mat4x4f;
    position: d.Vec3f;
    right: d.Vec3f;
    up: d.Vec3f;
}>;
export type Camera = d.InferGPU<typeof Camera>;
```

## targets.ts

```ts
export type FloatTexture = TgpuTexture<{
    size: readonly number[];
    format: FloatFormat;
    sampleCount?: 1;
}> & SampledFlag;

export type Rendered = Produces<FloatTexture> & {
    readonly region?: SizeSource | undefined;
    readonly radiance?: ((texel: d.v4f) => d.v3f) | undefined;
};

export interface Surface extends SizeSource, Disposable {
    readonly format: ColorFormat;
    readonly width: number;
    readonly height: number;
    readonly pixelRatio: number;
    view(frame: Frame): GPUTextureView;
    destroy(): void;
}
```

## post/post.ts

```ts
export type Pixel = (color: d.v4f, uv: d.v2f) => d.v4f;
```

## rows.ts

```ts
export interface Live {
    readonly capacity: number;
    readonly alive?: (slot: number) => boolean;
    readonly span?: () => number;
    readonly count?: () => number;
    readonly slot?: (entry: number) => number;
    readonly dispatch?: (pass: TgpuComputePass) => void;
}

export interface Slots extends Live {
    readonly slot?: never;
}

export interface List extends Live {
    readonly count: () => number;
    readonly slot: (entry: number) => number;
}
```

## table.ts

```ts
export interface Rows<T extends AnyTableDef = AnyTableDef> {
    readonly capacity: number;
    readonly gpu: GpuMembers<T>;
    inject(): Inject;
    live(): Slots;
}
```

## pipelines.ts

```ts
export type Compile = (items: readonly Warmable[] | {
    readonly warmables: readonly Warmable[];
}, options?: CompileOptions) => Promise<void>;

export interface Warmable {
    initAsync(compile?: Compile): Promise<unknown>;
}
```

## hosting.ts

```ts
export interface Scene {
    frame(frame: Frame): void;
    destroy?(): void;
    readonly ready?: PromiseLike<unknown>;
}

export type CreateScene<Options, S extends Scene> = (root: TgpuRoot, surface: Surface, options: Options) => S | Promise<S>;
```

## testing.ts

```ts
export interface RecordingLog {
    readonly shaders: string[];
    readonly shadersOf?: (label: string) => string[];
    readonly events: string[];
    readonly state: string[];
    readonly writes: {
        buffer: GPUBuffer;
        offset: number;
        size: number;
    }[];
    buffers: number;
    textures: number;
    views: number;
    bindGroups: number;
    samplers: number;
    querySets: number;
    pipelines: number;
    blocking: number;
    submissions: number;
    counts(): RecordingCounts;
    alive(options?: AliveOptions): string[];
}

export interface RecordingCounts {
    readonly buffers: number;
    readonly textures: number;
    readonly views: number;
    readonly bindGroups: number;
    readonly samplers: number;
    readonly querySets: number;
    readonly pipelines: number;
}

export interface RecordingRoot {
    readonly root: TgpuRoot;
    readonly log: RecordingLog;
    bytes(buffer: GPUBuffer | TgpuBuffer<d.BaseData>): Uint8Array;
}

export interface RecordingOptions {
    readonly features?: readonly string[];
    readonly limits?: Partial<Record<keyof GPUSupportedLimits, number>>;
    readonly sink?: ObservationSink;
}

export declare function recordingRoot(options?: RecordingOptions): RecordingRoot;
```
