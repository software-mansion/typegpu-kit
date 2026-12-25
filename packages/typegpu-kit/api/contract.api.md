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
export interface Drawing<V extends VertexStruct = VertexStruct, P = never> extends Shaders<V, P> {
    inject?(): Inject;
    readonly indices?: TgpuBuffer<d.BaseData> & IndexFlag;
    draw(pass: TgpuRenderCommands): void;
    initAsync?(compile?: pipelines.Compile): Promise<void>;
}

export interface Compound<P = never, X = never> {
    readonly '~fed'?: (pixel: P, vertex: X) => void;
    build(into: Into): Built;
}

export type Into<A = Plan, W = Writes> = Native<A> & DrawingPass<A, W>;

interface DrawingPass<A, W> extends Injectable {
    readonly outputs: Plan extends A ? Readonly<Record<string, OutputRef>> : Tokens<A>;
    readonly depthFormat: GPUTextureFormat | undefined;
    readonly depthOnly: boolean;
    readonly depthCompare: GPUCompareFunction;
    readonly reversed: boolean;
    readonly samples: number;
    readonly region: SizeSource;
    readonly enabled: boolean;
    active(layer: number): boolean;
    readonly layers: number;
    inject(): Inject;
    add<V extends VertexStruct, P>(drawing: Drawing<V, P> & Fits<W, P, d.Infer<V>>): Drawn;
    add<P, X>(drawing: Compound<P, X> & Fits<W, P, X>): Drawn;
    pipeline<V extends VertexStruct, P>(drawing: Shaders<V, P>, from?: WithBinding): TgpuRenderPipeline;
    without<K extends keyof W & string>(...refs: OutputRef<K>[]): Description<A, Omit<W, K>>;
    instead<K extends keyof W & string, V extends Write>(ref: OutputRef<K>, write: V): Description<A, Omit<W, K> & Record<K, V>>;
}

type Native<A> = Plan extends A ? {
    readonly out?: Readonly<Record<string, d.Vec4f | d.Vec4u | d.Vec4i>>;
    readonly state: PipelineState & {
        readonly targets?: Readonly<Record<string, GPUColorTargetState>>;
    };
} : {
    readonly state: PipelineState & (keyof Out<A> extends never ? {} : {
        readonly targets: {
            readonly [K in keyof Out<A>]: GPUColorTargetState;
        };
    });
} & (keyof Out<A> extends never ? {} : {
    readonly out: Out<A>;
});

export type Plan = ({
    readonly depth?: DepthAttachment;
    readonly depthTest?: never;
} | {
    readonly depth?: never;
    readonly depthTest: DepthAttachment;
}) & {
    readonly color?: ColorAttachment | Screen;
    readonly resolve?: ColorAttachment | Screen;
    readonly clearColor?: readonly [number, number, number, number] | GPUColor;
    readonly outputs?: Readonly<Record<string, {
        readonly target: ColorAttachment;
        readonly write?: Write;
        readonly resolve?: ColorAttachment | Screen;
        readonly blend?: GPUBlendState;
        readonly clearColor?: readonly [number, number, number, number] | GPUColor;
    }>>;
    readonly shared?: readonly Shareable[] | Shared;
    readonly camera?: View;
    readonly jitter?: (p: d.v4f) => d.v4f;
    readonly reversed?: boolean;
    readonly depthCompare?: GPUCompareFunction;
    readonly depthClear?: number;
    readonly stencilClear?: number;
    readonly bias?: {
        readonly constant?: number;
        readonly slope?: number;
    };
    readonly label?: string;
    readonly enabled?: () => boolean;
    readonly active?: (layer: number) => boolean;
};

type Writes = Readonly<Record<string, Write | undefined>>;

export interface Built {
    prepare?(pass: TgpuComputePass): void;
    draw(pass: TgpuRenderCommands, layer: number): void;
    initAsync(compile?: pipelines.Compile): Promise<void>;
    destroy?(): void;
}

export interface Drawn extends Disposable {
    prepare?(pass: TgpuComputePass): void;
    draw(pass: TgpuRenderCommands): void;
    initAsync(compile?: pipelines.Compile): Promise<void>;
    destroy(): void;
}

export interface Output<in P = unknown, in X = unknown, out K extends OutputKind = OutputKind> {
    readonly '~reads'?: (pixel: P, vertex: X) => void;
    readonly '~kind'?: K;
}

export type OutputKind = 'float' | 'uint' | 'sint';

type KindOf<V extends Held> = V extends d.U32 | d.Vec2u | d.Vec3u | d.Vec4u ? 'uint' : V extends d.I32 | d.Vec2i | d.Vec3i | d.Vec4i ? 'sint' : 'float';

export interface OutputRef<K extends string = string> {
    readonly [token]: K;
}

export declare function output<V extends Held, P = unknown, X = unknown, C extends Struct | undefined = undefined>(schema: V, spec: {
    readonly clear?: d.InferGPU<V>;
    readonly blend?: GPUBlendState;
    readonly varyings?: C;
    readonly vary?: (current: X, previous: X) => Carried<C>;
    readonly previous?: boolean;
    readonly write: (pixel: P, carried: Carried<C>) => d.Infer<V>;
}): Output<P, X, KindOf<V>>;
```

## cameras.ts

```ts
export interface View extends Injectable {
    readonly reversed?: boolean;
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
};

export interface Surface extends SizeSource, Disposable {
    readonly format: GPUTextureFormat;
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
