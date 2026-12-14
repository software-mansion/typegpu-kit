# The contract

These declarations change only by addition. A release can add an optional member, an overload or
a name, and removes or changes nothing here. `tests/contract.test.ts` prints them from the source
and fails on any difference. Accept an addition with
`pnpm vitest run --project='!*(gpu)' -u packages/typegpu-kit/tests/contract.test.ts`.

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

export type Accept<T, E> = [E] extends [never] ? T : E;

export interface Handle<T> {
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

export interface Built {
    draw(pass: TgpuRenderCommands, layer: number): void;
    initAsync(compile?: pipelines.Compile): Promise<void>;
    destroy?(): void;
}

export interface Drawn extends Disposable {
    draw(pass: TgpuRenderCommands): void;
    initAsync(compile?: pipelines.Compile): Promise<void>;
    destroy(): void;
}

export interface Output<in P = unknown, in X = unknown, out K extends OutputKind = OutputKind> {
    readonly '~reads'?: (pixel: P, vertex: X) => void;
    readonly '~kind'?: K;
}

export interface OutputRef<K extends string = string> {
    readonly [token]: K;
}

export declare function output<V extends Held, P = unknown, X = unknown, C extends Struct | undefined = undefined>(schema: V, spec: {
    readonly clear?: d.InferGPU<V>;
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

export type Rendered = Handle<FloatTexture> & {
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

## table.ts

```ts
export interface Live<S extends number | (() => number) = number | (() => number)> {
    readonly capacity: number;
    readonly alive: (i: number) => boolean;
    readonly span?: S;
}

export interface List {
    readonly capacity: number;
    readonly count: () => number;
    readonly slot: (i: number) => number;
}

export interface Rows<T extends AnyTableDef = AnyTableDef> {
    readonly capacity: number;
    readonly gpu: GpuMembers<T>;
    inject(): Inject;
    live(): Live<() => number>;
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
}

export declare function recordingRoot(options?: RecordingOptions): RecordingRoot;
```
