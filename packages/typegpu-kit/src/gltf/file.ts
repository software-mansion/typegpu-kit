import type { EncodedImage } from '../images.ts';
import type { Draco, DracoArray } from './draco.ts';

export type Vec3 = readonly [number, number, number];
export type Vec4 = readonly [number, number, number, number];

// Treat these JSON types as expected shapes only. Validate file values before using them

export interface TextureInfo {
  index: number;
  texCoord?: number;
  scale?: number;
  strength?: number;
  extensions?: {
    KHR_texture_transform?: {
      offset?: number[];
      rotation?: number;
      scale?: number[];
      texCoord?: number;
    };
  };
}

export interface NodeJson {
  name?: string;
  children?: number[];
  mesh?: number;
  skin?: number;
  matrix?: number[];
  translation?: Vec3;
  rotation?: Vec4;
  scale?: Vec3;
  extensions?: {
    EXT_mesh_gpu_instancing?: { attributes?: Record<string, number> };
    KHR_node_visibility?: { visible?: boolean };
  };
}

export interface DracoJson {
  bufferView?: number;
  attributes?: Record<string, unknown>;
}

export interface PrimitiveJson {
  attributes?: {
    POSITION?: number;
    NORMAL?: number;
    TEXCOORD_0?: number;
    TEXCOORD_1?: number;
    COLOR_0?: number;
    JOINTS_0?: number;
    WEIGHTS_0?: number;
    JOINTS_1?: number;
  };
  indices?: number;
  material?: number;
  mode?: number;
  extensions?: {
    KHR_draco_mesh_compression?: DracoJson;
  };
}

export interface Json {
  asset?: { version?: string };
  extensionsRequired?: string[];
  scene?: number;
  scenes?: { nodes?: number[] }[];
  nodes?: NodeJson[];
  meshes?: { primitives?: (PrimitiveJson | null)[] }[];
  accessors?: {
    bufferView?: number;
    byteOffset?: number;
    componentType: number;
    normalized?: boolean;
    count: number;
    type: string;
    sparse?: {
      count: number;
      indices?: { bufferView: number; byteOffset?: number; componentType: number };
      values?: { bufferView: number; byteOffset?: number };
    };
  }[];
  bufferViews?: { buffer: number; byteOffset?: number; byteLength: number; byteStride?: number }[];
  buffers?: { byteLength: number; uri?: string }[];
  materials?: {
    name?: string;
    pbrMetallicRoughness?: {
      baseColorFactor?: Vec4;
      baseColorTexture?: TextureInfo;
      metallicFactor?: number;
      roughnessFactor?: number;
      metallicRoughnessTexture?: TextureInfo;
    };
    normalTexture?: TextureInfo;
    emissiveTexture?: TextureInfo;
    occlusionTexture?: TextureInfo;
    emissiveFactor?: Vec3;
    alphaMode?: 'OPAQUE' | 'MASK' | 'BLEND';
    alphaCutoff?: number;
    doubleSided?: boolean;
    extensions?: { KHR_materials_emissive_strength?: { emissiveStrength?: number } };
  }[];
  textures?: {
    source?: number;
    sampler?: number;
    extensions?: {
      EXT_texture_webp?: { source: number };
      EXT_texture_avif?: { source: number };
      KHR_texture_basisu?: { source: number };
    };
  }[];
  samplers?: { magFilter?: number; minFilter?: number; wrapS?: number; wrapT?: number }[];
  images?: { bufferView?: number; mimeType?: string; uri?: string }[];
  skins?: { joints?: number[]; inverseBindMatrices?: number }[];
  animations?: {
    name?: string;
    channels?: { sampler?: number; target?: { node?: number; path?: string } }[];
    samplers?: { input?: number; output?: number; interpolation?: string }[];
  }[];
}

const GLB = 0x46546c67;
const JSON_CHUNK = 0x4e4f534a;
const BIN_CHUNK = 0x004e4942;

export const DRACO = 'KHR_draco_mesh_compression';

const UNDERSTOOD = new Set([
  'KHR_materials_emissive_strength',
  'KHR_mesh_quantization',
  'KHR_node_visibility',
  'KHR_texture_transform',
  'EXT_mesh_gpu_instancing',
  'EXT_texture_avif',
  'EXT_texture_webp',
]);

// Use maps for file-supplied keys so names such as constructor cannot match object properties

export const CONVERSIONS = new Map([
  [DRACO, 'gltf-transform copy in.glb out.glb'],
  ['EXT_meshopt_compression', 'gltf-transform copy in.glb out.glb'],
  // gltf-transform refuses files that need this one
  ['KHR_meshopt_compression', 'gltfpack -i in.glb -o out.glb'],
  ['KHR_texture_basisu', 'gltf-transform ktxdecompress in.glb out.glb'],
]);

/** How each component type reads, and what it holds as a normalized integer's 1. */
const COMPONENTS = new Map<
  number,
  {
    readonly Array: new (from: ArrayBuffer) => DracoArray;
    readonly size: number;
    readonly one?: number;
    readonly get: (view: DataView, at: number) => number;
  }
>([
  [5120, { Array: Int8Array, size: 1, one: 127, get: (view, at) => view.getInt8(at) }],
  [5121, { Array: Uint8Array, size: 1, one: 255, get: (view, at) => view.getUint8(at) }],
  [5122, { Array: Int16Array, size: 2, one: 32767, get: (view, at) => view.getInt16(at, true) }],
  [5123, { Array: Uint16Array, size: 2, one: 65535, get: (view, at) => view.getUint16(at, true) }],
  [5125, { Array: Uint32Array, size: 4, get: (view, at) => view.getUint32(at, true) }],
  [5126, { Array: Float32Array, size: 4, get: (view, at) => view.getFloat32(at, true) }],
]);

const WIDTHS = new Map([
  ['SCALAR', 1],
  ['VEC2', 2],
  ['VEC3', 3],
  ['VEC4', 4],
  ['MAT4', 16],
]);

/** What an accessor may hold where it is used, with the types KHR_mesh_quantization adds. */
interface Rule<T> {
  readonly noun: string;
  /** Lists the types allowed, the widest last. A narrower one is filled with ones. */
  readonly types: readonly string[];
  readonly components: readonly number[];
  /** Whether its integers have to be normalized, or must not be. Either by default. */
  readonly normalized?: boolean;
  readonly Array: new (length: number) => T;
}

const FLOAT = [5126];
const uvs = {
  noun: 'uvs',
  types: ['VEC2'],
  components: [5120, 5121, 5122, 5123, 5126],
  Array: Float32Array,
};
const vector3 = { types: ['VEC3'], components: FLOAT, Array: Float32Array };

export const RULES = {
  POSITION: { ...vector3, noun: 'positions', components: [5120, 5121, 5122, 5123, 5126] },
  NORMAL: { ...vector3, noun: 'normals', components: [5120, 5122, 5126] },
  TEXCOORD_0: uvs,
  TEXCOORD_1: uvs,
  COLOR_0: {
    noun: 'colours',
    types: ['VEC3', 'VEC4'],
    components: [5121, 5123, 5126],
    normalized: true,
    Array: Float32Array,
  },
  JOINTS_0: {
    noun: 'joints',
    types: ['VEC4'],
    components: [5121, 5123],
    normalized: false,
    Array: Uint16Array,
  },
  WEIGHTS_0: {
    noun: 'weights',
    types: ['VEC4'],
    components: [5121, 5123, 5126],
    normalized: true,
    Array: Float32Array,
  },
  indices: {
    noun: 'indices',
    types: ['SCALAR'],
    components: [5121, 5123, 5125],
    normalized: false,
    Array: Uint32Array,
  },
  inverseBinds: {
    noun: 'inverse bind matrices',
    types: ['MAT4'],
    components: FLOAT,
    Array: Float32Array,
  },
  times: { noun: 'times', types: ['SCALAR'], components: FLOAT, Array: Float32Array },
  translation: { ...vector3, noun: 'translations' },
  rotation: {
    noun: 'rotations',
    types: ['VEC4'],
    components: [5120, 5121, 5122, 5123, 5126],
    normalized: true,
    Array: Float32Array,
  },
  scale: { ...vector3, noun: 'scales' },
} satisfies Record<string, Rule<Float32Array | Uint32Array | Uint16Array>>;

type Semantic = keyof typeof RULES;
type Values<S extends Semantic> = InstanceType<(typeof RULES)[S]['Array']>;

/** A glTF file with its buffers and images at hand. */
export interface File {
  readonly json: Json;
  readonly images: readonly EncodedImage[];
  /**
   * Reads a whole accessor, checked against its rule and its buffer view, with normalized
   * integers mapped to [-1, 1] or [0, 1]. `unpacked` holds its values where Draco compressed them.
   */
  accessor<S extends Semantic>(index: unknown, semantic: S, unpacked?: DracoArray): Values<S>;
  /** Decodes a compressed primitive's indices, and its attributes by name. */
  unpacked(
    primitive: PrimitiveJson,
    names: readonly Semantic[],
    draco: Draco,
  ): { readonly indices: Uint32Array; readonly attributes: ReadonlyMap<Semantic, DracoArray> };
}

/** Splits a binary glTF. Its buffers and images are the ones in its binary chunk. */
export function open(source: ArrayBuffer | ArrayBufferView): File {
  const bytes = ArrayBuffer.isView(source)
    ? new Uint8Array(source.buffer, source.byteOffset, source.byteLength)
    : new Uint8Array(source);
  const { json, bin } = chunks(bytes);
  return fileOf(json, [json.buffers?.[0]?.uri === undefined ? bin : undefined], []);
}

/** Fetches a model and each file it names, given the bytes or the failure. */
export type Fetch = (url: string) => Promise<{
  readonly ok: boolean;
  readonly status: number;
  arrayBuffer(): Promise<ArrayBuffer>;
}>;

/** Fetches a glTF file, binary or not, with every buffer and image beside it. */
export async function fetchFile(url: string, get: Fetch | undefined): Promise<File> {
  if (!get) throw new Error('gltf.load needs a global fetch here; pass one as options.fetch.');
  const bytes = await fetched(get, url, 'the model');
  const binary =
    bytes.byteLength >= 4 &&
    new DataView(bytes.buffer, bytes.byteOffset).getUint32(0, true) === GLB;
  const { json, bin } = binary ? chunks(bytes) : { json: parsed(bytes, url), bin: undefined };

  // Check both lists before any fetch starts, so no fetch is left without a handler
  const buffers = listOf(json.buffers, "The model's buffers");
  const images = listOf(json.images, "The model's images");
  const file = (uri: string, what: string) =>
    uri.startsWith('data:') ? decoded(uri, what) : fetched(get, beside(url, uri), what);
  const [loadedBuffers, loadedImages] = await Promise.all([
    Promise.all(
      buffers.map((buffer, index) =>
        typeof buffer?.uri === 'string'
          ? file(buffer.uri, `buffer ${index} of the model`)
          : index === 0
            ? bin
            : undefined,
      ),
    ),
    Promise.all(
      images.map(async (image, index) => {
        if (image?.bufferView !== undefined || typeof image?.uri !== 'string') return undefined;
        const encoded = await file(image.uri, `image ${index} of the model`);
        return { bytes: encoded, mimeType: mimeTypeOf(image.uri, image.mimeType) };
      }),
    ),
  ]);
  return fileOf(json, loadedBuffers, loadedImages);
}

/** Throws for a required extension the reader doesn't know. */
export function checkExtensions(json: Json, draco: boolean) {
  for (const name of listOf(json.extensionsRequired, 'extensionsRequired')) {
    if (UNDERSTOOD.has(name) || (name === DRACO && draco)) continue;
    const fix = CONVERSIONS.get(name);
    throw new Error(
      name === DRACO
        ? `The model needs ${name}. Pass a decoder made with \`gltf.draco\` as the draco option, or convert it with \`${fix}\`.`
        : fix
          ? `The model needs ${name}, which gltf.read doesn't decode. Convert it with \`${fix}\`.`
          : `The model needs ${name}, which gltf.read doesn't support.`,
    );
  }
}

function fileOf(
  json: Json,
  buffers: readonly (Uint8Array | undefined)[],
  separate: readonly (EncodedImage | undefined)[],
): File {
  function viewOf(index: unknown) {
    const { buffer, byteOffset, byteLength, byteStride } = item(
      json.bufferViews,
      index,
      'buffer view',
    );
    const data = Number.isInteger(buffer) ? buffers[buffer] : undefined;
    if (!data) {
      throw new Error(
        'The model keeps data outside its binary chunk; load it with `gltf.load`, which fetches it from beside the model, or pack it in with `gltf-transform copy in.glb out.glb`.',
      );
    }
    const name = `Buffer view ${index}`;
    const start = whole(byteOffset ?? 0, `${name}'s byteOffset`);
    const end = start + whole(byteLength, `${name}'s byteLength`, 1);
    if (end > data.byteLength) {
      throw new Error(
        `${name} exceeds buffer ${buffer}. It ends at byte ${end}, but the buffer has ${data.byteLength} bytes.`,
      );
    }
    return {
      view: new DataView(data.buffer, data.byteOffset + start, end - start),
      stride: byteStride === undefined ? undefined : whole(byteStride, `${name}'s byteStride`, 1),
    };
  }

  /** Checks that `count` elements fit in a buffer view, and gives their bytes and spacing. */
  function elements(
    place: { bufferView?: number; byteOffset?: number } | undefined,
    count: number,
    size: number,
    what: string,
  ) {
    // Refusing an accessor without a view keeps a small file from allocating a huge zeroed array
    const { view, stride = size } = viewOf(place?.bufferView);
    const start = whole(place?.byteOffset ?? 0, `${what}'s byteOffset`);
    const end = start + (count - 1) * stride + size;
    if (stride < size || end > view.byteLength) {
      throw new Error(
        `${what} exceeds its buffer view. It needs ${end} bytes in steps of ${size} or more, and the view has ${view.byteLength} in steps of ${stride}.`,
      );
    }
    return { view: new DataView(view.buffer, view.byteOffset + start, end - start), stride };
  }

  return {
    json,
    images: listOf(json.images, "The model's images").map((_, index): EncodedImage => {
      const image = item(json.images, index, 'image');
      if (image.bufferView !== undefined) {
        const { view } = viewOf(image.bufferView);
        return {
          bytes: new Uint8Array(view.buffer, view.byteOffset, view.byteLength).slice(),
          mimeType: typeof image.mimeType === 'string' ? image.mimeType : 'image/png',
        };
      }
      const loaded = separate[index];
      if (loaded) return loaded;
      const where =
        typeof image.uri === 'string' && !image.uri.startsWith('data:')
          ? `a separate file, ${image.uri}`
          : 'outside the binary chunk';
      throw new Error(
        `Image ${index} of the model is ${where}; load the model with \`gltf.load\`, which fetches it from beside the model, or pack it in with \`gltf-transform copy in.glb out.glb\`.`,
      );
    }),

    accessor(index, semantic, unpacked) {
      const accessor = item(json.accessors, index, 'accessor');
      const { componentType, normalized = false, sparse } = accessor;
      const name = `Accessor ${index}`;
      const rule: Rule<Float32Array | Uint32Array | Uint16Array> = RULES[semantic];
      const component = COMPONENTS.get(componentType);
      if (!rule.types.includes(accessor.type)) {
        throw new Error(
          `${name} is ${accessor.type}, and ${rule.noun} must be ${rule.types.join(' or ')}.`,
        );
      }
      if (
        !component ||
        !rule.components.includes(componentType) ||
        (componentType !== 5126 && normalized !== (rule.normalized ?? normalized))
      ) {
        throw new Error(
          `${name} has ${normalized ? 'normalized' : 'plain'} component type ${componentType}, which ${rule.noun} can't have.`,
        );
      }

      const count = whole(accessor.count, `${name}'s count`, 1);
      const width = WIDTHS.get(accessor.type)!;
      const { size, get, one = 1 } = component;
      if (unpacked && unpacked.length !== count * width) {
        throw new Error(
          `${name} holds ${count * width} values, and Draco decoded ${unpacked.length}.`,
        );
      }
      const from = unpacked
        ? {
            view: new DataView(unpacked.buffer, unpacked.byteOffset, unpacked.byteLength),
            stride: size * width,
          }
        : elements(accessor, count, size * width, name);

      const across = WIDTHS.get(rule.types[rule.types.length - 1])!;
      const out = new rule.Array(count * across);
      if (width < across) out.fill(1);
      const write = ({ view, stride }: typeof from, i: number, slot: number) => {
        for (let c = 0; c < width; c++) {
          const value = get(view, i * stride + c * size);
          out[slot * across + c] = normalized ? Math.max(value / one, -1) : value;
        }
      };
      if (!normalized && width === across && from.stride === size * width) {
        const { buffer, byteOffset } = from.view;
        const packed = buffer.slice(byteOffset, byteOffset + count * width * size);
        out.set(new component.Array(packed as ArrayBuffer));
      } else for (let i = 0; i < count; i++) write(from, i, i);

      if (sparse) {
        const replaced = whole(sparse.count, `${name}'s sparse count`, 1);
        const type = COMPONENTS.get(sparse.indices?.componentType ?? 0);
        if (!type) throw new Error(`${name}'s sparse indices have no component type.`);
        const slots = elements(sparse.indices, replaced, type.size, `${name}'s sparse indices`);
        const values = elements(sparse.values, replaced, size * width, `${name}'s sparse values`);
        for (let i = 0; i < replaced; i++) {
          const slot = type.get(slots.view, i * slots.stride);
          if (slot >= count) {
            throw new Error(
              `${name} has ${count} elements. Sparse index ${slot} is outside that range.`,
            );
          }
          write(values, i, slot);
        }
      }
      // A value minus itself is 0, or NaN for one that isn't finite
      let odd = 0;
      for (let i = 0; i < out.length; i++) odd += out[i] - out[i];
      if (odd !== 0) {
        throw new Error(`${name} holds ${rule.noun} that aren't numbers.`);
      }
      return out as Values<typeof semantic>;
    },

    unpacked({ attributes, extensions }, names, draco) {
      const { bufferView, attributes: ids = {} } = extensions?.[DRACO] ?? {};
      const { view } = viewOf(bufferView);
      const wanted = names
        .filter((name) => Object.hasOwn(ids, name))
        .map((name) => ({
          name,
          id: whole(ids[name], `The Draco id of ${name}`),
          componentType: item(
            json.accessors,
            attributes?.[name as keyof typeof attributes],
            'accessor',
          ).componentType,
        }));

      const mesh = draco(new Uint8Array(view.buffer, view.byteOffset, view.byteLength), wanted);
      const values = wanted.map(({ name, componentType }, k) => {
        const array = mesh.attributes[k];
        const Kind = COMPONENTS.get(componentType)?.Array;
        if (!Kind || !(array instanceof Kind)) {
          throw new Error(
            `The Draco decoder returned no ${Kind?.name} for ${name}, whose component type is ${componentType}.`,
          );
        }
        return [name, array] as const;
      });
      return { indices: mesh.indices, attributes: new Map(values) };
    },
  };
}

function chunks(bytes: Uint8Array) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  if (bytes.byteLength < 20 || view.getUint32(0, true) !== GLB) {
    throw new Error(
      bytes[0] === 0x7b
        ? 'gltf.read reads binary glTF; load a .gltf with `gltf.load`, or pack it with `gltf-transform copy in.gltf out.glb`.'
        : "The bytes aren't a binary glTF.",
    );
  }
  if (view.getUint32(4, true) !== 2) {
    throw new Error(`gltf.read reads glTF 2, got version ${view.getUint32(4, true)}.`);
  }

  // Respect the declared length so trailing bytes cannot become part of the file
  const length = view.getUint32(8, true);
  if (length > bytes.byteLength) {
    throw new Error(
      `The binary glTF is incomplete. Its header declares ${length} bytes, but only ${bytes.byteLength} are available.`,
    );
  }

  let json: Json | undefined;
  let bin: Uint8Array | undefined;
  for (let at = 12; at + 8 <= length;) {
    const size = view.getUint32(at, true);
    const type = view.getUint32(at + 4, true);
    if (at + 8 + size > length) throw new Error('A chunk of the binary glTF runs past its end.');
    const data = bytes.subarray(at + 8, at + 8 + size);

    if (type === JSON_CHUNK) json = jsonOf(data, 'The binary glTF');
    else if (type === BIN_CHUNK) bin ??= data;
    at += 8 + size;
  }

  if (json === undefined) throw new Error('The binary glTF has no JSON chunk.');
  return { json, bin };
}

/** Parses a `.gltf` file, which is JSON. */
function parsed(bytes: Uint8Array, url: string): Json {
  // Skip a byte order mark, then expect the opening brace
  let at = bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf ? 3 : 0;
  while (bytes[at] === 0x20 || bytes[at] === 0x09 || bytes[at] === 0x0a || bytes[at] === 0x0d) {
    at++;
  }
  if (bytes[at] !== 0x7b) {
    throw new Error(`${url} is neither a binary glTF nor a glTF JSON file.`);
  }
  return jsonOf(bytes.subarray(at), url);
}

/**
 * Parses glTF JSON and checks its version. The reader checks every other field where it reads
 * it, and ignores fields it doesn't read.
 */
function jsonOf(bytes: Uint8Array, what: string): Json {
  let json: unknown;
  try {
    json = JSON.parse(utf8(bytes));
  } catch (error) {
    throw new Error(`${what} contains invalid JSON. ${(error as Error).message}`, {
      cause: error,
    });
  }
  if (typeof json !== 'object' || json === null || Array.isArray(json)) {
    throw new Error(`${what}'s JSON isn't an object.`);
  }
  const version = (json as Json).asset?.version;
  if (typeof version === 'string' && !version.startsWith('2.')) {
    throw new Error(`gltf.read reads glTF 2, got version ${version}.`);
  }
  return json as Json;
}

async function fetched(get: Fetch, url: string, what: string): Promise<Uint8Array> {
  let response: Awaited<ReturnType<Fetch>>;
  try {
    response = await get(url);
  } catch (error) {
    throw new Error(`gltf.load couldn't fetch ${what}, ${url}.`, { cause: error });
  }
  if (!response.ok) {
    throw new Error(`gltf.load couldn't fetch ${what}, ${url}: HTTP ${response.status}.`);
  }
  return new Uint8Array(await response.arrayBuffer());
}

/** Decodes a base64 `data:` URI with `atob`, which browsers, Node and Hermes provide. */
async function decoded(uri: string, what: string): Promise<Uint8Array> {
  const comma = uri.indexOf(',');
  if (comma < 0 || !uri.slice(0, comma).endsWith(';base64')) {
    throw new Error(`gltf.load decodes base64 data URIs, and ${what} isn't one.`);
  }
  const text = atob(uri.slice(comma + 1));
  const bytes = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i);
  return bytes;
}

const SCHEME = /^[a-z][a-z\d+.-]*:/i;

/**
 * Resolves a file's URI against the model's URL. It avoids `URL`, which React Native implements
 * only in part.
 */
function beside(base: string, uri: string): string {
  if (SCHEME.test(uri)) return uri;
  const path = base.replace(/[?#].*$/, '');
  const origin = /^[a-z][a-z\d+.-]*:\/\/[^/]*/i.exec(path)?.[0] ?? '';
  const folder = path.slice(origin.length, path.lastIndexOf('/') + 1);
  const relative = uri.startsWith('/') ? uri : `${origin && !folder ? '/' : ''}${folder}${uri}`;

  const segments: string[] = [];
  for (const segment of relative.split('/')) {
    const last = segments[segments.length - 1];
    if (segment === '.') continue;
    if (segment !== '..') segments.push(segment);
    else if (last !== undefined && last !== '' && last !== '..') segments.pop();
    else if (last !== '') segments.push(segment);
  }
  return origin + segments.join('/');
}

function mimeTypeOf(uri: string, given: unknown): string {
  if (typeof given === 'string') return given;
  if (uri.startsWith('data:')) return uri.slice(5, uri.search(/[;,]/)) || 'image/png';
  const extension = /\.([a-z\d]+)(?:[?#]|$)/i.exec(uri)?.[1]?.toLowerCase();
  return extension === 'jpg' || extension === 'jpeg'
    ? 'image/jpeg'
    : extension === 'webp'
      ? 'image/webp'
      : 'image/png';
}

/** Decode UTF-8 without requiring `TextDecoder` on the runtime. */
function utf8(bytes: Uint8Array) {
  let text = '';
  for (let i = 0; i < bytes.length;) {
    const byte = bytes[i++];
    let code = byte;

    if (byte >= 0xf0) {
      code = ((byte & 0x07) << 18) | ((bytes[i++] & 0x3f) << 12);
      code |= ((bytes[i++] & 0x3f) << 6) | (bytes[i++] & 0x3f);
    } else if (byte >= 0xe0) {
      code = ((byte & 0x0f) << 12) | ((bytes[i++] & 0x3f) << 6) | (bytes[i++] & 0x3f);
    } else if (byte >= 0xc0) {
      code = ((byte & 0x1f) << 6) | (bytes[i++] & 0x3f);
    }
    text += String.fromCodePoint(code);
  }
  return text;
}

export function item<T extends object>(
  list: readonly T[] | undefined,
  index: unknown,
  what: string,
): T {
  const found: T | undefined =
    typeof index === 'number' && Number.isInteger(index) && index >= 0 && Array.isArray(list)
      ? list[index]
      : undefined;

  if (typeof found !== 'object' || found === null) {
    throw new Error(`The model has no ${what} ${index}.`);
  }
  return found;
}

export function listOf<T>(value: readonly T[] | undefined, what: string): readonly T[] {
  if (value === undefined) return [];
  if (!Array.isArray(value)) throw new Error(`${what} must be a list.`);
  return value;
}

export function scalar(value: number | undefined, what: string): number | undefined {
  if (value !== undefined && !Number.isFinite(value)) throw new Error(`${what} isn't a number.`);
  return value;
}

export function vector<T extends readonly number[]>(
  value: T | undefined,
  length: T['length'],
  what: string,
): T | undefined {
  // Check by index, since `every` skips the holes of a sparse array
  let numbers = Array.isArray(value) && value.length === length;
  for (let i = 0; numbers && i < length; i++) numbers = Number.isFinite(value![i]);

  if (value !== undefined && !numbers) throw new Error(`${what} isn't ${length} numbers.`);
  return value;
}

export function whole(value: unknown, what: string, least: 0 | 1 = 0): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < least) {
    const kind = least ? 'positive whole number' : 'whole number';
    throw new Error(`${what} is ${JSON.stringify(value)}, not a ${kind}.`);
  }
  return value;
}
