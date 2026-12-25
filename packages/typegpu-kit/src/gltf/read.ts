import type { d } from 'typegpu';
import { mat4d, quatd, vec3d } from 'wgpu-matrix';
import type { EncodedImage } from '../images.ts';
import type {
  MaterialData,
  MeshData,
  ModelData as PoolModelData,
  TextureData,
  TexturesData,
} from '../render/meshPool.ts';
import type { ChannelData, ClipData } from '../render/clips.ts';
import { move, type JointData, type SkinData } from '../render/skins.ts';
import type { Draco } from './draco.ts';
import {
  checkExtensions,
  CONVERSIONS,
  DRACO,
  fetchFile,
  item,
  listOf,
  open,
  RULES,
  scalar,
  vector,
  whole,
  type Fetch,
  type File,
  type Json,
  type NodeJson,
  type PrimitiveJson,
  type TextureInfo,
  type Vec3,
  type Vec4,
} from './file.ts';

export {
  draco,
  type Draco,
  type DracoArray,
  type DracoAttribute,
  type DracoMesh,
  type DracoModule,
} from './draco.ts';
export type { Fetch } from './file.ts';

/**
 * These extra attributes come with glTF meshes: `color` holds `COLOR_0` as four linear RGBA
 * floats per vertex, for a pool with `extra: { color: d.vec4f }`. A model has them when at least
 * one primitive has colours; vertices of other primitives are white.
 */
export type Extra = { color: d.Vec4f };

/**
 * This type contains binary glTF data as arrays ready for `meshPool.add`. Materials, textures and
 * samplers hold every field, with glTF defaults for omitted values.
 */
export interface ModelData<Name extends string = never> extends PoolModelData<Extra> {
  /**
   * Lists meshes grouped by material with node transforms applied. Nodes selected as parts are
   * omitted. With `placements`, each glTF mesh contributes one entry per material in mesh space.
   */
  readonly meshes: readonly MeshData<Extra>[];
  /** Holds copies of the encoded images that material textures reference. */
  readonly images: readonly EncodedImage[];
  /** Contains the requested named nodes and their descendants. */
  readonly parts: { readonly [N in Name]: PartData };
  /**
   * Provides one skin with the joints of every skin that meshes in the default scene use, parents
   * first. When present, every mesh has `joints` and `weights`. An unskinned mesh follows the joint
   * it is attached to.
   */
  readonly skin?: SkinData;
  /**
   * Contains file animations that target nodes by name, so another file with matching joint
   * names can use them.
   */
  readonly clips: readonly ClipData[];
}

/**
 * This part contains a named node and its descendants in node space. Its origin is the node
 * pivot. Scale stays in the vertices, so placement needs only position and rotation. You can
 * pass it to `meshPool.add` as a model.
 *
 * A part holding a skinned mesh binds to the model's `skin` as `meshes` do instead: every mesh
 * has `joints` and `weights`, vertices stay in model space at the bind pose, and its position and
 * rotation are the model's origin. Pose it with the poses of the whole model.
 */
export interface PartData extends PoolModelData<Extra> {
  /** Lists meshes grouped by material in node space. */
  readonly meshes: readonly MeshData<Extra>[];
  /** Holds model images referenced by these mesh textures. */
  readonly images: readonly EncodedImage[];
  /** Gives the node origin in model space. */
  readonly position: Vec3;
  /** Gives node rotation in model space as a unit quaternion `[x, y, z, w]`. */
  readonly rotation: Vec4;
}

/**
 * This placement describes a node transform for an entry of `meshes` when read with
 * `placements`. It splits the model-space transform into instance fields. Shear is discarded.
 */
export interface PlacementData {
  /** Selects an entry in `meshes`. */
  readonly mesh: number;
  readonly position: [x: number, y: number, z: number];
  /** Gives rotation as a unit quaternion `[x, y, z, w]`. */
  readonly rotation: [x: number, y: number, z: number, w: number];
  /** Gives scale per axis, above zero. A mirrored node selects a mirrored copy of its mesh. */
  readonly scale: [x: number, y: number, z: number];
}

/** This model stores each mesh once and lists node transforms in `placements`. */
export interface PlacedModelData<Name extends string = never> extends ModelData<Name> {
  /** Lists mesh placements for nodes outside the selected parts, in scene node order. */
  readonly placements: readonly PlacementData[];
}

export interface ReadOptions<Name extends string = never, P extends boolean = boolean> {
  /**
   * Selects named nodes and their descendants as separate `parts` instead of entries in
   * `meshes`. A selected node nested in another selected node becomes a separate part too. A part
   * holding a skinned mesh stays bound to the skin. Default none.
   */
  readonly parts?: readonly Name[];
  /**
   * Rotates the whole model around its origin with a unit quaternion `[x, y, z, w]`. Use this
   * for models that do not face +z as `instances.toward` expects. For example, `[0,
   * -Math.SQRT1_2, 0, Math.SQRT1_2]` turns +x to +z. Parts and skin rotate together, and clips
   * from other files play on the skin as they are. Default none.
   */
  readonly rotation?: readonly [x: number, y: number, z: number, w: number];
  /**
   * Reads each glTF mesh once in mesh space when true, with one entry per material. Node
   * transforms are returned in `placements` for instancing. Throws for a skinned model. Default
   * `false`, which copies placements and merges them by material.
   */
  readonly placements?: P;
  /**
   * Limits the bytes of the vertex and index arrays the read returns, counted from accessor counts
   * before reading mesh data. This prevents small files from expanding through repeated mesh
   * placement. A Draco decoder's own memory is outside the limit. Default 256 MiB.
   */
  readonly maxBytes?: number;
  /**
   * Decodes primitives compressed with `KHR_draco_mesh_compression`. Make one with `draco` from a
   * Draco decoder module. Default none, which throws for a model that needs Draco.
   * @cpu
   */
  readonly draco?: Draco;
  /**
   * Keeps every primitive's `TEXCOORD_1` as `uvs1`, such as the unwrap of a lightmap the program
   * samples itself. Default `false`, which keeps it only for materials whose textures read it.
   */
  readonly uvs1?: boolean;
}

/**
 * Reads a binary glTF 2.0 file into meshes, selected parts, a skin and animations. It applies
 * default-scene node transforms and groups meshes by material. Morph targets are omitted.
 *
 * Skinned meshes use their bind pose with four joints and weights per vertex. An unskinned mesh
 * attached to a joint, such as a helmet, binds to that joint. An unskinned mesh without a joint
 * ancestor must be read as a part or this throws. A part holding a skinned mesh binds to the skin
 * as `meshes` do; other parts have no skin bindings.
 *
 * Meshes with several skins read as one skin holding every skin's joints. Skins may share joints
 * in any order and bind them in spaces of their own, as quantized meshes do. Two that bind the
 * joints to each other differently throw.
 *
 * It checks every index, count and range before reading. Invalid glTF, unsupported file versions
 * and unsupported required features throw with details. Use `load` for a model whose buffers or
 * images are separate files. For extensions that need conversion, errors name the command that
 * does it.
 *
 * @param source the file's bytes, from anywhere
 * @param options.parts names of nodes to keep apart from the rest, each posed about its own origin
 *   or, holding a skinned mesh, by the skin
 * @param options.rotation a turn of the whole model, for one that doesn't face +z
 * @returns plain arrays and images, for `meshPool.add`
 */
export function read<const Name extends string = never>(
  source: ArrayBuffer | ArrayBufferView,
  options: ReadOptions<Name, true> & { readonly placements: true },
): PlacedModelData<Name>;
export function read<const Name extends string = never>(
  source: ArrayBuffer | ArrayBufferView,
  options?: ReadOptions<Name, false>,
): ModelData<Name>;
export function read<const Name extends string = never>(
  source: ArrayBuffer | ArrayBufferView,
  options: ReadOptions<Name> = {},
): ModelData<Name> | PlacedModelData<Name> {
  return modelOf(open(source), options);
}

export interface LoadOptions<
  Name extends string = never,
  P extends boolean = boolean,
> extends ReadOptions<Name, P> {
  /**
   * Fetches the model and the files beside it, such as a `fetch` that adds headers or reads app
   * assets. Default the global `fetch`.
   * @cpu
   */
  readonly fetch?: Fetch;
}

/**
 * Fetches a `.glb` or `.gltf` with the buffers and images it keeps in separate files, then reads
 * it as `read` does. It resolves each file's URI against `url` and fetches them all at once.
 * Base64 `data:` URIs are decoded without fetching.
 *
 * @param url the model's address; files it names are fetched from beside it
 * @param options.fetch a fetch of your own, for headers or app assets
 * @returns the model `read` returns, for `meshPool.add`
 */
export function load<const Name extends string = never>(
  url: string,
  options: LoadOptions<Name, true> & { readonly placements: true },
): Promise<PlacedModelData<Name>>;
export function load<const Name extends string = never>(
  url: string,
  options?: LoadOptions<Name, false>,
): Promise<ModelData<Name>>;
export async function load<const Name extends string = never>(
  url: string,
  options: LoadOptions<Name> = {},
): Promise<ModelData<Name> | PlacedModelData<Name>> {
  return modelOf(await fetchFile(url, options.fetch ?? globalThis.fetch), options);
}

type Matrix = Float64Array;

/** A node of the default scene, posed in model space. */
interface Posed {
  readonly node: NodeJson;
  readonly index: number;
  readonly parent: number;
  readonly world: Matrix;
  readonly hidden: boolean;
}

/** A primitive as a node places it. */
interface Entry {
  readonly primitive: PrimitiveJson;
  readonly world: Matrix;
  /** Gives the skin's joint for each one the primitive lists, or the joint a rigid mesh follows. */
  readonly joints?: Uint16Array | number | undefined;
}

function modelOf<const Name extends string = never>(
  file: File,
  options: ReadOptions<Name>,
): ModelData<Name> | PlacedModelData<Name> {
  const { json, images } = file;
  const { parts = [], placements: placing = false, maxBytes = 256 * 2 ** 20 } = options;
  if (!(maxBytes > 0)) {
    throw new RangeError(`gltf.read requires maxBytes to be greater than 0. Received ${maxBytes}.`);
  }
  checkExtensions(json, options.draco !== undefined);

  const nodes = posed(json, vector(options.rotation, 4, 'The rotation option'));
  const skeleton = skeletonOf(file, nodes);
  if (placing && skeleton) {
    throw new Error('Skinned meshes require the bind pose. Read this model without placements.');
  }

  // Find every node's part before its meshes, since one skinned mesh binds its whole part
  const wanted = new Set<string>(parts);
  const frames = new Map<string, ReturnType<typeof frameOf>>();
  const owners = new Map<number, string | undefined>();
  const skinned = new Set<string | undefined>();
  for (const { node, index, parent, world } of nodes) {
    let owner = owners.get(parent);
    if (node.name !== undefined && wanted.has(node.name)) {
      owner = node.name;
      if (frames.has(owner)) {
        throw new Error(`Two nodes are named '${owner}', so the name can't pick a part.`);
      }
      frames.set(owner, frameOf(world));
    }
    owners.set(index, owner);
    if (node.mesh !== undefined && node.skin !== undefined) skinned.add(owner);
  }
  for (const name of wanted) {
    if (frames.has(name)) continue;
    const names = nodes.flatMap(({ node }) => node.name ?? []).slice(0, 20);
    throw new Error(
      `No node of the default scene is named '${name}'. ${names.length ? `Its nodes are named ${names.join(', ')}.` : 'Its nodes have no names.'}`,
    );
  }

  // Group the primitives by material: once for each part and the rest, or for each shared mesh
  const groups = new Map<string | undefined, Map<unknown, Entry[]>>();
  const add = (group: string | undefined, mesh: number, placed: Omit<Entry, 'primitive'>) => {
    let materials = groups.get(group);
    if (!materials) groups.set(group, (materials = new Map()));
    for (const primitive of listOf(
      item(json.meshes, mesh, 'mesh').primitives,
      `Mesh ${mesh}'s primitives`,
    )) {
      const entries = materials.get(primitive?.material) ?? [];
      materials.set(primitive?.material, [...entries, { ...placed, primitive: primitive ?? {} }]);
    }
  };

  const shared = new Map<string, { group: string; first: number; count: number }>();
  const placements: PlacementData[] = [];
  let meshCount = 0;
  for (const posedNode of nodes) {
    const { node, index, hidden } = posedNode;
    if (node.mesh === undefined || hidden) continue;
    const owner = owners.get(index);

    for (const world of instancesOf(file, posedNode)) {
      if (placing && owner === undefined) {
        const { position, rotation, scale } = decompose(world);
        const mirrored = scale[0] < 0;
        const group = `mesh ${node.mesh}${mirrored ? ' mirrored' : ''}`;
        let known = shared.get(group);
        if (!known) {
          add(group, node.mesh, { world: mirrored ? MIRROR : IDENTITY });
          known = { group, first: meshCount, count: groups.get(group)!.size };
          shared.set(group, known);
          meshCount += known.count;
        }
        scale[0] = Math.abs(scale[0]);
        for (let k = 0; k < known.count; k++) {
          placements.push({ mesh: known.first + k, position, rotation, scale });
        }
        continue;
      }
      // A skinned part binds to the skin as the model's meshes do, so its frame never applies
      const part = owner === undefined ? undefined : `part ${owner}`;
      if (skeleton && (owner === undefined || skinned.has(owner))) {
        add(part, node.mesh, skeleton.bind(posedNode, world));
      } else {
        const frame = owner === undefined ? undefined : frames.get(owner)!;
        add(part, node.mesh, { world: frame ? mat4d.multiply(frame.inverse, world) : world });
      }
    }
  }

  const reader = geometryOf(file, options);
  const size = [...groups.values()]
    .flatMap((materials) => [...materials.values()])
    .reduce((sum, entries) => sum + reader.bytesOf(entries), 0);
  if (size > maxBytes) {
    throw new Error(
      `The model's meshes take ${megabytes(size)}. This exceeds the \`maxBytes\` limit of ${megabytes(maxBytes)}.${placing ? '' : ' Set `placements: true` to read each mesh once instead of a copy for each placement.'}`,
    );
  }

  const meshesOf = (group: string | undefined) =>
    Array.from(groups.get(group)?.values() ?? [], reader.meshOf);
  return {
    meshes: placing ? [...shared.keys()].flatMap(meshesOf) : meshesOf(undefined),
    images,
    // Build own entries, so a node named __proto__ is a part and not the prototype
    parts: Object.fromEntries(
      [...wanted].map((name): [string, PartData] => {
        const bound = skinned.has(name) && skeleton;
        const { position, rotation } = bound ? MODEL_ORIGIN : frames.get(name)!;
        const part = { meshes: meshesOf(`part ${name}`), images, position, rotation };
        return [name, { ...part, ...(bound && { skin: bound.skin }) }];
      }),
    ) as ModelData<Name>['parts'],
    ...(skeleton && { skin: skeleton.skin }),
    clips: clipsOf(file),
    ...(placing && { placements }),
  };
}

/**
 * Lists the default scene's nodes, parents first. A turn of the whole model is one more node above
 * them, which the joints then hang from as they do from any other.
 */
function posed(json: Json, turn: Vec4 | undefined): Posed[] {
  const nodes = listOf(json.nodes, "The model's nodes");
  const roots = rootsOf(json);
  const found: Posed[] = [];
  const parents = new Map<number, number>();
  // An explicit stack, so a deep tree can't overflow the call stack
  const stack: Omit<Posed, 'node'>[] = [];
  const push = (indices: readonly number[], above: Omit<Posed, 'node' | 'parent'>) => {
    for (const index of indices.toReversed()) {
      stack.push({ index, parent: above.index, world: above.world, hidden: above.hidden });
    }
  };

  const top = { index: -1, world: IDENTITY, hidden: false };
  if (turn) {
    const node = { name: 'model turn', rotation: turn };
    const turned = { index: nodes.length, world: mat4d.fromQuat(turn), hidden: false };
    found.push({ node, parent: -1, ...turned });
    push(roots, turned);
  } else push(roots, top);

  for (let next = stack.pop(); next; next = stack.pop()) {
    const { index, parent } = next;
    const node = item(nodes, index, 'node');
    // Reject repeated nodes because glTF forbids multiple parents and cycles
    if (parents.has(index)) {
      let up: number | undefined = parent;
      while (up !== undefined && up !== index) up = parents.get(up);
      throw new Error(
        up === index
          ? `Node ${index} is its own ancestor.`
          : `Node ${index} appears twice in the scene, and a node has one parent at most.`,
      );
    }
    parents.set(index, parent);

    const world = mat4d.multiply(next.world, localOf(node, index));
    const hidden = next.hidden || node.extensions?.KHR_node_visibility?.visible === false;
    found.push({ node, index, parent, world, hidden });
    push(listOf(node.children, `Node ${index}'s children`), { index, world, hidden });
  }
  return found;
}

function rootsOf(json: Json): readonly number[] {
  if (json.scene !== undefined || json.scenes !== undefined) {
    const index = json.scene ?? 0;
    return listOf(item(json.scenes, index, 'scene').nodes, `Scene ${index}'s nodes`);
  }
  const nodes = listOf(json.nodes, "The model's nodes");
  const children = new Set(
    nodes.flatMap((node, index) => listOf(node?.children, `Node ${index}'s children`)),
  );
  return [...nodes.keys()].filter((index) => !children.has(index));
}

/** Where a node puts its mesh: once, or once per instance of `EXT_mesh_gpu_instancing`. */
function instancesOf({ json, accessor }: File, { node, world }: Posed): readonly Matrix[] {
  const { TRANSLATION, ROTATION, SCALE } =
    node.extensions?.EXT_mesh_gpu_instancing?.attributes ?? {};
  const any = TRANSLATION ?? ROTATION ?? SCALE;
  if (any === undefined || node.skin !== undefined) return [world];

  const values = {
    translation: TRANSLATION === undefined ? undefined : accessor(TRANSLATION, 'translation'),
    rotation: ROTATION === undefined ? undefined : accessor(ROTATION, 'rotation'),
    scale: SCALE === undefined ? undefined : accessor(SCALE, 'scale'),
  };
  return Array.from({ length: item(json.accessors, any, 'accessor').count }, (_, i) =>
    mat4d.multiply(
      world,
      composed(
        values.translation?.subarray(i * 3, i * 3 + 3),
        values.rotation?.subarray(i * 4, i * 4 + 4),
        values.scale?.subarray(i * 3, i * 3 + 3),
      ),
    ),
  );
}

const ATTRIBUTES = {
  positions: 'POSITION',
  normals: 'NORMAL',
  uvs: 'TEXCOORD_0',
  uvs1: 'TEXCOORD_1',
  colors: 'COLOR_0',
  joints: 'JOINTS_0',
  weights: 'WEIGHTS_0',
} as const;
type Attribute = keyof typeof ATTRIBUTES;
const NAMES = Object.keys(ATTRIBUTES) as Attribute[];
const WIDTHS = { positions: 3, normals: 3, uvs: 2, uvs1: 2, colors: 4, joints: 4, weights: 4 };

type Arrays = { [K in Attribute]?: K extends 'joints' ? Uint16Array : Float32Array };

/** A primitive in its own space: triangles, with a normal at every vertex. */
interface Geometry {
  readonly count: number;
  readonly indices: Uint32Array;
  readonly arrays: Arrays;
}

const STRIP = 5;
const FAN = 6;

/** Reads primitives, each once, and joins them where nodes place them. */
function geometryOf(file: File, { draco, uvs1: everyUvs1 = false }: ReadOptions<string>) {
  const { json } = file;
  const primitives = new Map<PrimitiveJson, Geometry>();
  const readsUvs1 = (material: number | undefined) =>
    Object.values(materialOf(json, material).textures).some(({ uvSet }) => uvSet === 1);

  const countOf = (index: unknown) =>
    whole(item(json.accessors, index, 'accessor').count, `Accessor ${index}'s count`, 1);

  /** The arrays a primitive gives its mesh, from its declared counts alone. */
  function shapeOf({ primitive, joints }: Entry) {
    const { mode = 4, material, indices, attributes = {} } = primitive;
    if (mode !== 4 && mode !== STRIP && mode !== FAN) {
      throw new Error(`gltf.read reads triangles, got a primitive of mode ${mode}.`);
    }
    if (attributes.POSITION === undefined) throw new Error('A primitive has no POSITION.');
    const count = countOf(attributes.POSITION);
    const each = indices === undefined ? count : countOf(indices);
    const corners = mode === 4 ? each : Math.max(each - 2, 0) * 3;

    const names = NAMES.filter((name) => {
      if (name === 'joints' || name === 'weights') return typeof joints === 'object';
      if (name === 'uvs1' && !everyUvs1 && !readsUvs1(material)) return false;
      return attributes[ATTRIBUTES[name]] !== undefined;
    });
    return { count, corners, names, vertices: names.includes('normals') ? count : corners };
  }

  function shapesOf(entries: readonly Entry[]) {
    const shapes = entries.map(shapeOf);
    const names = new Set<Attribute>(['positions', 'normals', 'uvs']);
    if (entries[0].joints !== undefined) names.add('joints').add('weights');
    for (const shape of shapes) for (const name of shape.names) names.add(name);
    const sum = (of: 'vertices' | 'corners') =>
      shapes.reduce((total, shape) => total + shape[of], 0);
    return { shapes, names, vertices: sum('vertices'), corners: sum('corners') };
  }

  function primitiveOf(entry: Entry, shape: ReturnType<typeof shapeOf>): Geometry {
    const { primitive } = entry;
    const { attributes = {}, mode = 4, material } = primitive;
    const known = primitives.get(primitive);
    if (known) return known;

    const compressed = primitive.extensions?.[DRACO];
    const { count, corners, names } = shape;
    const unviewed = json.accessors?.[attributes.POSITION!]?.bufferView === undefined;
    if (compressed && !draco && unviewed) {
      throw new Error(
        `A primitive is compressed with ${DRACO}. Pass a decoder made with \`gltf.draco\` as the draco option, or convert the model with \`${CONVERSIONS.get(DRACO)}\`.`,
      );
    }
    if (readsUvs1(material) && attributes.TEXCOORD_1 === undefined) {
      throw new Error(
        `Material ${material} reads TEXCOORD_1, and a primitive drawn with it has none.`,
      );
    }
    if (attributes.JOINTS_1 !== undefined && names.includes('joints')) {
      throw new Error('A primitive has JOINTS_1, and gltf.read reads four joints a vertex.');
    }

    const semantics = names.map((name) => ATTRIBUTES[name]);
    const unpacked = compressed && draco ? file.unpacked(primitive, semantics, draco) : undefined;
    const arrays: Arrays = {};
    for (const name of names) {
      const semantic = ATTRIBUTES[name];
      const array = file.accessor(
        attributes[semantic],
        semantic,
        unpacked?.attributes.get(semantic),
      );
      if (array.length !== count * WIDTHS[name]) {
        throw new Error(
          `A primitive has ${count} positions and ${array.length / WIDTHS[name]} ${RULES[semantic].noun}.`,
        );
      }
      Object.assign(arrays, { [name]: array });
    }
    if (arrays.joints && arrays.weights) checkWeights(arrays.weights);

    let indices =
      unpacked?.indices ??
      (primitive.indices === undefined
        ? Uint32Array.from({ length: count }, (_, i) => i)
        : file.accessor(primitive.indices, 'indices'));
    if (!unpacked && mode !== 4) indices = triangles(indices, mode === FAN);
    if (indices.length !== corners || corners % 3 !== 0) {
      throw new Error(`A primitive of triangles lists ${indices.length} vertices, not ${corners}.`);
    }
    const past = indices.find((index) => index >= count);
    if (past !== undefined) {
      throw new Error(`A primitive has ${count} vertices. Index ${past} is outside that range.`);
    }

    const own = { count, indices, arrays };
    const geometry = arrays.normals ? own : flat(own);
    primitives.set(primitive, geometry);
    return geometry;
  }

  return {
    /** Counts the bytes of a mesh's arrays before any is read. */
    bytesOf(entries: readonly Entry[]) {
      const { names, vertices, corners } = shapesOf(entries);
      const bytes = [...names].map((name) => WIDTHS[name] * (name === 'joints' ? 2 : 4));
      return bytes.reduce((sum, each) => sum + each * vertices, corners * 4);
    },

    /** Joins one material's primitives into a mesh, each moved to where its node places it. */
    meshOf(entries: readonly Entry[]): MeshData<Extra> {
      const { shapes, names, vertices, corners } = shapesOf(entries);
      const out = {} as Required<Arrays>;
      for (const name of names) {
        const Kind = name === 'joints' ? Uint16Array : Float32Array;
        Object.assign(out, { [name]: new Kind(vertices * WIDTHS[name]) });
      }
      // Primitives without colours are white, and ones without uvs read the texture's corner
      if (names.has('colors')) out.colors.fill(1);
      const indices = new Uint32Array(corners);

      let vertex = 0;
      let corner = 0;
      for (const [k, entry] of entries.entries()) {
        const { count, arrays, indices: own } = primitiveOf(entry, shapes[k]);
        const { positions, normals } = arrays;
        const moved = move({ positions: positions!, normals: normals!, indices: own }, entry.world);
        const { indices: turned, ...placed } = moved;
        for (const [name, array] of Object.entries({ ...arrays, ...placed })) {
          const width = WIDTHS[name as Attribute];
          if (names.has(name as Attribute)) out[name as Attribute].set(array, vertex * width);
        }
        if (entry.joints !== undefined) {
          const span = [vertex * 4, (vertex + count) * 4] as const;
          follow(out.joints.subarray(...span), out.weights.subarray(...span), entry.joints);
        }
        for (let i = 0; i < own.length; i++) indices[corner + i] = turned[i] + vertex;
        vertex += count;
        corner += own.length;
      }

      const { colors, ...rest } = out;
      return {
        ...rest,
        ...(colors && { extra: { color: colors } }),
        indices,
        material: materialOf(json, entries[0].primitive.material),
      };
    },
  };
}

/** Lists a strip's or fan's triangles, swapping two corners of a strip's odd ones. */
function triangles(indices: Uint32Array, fan: boolean) {
  const out = new Uint32Array(Math.max(indices.length - 2, 0) * 3);
  for (let i = 0; i < out.length / 3; i++) {
    const odd = i % 2;
    out.set(
      fan
        ? [indices[0], indices[i + 1], indices[i + 2]]
        : [indices[i + odd], indices[i + 1 - odd], indices[i + 2]],
      i * 3,
    );
  }
  return out;
}

/** Gives every corner its own vertex, with its triangle's normal, as glTF asks without normals. */
function flat({ indices, arrays }: Geometry): Geometry {
  const count = indices.length;
  const out: Arrays = {};
  for (const name of NAMES) {
    const array = arrays[name];
    if (!array) continue;
    const width = WIDTHS[name];
    const own = new (name === 'joints' ? Uint16Array : Float32Array)(count * width);
    for (let i = 0; i < own.length; i++) {
      own[i] = array[indices[Math.floor(i / width)] * width + (i % width)];
    }
    Object.assign(out, { [name]: own });
  }

  const positions = out.positions!;
  const normals = new Float32Array(count * 3);
  const corner = (at: number) => positions.subarray(at * 3, at * 3 + 3);
  for (let i = 0; i < count; i += 3) {
    const along = vec3d.subtract(corner(i + 1), corner(i));
    const normal = vec3d.cross(along, vec3d.subtract(corner(i + 2), corner(i)));
    vec3d.normalize(normal, normal);
    for (let k = 0; k < 3; k++) normals.set(normal, (i + k) * 3);
  }
  return {
    count,
    indices: Uint32Array.from({ length: count }, (_, i) => i),
    arrays: { ...out, normals },
  };
}

/** Makes each vertex's weights sum to 1, whatever the file's precision. */
function checkWeights(weights: Float32Array) {
  for (let i = 0; i < weights.length; i += 4) {
    const four = weights.subarray(i, i + 4);
    const sum = four[0] + four[1] + four[2] + four[3];
    if (!(sum > 0) || four.some((weight) => weight < 0 || weight > 1)) {
      throw new Error(
        `Vertex ${i / 4} of a skinned primitive has weights ${four.join(', ')}. They need to be from 0 to 1, and not all 0.`,
      );
    }
    for (let k = 0; k < 4; k++) four[k] /= sum;
  }
}

/** Binds vertices to the skin's joints, or all of them to one. */
function follow(joints: Uint16Array, weights: Float32Array, to: Uint16Array | number) {
  for (let i = 0; i < joints.length; i++) {
    if (typeof to === 'number') {
      joints[i] = i % 4 ? 0 : to;
      weights[i] = i % 4 ? 0 : 1;
    } else if (joints[i] < to.length) joints[i] = to[joints[i]];
    else {
      throw new Error(
        `Vertex ${Math.floor(i / 4)} of a skinned primitive is bound to joint index ${joints[i]}. The skin has only ${to.length} joints.`,
      );
    }
  }
}

/** The frame of a part bound to the skin, whose vertices stay in model space. */
const MODEL_ORIGIN: { readonly position: Vec3; readonly rotation: Vec4 } = {
  position: [0, 0, 0],
  rotation: [0, 0, 0, 1],
};

/** Joins the skins that meshes use into one, with every node above their joints. */
function skeletonOf(file: File, nodes: readonly Posed[]) {
  const { json } = file;
  const skins = new Set(
    nodes.flatMap(({ node }) => (node.mesh === undefined ? [] : (node.skin ?? []))),
  );
  if (skins.size === 0) return undefined;

  const placed = new Map(nodes.map((node) => [node.index, node]));
  const binds = new Map<number, Matrix>();
  const spaces = new Map<number, { listed: readonly number[]; space: Matrix }>();
  for (const index of skins) {
    const { joints, inverseBindMatrices } = item(json.skins, index, 'skin');
    const listed = listOf(joints, `Skin ${index}'s joints`);
    const stray = listed.find((joint, k) => !placed.has(joint) || listed.indexOf(joint) !== k);
    if (listed.length === 0 || stray !== undefined) {
      throw new Error(
        listed.length === 0
          ? `Skin ${index} has no joints.`
          : `Skin ${index} lists joint ${JSON.stringify(stray)} twice, or it isn't a node of the default scene.`,
      );
    }
    const values =
      inverseBindMatrices === undefined
        ? undefined
        : file.accessor(inverseBindMatrices, 'inverseBinds');
    if (values && values.length < listed.length * 16) {
      throw new Error(
        `Skin ${index} has ${listed.length} joints and ${values.length / 16} inverse bind matrices.`,
      );
    }
    const own = listed.map((_, k) =>
      values ? Float64Array.from(values.subarray(k * 16, k * 16 + 16)) : IDENTITY,
    );

    // Skins of one rig can bind in spaces of their own, as quantized meshes do. A joint both have
    // tells how one space maps to the other, and then every joint they share has to agree
    const ownOf = (joint: number) => own[listed.indexOf(joint)];
    const pair = [...binds].find(([joint, bind]) => invertible(bind) && invertible(ownOf(joint)));
    const found = pair ? mat4d.multiply(mat4d.inverse(pair[1]), ownOf(pair[0])) : IDENTITY;
    const space = near(found, IDENTITY) ? IDENTITY : found;
    for (const [k, joint] of listed.entries()) {
      const known = binds.get(joint);
      if (!known) binds.set(joint, mat4d.multiply(own[k], mat4d.inverse(space)));
      else if (!near(mat4d.multiply(known, space), own[k])) {
        throw new Error(
          `Two skins bind joint ${nameOf(placed.get(joint)!.node, joint)} differently, and gltf.read reads one bind pose.`,
        );
      }
    }
    spaces.set(index, { listed, space });
  }

  // Include ancestor nodes so each joint pose includes all transforms that move it
  const members = new Set<number>();
  for (const joint of binds.keys()) {
    for (let at = joint; at !== -1 && !members.has(at); at = placed.get(at)!.parent)
      members.add(at);
  }
  const order = nodes.filter(({ index }) => members.has(index));
  if (order.length > 0xffff) throw new Error(`The skins have ${order.length} joints, past 65 535.`);
  const indexOf = new Map(order.map(({ index }, k) => [index, k]));

  // A turn of the model turns its vertices too, so the binds undo it first
  const turn = nodes[0].index === listOf(json.nodes, '').length ? nodes[0].world : IDENTITY;
  const inverses = order.map(({ node, index, world }) => {
    const bind = binds.get(index);
    return bind
      ? mat4d.multiply(bind, mat4d.inverse(turn))
      : invert(world, `Node ${nameOf(node, index)}'s transform`);
  });
  const joints = order.map(({ node, index, parent }, k): JointData => ({
    name: nameOf(node, index),
    parent: indexOf.get(parent) ?? -1,
    ...restOf(node, index),
    inverseBind: Float32Array.from(inverses[k]),
  }));

  return {
    skin: { joints } satisfies SkinData,

    bind({ node, index }: Posed, world: Matrix): Omit<Entry, 'primitive'> {
      // A skinned mesh ignores its node's transform: its vertices are in the bind pose
      if (node.skin !== undefined) {
        const { listed, space } = spaces.get(node.skin)!;
        return {
          world: mat4d.multiply(turn, space),
          joints: Uint16Array.from(listed, (joint) => indexOf.get(joint)!),
        };
      }

      let at = index;
      while (at !== -1 && !indexOf.has(at)) at = placed.get(at)!.parent;
      if (at === -1) {
        throw new Error(
          `The mesh on node ${nameOf(node, index)} has no skin and no ancestor joint in this skin, so it cannot move with the skin. Read the node as a separate part with \`parts\`.`,
        );
      }
      // Undo the joint's rest transform and inverse bind, so posing it at rest puts the mesh back
      const joint = indexOf.get(at)!;
      const { name } = joints[joint];
      const hanging = mat4d.multiply(invert(placed.get(at)!.world, `Joint ${name}`), world);
      const unbind = invert(inverses[joint], `Joint ${name}'s inverse bind`);
      return { world: mat4d.multiply(unbind, hanging), joints: joint };
    },
  };
}

/** Whether a matrix can be inverted, however small it scales. */
function invertible(m: Matrix | undefined) {
  if (!m) return false;
  const axes = [0, 4, 8].map((at) => Math.hypot(m[at], m[at + 1], m[at + 2]));
  return Math.abs(mat4d.determinant(m)) > 1e-12 * axes[0] * axes[1] * axes[2];
}

/** Whether two affine matrices agree to 1e-4 of each row, so a flat axis can't hide a change. */
function near(a: Matrix, b: Matrix) {
  return [0, 1, 2].every((row) => {
    const reach = Math.max(...[a, b].map((m) => Math.hypot(m[row], m[row + 4], m[row + 8])));
    const shift = Math.max(reach, Math.abs(a[row + 12]), Math.abs(b[row + 12]));
    return [0, 4, 8, 12].every(
      (c) => Math.abs(a[row + c] - b[row + c]) <= 1e-4 * (c === 12 ? shift : reach),
    );
  });
}

const INTERPOLATIONS = new Map<unknown, ChannelData['interpolation']>([
  ['LINEAR', 'linear'],
  ['STEP', 'step'],
  ['CUBICSPLINE', 'cubic'],
]);

function clipsOf({ json, accessor }: File): ClipData[] {
  return listOf(json.animations, "The model's animations").map((_, a) => {
    const { name = `animation ${a}`, ...animation } = item(json.animations, a, 'animation');
    const what = `Animation ${a}`;

    const channels = listOf(animation.channels, `${what}'s channels`).flatMap(
      (channel, c): ChannelData[] => {
        const { node, path } = channel?.target ?? {};
        // Skip node-free extension channels and morph-target weights
        if (node === undefined || path === 'weights') return [];
        const sampler = item(animation.samplers, channel?.sampler, `sampler in animation ${a}`);
        const interpolation = INTERPOLATIONS.get(sampler.interpolation ?? 'LINEAR');
        if ((path !== 'translation' && path !== 'rotation' && path !== 'scale') || !interpolation) {
          throw new Error(
            `${what}'s channel ${c} moves ${JSON.stringify(path)} by ${JSON.stringify(sampler.interpolation)}. gltf.read reads a translation, rotation or scale by LINEAR, STEP or CUBICSPLINE.`,
          );
        }

        const times = accessor(sampler.input, 'times');
        const values = accessor(sampler.output, path);
        const width = (path === 'rotation' ? 4 : 3) * (interpolation === 'cubic' ? 3 : 1);
        if (times.length * width !== values.length || times.some((t, i) => t <= times[i - 1])) {
          throw new Error(
            `${what}'s channel ${c} has ${times.length} times and ${values.length / width} keys. It needs a key for each time, and times that increase.`,
          );
        }
        return [
          {
            joint: nameOf(item(json.nodes, node, 'node'), node),
            path: path === 'translation' ? 'position' : path,
            interpolation,
            times,
            values,
          },
        ];
      },
    );
    return {
      name,
      duration: Math.max(0, ...channels.map(({ times }) => times[times.length - 1])),
      channels,
    };
  });
}

const WRAPS = new Map<unknown, GPUAddressMode>([
  [10497, 'repeat'],
  [33648, 'mirror-repeat'],
  [33071, 'clamp-to-edge'],
]);

function materialOf(json: Json, index: number | undefined): MaterialData {
  const material = index === undefined ? {} : item(json.materials, index, 'material');
  const name = `Material ${index}`;
  const pbr = material.pbrMetallicRoughness ?? {};
  const strength = material.extensions?.KHR_materials_emissive_strength?.emissiveStrength;
  const factor = scalar(strength, `${name}'s emissiveStrength`) ?? 1;
  const [r, g, b] = vector(material.emissiveFactor, 3, `${name}'s emissiveFactor`) ?? [0, 0, 0];

  const textures: { -readonly [K in keyof TexturesData]: TextureData } = {};
  const add = (key: keyof TexturesData, info: TextureInfo | undefined) => {
    if (info) textures[key] = textureOf(json, info, `${name}'s ${key} texture`);
  };
  add('color', pbr.baseColorTexture);
  add('metallicRoughness', pbr.metallicRoughnessTexture);
  add('normal', material.normalTexture);
  add('emission', material.emissiveTexture);
  add('occlusion', material.occlusionTexture);

  return {
    name: typeof material.name === 'string' ? material.name : '',
    color: vector(pbr.baseColorFactor, 4, `${name}'s baseColorFactor`) ?? [1, 1, 1, 1],
    roughness: scalar(pbr.roughnessFactor, `${name}'s roughnessFactor`) ?? 1,
    metallic: scalar(pbr.metallicFactor, `${name}'s metallicFactor`) ?? 1,
    emission: [r * factor, g * factor, b * factor],
    textures,
    normalScale: scalar(material.normalTexture?.scale, `${name}'s normal scale`) ?? 1,
    occlusionStrength:
      scalar(material.occlusionTexture?.strength, `${name}'s occlusion strength`) ?? 1,
    alpha:
      material.alphaMode === 'MASK' ? 'mask' : material.alphaMode === 'BLEND' ? 'blend' : 'opaque',
    alphaCutoff: scalar(material.alphaCutoff, `${name}'s alphaCutoff`) ?? 0.5,
    doubleSided: material.doubleSided === true,
  };
}

function textureOf(json: Json, info: TextureInfo, what: string): TextureData {
  const transform = info.extensions?.KHR_texture_transform;
  const set = transform?.texCoord ?? info.texCoord ?? 0;
  const [u, v] = vector(transform?.offset, 2, `${what}'s offset`) ?? [0, 0];
  const [su, sv] = vector(transform?.scale, 2, `${what}'s scale`) ?? [1, 1];
  const angle = scalar(transform?.rotation, `${what}'s rotation`) ?? 0;

  if (set !== 0 && set !== 1) {
    throw new Error(`${what} reads TEXCOORD_${set}, and gltf.read reads TEXCOORD_0 and 1.`);
  }
  const moves = u !== 0 || v !== 0 || su !== 1 || sv !== 1 || angle !== 0;

  const { index } = info;
  const texture = item(json.textures, index, 'texture');
  const image =
    texture.extensions?.EXT_texture_avif?.source ??
    texture.extensions?.EXT_texture_webp?.source ??
    texture.source;
  if (image === undefined) {
    throw new Error(
      texture.extensions?.KHR_texture_basisu
        ? `A texture is KTX2 only. Convert it with \`${CONVERSIONS.get('KHR_texture_basisu')}\`.`
        : `The model has no image for texture ${index}.`,
    );
  }
  // Validate image indices during reading so malformed files fail before texture upload
  item(json.images, image, 'image');

  const sampler =
    texture.sampler === undefined ? {} : item(json.samplers, texture.sampler, 'sampler');
  const min = sampler.minFilter;
  return {
    image,
    ...(set === 1 && { uvSet: 1 as const }),
    ...(moves && { transform: { offset: [u, v], rotation: angle, scale: [su, sv] } }),
    sampler: {
      addressModeU: WRAPS.get(sampler.wrapS) ?? 'repeat',
      addressModeV: WRAPS.get(sampler.wrapT) ?? 'repeat',
      magFilter: sampler.magFilter === 9728 ? 'nearest' : 'linear',
      // These glTF filter values use nearest minification
      minFilter: min === 9728 || min === 9984 || min === 9986 ? 'nearest' : 'linear',
      // These glTF filter values use nearest mip selection
      mipmapFilter: min === 9984 || min === 9985 ? 'nearest' : 'linear',
    },
  };
}

const nameOf = (node: NodeJson, index: number) => node.name ?? `node ${index}`;

function restOf(node: NodeJson, index: number) {
  const matrix = vector(node.matrix, 16, `Node ${index}'s matrix`);
  if (matrix) return decompose(matrix);
  return {
    position: vector(node.translation, 3, `Node ${index}'s translation`) ?? ([0, 0, 0] as const),
    rotation: vector(node.rotation, 4, `Node ${index}'s rotation`) ?? ([0, 0, 0, 1] as const),
    scale: vector(node.scale, 3, `Node ${index}'s scale`) ?? ([1, 1, 1] as const),
  };
}

function localOf(node: NodeJson, index: number) {
  const matrix = vector(node.matrix, 16, `Node ${index}'s matrix`);
  if (matrix) return new Float64Array(matrix);
  const { position, rotation, scale } = restOf(node, index);
  return composed(position, rotation, scale);
}

/** A column-major transform, as glTF stores them. */
function composed(
  position: ArrayLike<number> = [0, 0, 0],
  rotation: ArrayLike<number> = [0, 0, 0, 1],
  scale: ArrayLike<number> = [1, 1, 1],
) {
  const matrix = mat4d.fromQuat(quad(rotation));
  mat4d.scale(matrix, triple(scale), matrix);
  return mat4d.setTranslation(matrix, triple(position), matrix);
}

/**
 * Decomposition discards shear because instance transforms hold only position, rotation and
 * scale.
 */
function decompose(matrix: ArrayLike<number>) {
  const axes = [0, 1, 2].map((c) => [matrix[c * 4], matrix[c * 4 + 1], matrix[c * 4 + 2]]);
  const mirrored = vec3d.dot(vec3d.cross(axes[0], axes[1]), axes[2]) < 0;
  const scale = axes.map((axis, c) => vec3d.length(axis) * (mirrored && c === 0 ? -1 : 1));
  const basis = mat4d.identity();
  for (const [c, axis] of axes.entries()) {
    basis.set(unit(vec3d.scale(axis, 1 / (scale[c] || 1)), AXES[c]), c * 4);
  }
  return {
    position: [matrix[12], matrix[13], matrix[14]] as [number, number, number],
    rotation: quad(quatd.fromMat(basis)),
    scale: triple(scale),
  };
}

/**
 * Extract only position and rotation for the part frame. Leave scale, shear and reflection in
 * vertices transformed by its inverse.
 */
function frameOf(world: Float64Array) {
  const column = (c: number) => world.subarray(c * 4, c * 4 + 3);
  // Use Gram-Schmidt to form rotation axes and leave scale and shear in the vertices
  const x = unit(column(0), AXES[0]);
  const second = column(1);
  const y = unit(
    vec3d.subtract(second, vec3d.scale(x, vec3d.dot(second, x))),
    unit(vec3d.cross(x, Math.abs(x[2]) < 0.9 ? AXES[2] : AXES[0]), AXES[1]),
  );
  const frame = mat4d.identity();
  frame.set(x, 0);
  frame.set(y, 4);
  frame.set(vec3d.cross(x, y), 8);
  frame.set(column(3), 12);

  return {
    inverse: mat4d.inverse(frame),
    position: triple(column(3)),
    rotation: quad(quatd.fromMat(frame)),
  };
}

const megabytes = (bytes: number) => `${(bytes / 2 ** 20).toFixed(1)} MiB`;

const IDENTITY = /* @__PURE__ */ mat4d.identity();
const MIRROR = /* @__PURE__ */ mat4d.scaling([-1, 1, 1]);
const AXES = [
  /* @__PURE__ */ vec3d.create(1, 0, 0),
  /* @__PURE__ */ vec3d.create(0, 1, 0),
  /* @__PURE__ */ vec3d.create(0, 0, 1),
];

function unit(v: Float64Array, fallback: Float64Array) {
  const length = vec3d.length(v);
  return length > 1e-12 ? vec3d.scale(v, 1 / length) : vec3d.clone(fallback);
}

const triple = (v: ArrayLike<number>): [number, number, number] => [v[0], v[1], v[2]];
const quad = (v: ArrayLike<number>): [number, number, number, number] => [v[0], v[1], v[2], v[3]];

function invert(m: Matrix, what: string) {
  if (!(Math.abs(mat4d.determinant(m)) > 1e-30)) throw new Error(`${what} can't be inverted.`);
  return mat4d.inverse(m);
}
