// The native index over the examples package's files: Metro bundles every model, texture and
// poster as an asset, and `loading` reads them and decodes images on the JS thread, and parses
// models and HDR images on a runtime of their own

import { images } from '@typegpu/kit';
// Worklets forwards named imports to the runtime that runs a worklet, and captures a namespace
// import from the JS thread, whose functions that runtime can't call
import { draco, read as readGlb, type Draco, type DracoModule } from '@typegpu/kit/gltf';
import * as runtimes from '@typegpu/kit/native/runtimes';
import { Asset } from 'expo-asset';
import { File } from 'expo-file-system';
import { createWorkletRuntime, type WorkletRuntime } from 'react-native-worklets';
import type { Glb, Parts } from 'typegpu-kit-examples/assets.ts';
import type { Loading, Parse, Say } from 'typegpu-kit-examples/contract';

const files = require.context(
  '../../../packages/typegpu-kit-examples/src',
  true,
  /\.(glb|webp|hdr)$/,
);

const manifests = require.context(
  '../../../packages/typegpu-kit-examples/src',
  true,
  /\/capture\/.*\.json$/,
);

/** Asset module ids by path from the package's `src`, such as `blockfall/poster.webp`. */
const ids = new Map(files.keys().map((key) => [key.replace(/^\.\//, ''), files(key) as number]));

/** Parsed JSON capture manifests by path from `src`, encoded back to UTF-8 bytes on read. */
const jsonFiles = new Map(
  manifests.keys().map((key) => [key.replace(/^\.\//, ''), manifests(key) as unknown]),
);

/** The poster of example `key`, as an image source. */
export function posterOf(key: string): number | undefined {
  return ids.get(`${key}/poster.webp`);
}

/** The poster of example `key`, decoded for a texture, or undefined when it has none. */
export async function posterBitmapOf(key: string): Promise<ImageBitmap | undefined> {
  const id = posterOf(key);
  if (id === undefined) return undefined;
  return createImageBitmap(await bytesOf(id));
}

async function bytesOf(id: number): Promise<ArrayBuffer> {
  let asset = await Asset.fromModule(id).downloadAsync();
  // An Android release build keeps images as drawables, which `fromModule` names without a scheme
  // for `<Image>`; a fresh asset copies the drawable to a file
  if (asset.localUri && !asset.localUri.includes(':')) {
    const { name, type, hash, uri } = asset;
    asset = await new Asset({ name, type, hash, uri }).downloadAsync();
  }
  if (!asset.localUri) throw new Error(`${asset.name} has no local copy.`);
  return new File(asset.localUri).arrayBuffer();
}

const DOCS_ORIGIN = 'https://docs.swmansion.com/typegpu-kit';

const read: Loading['read'] = async (path) => {
  if (path.startsWith('/') || /^https?:\/\//.test(path)) {
    const url = path.startsWith('/') ? `${DOCS_ORIGIN}${path}` : path;
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: ${response.status} ${response.statusText}`);
    return response.arrayBuffer();
  }
  const id = ids.get(path);
  if (id !== undefined) return bytesOf(id);
  const json = jsonFiles.get(path);
  if (json !== undefined) {
    const bytes = new TextEncoder().encode(JSON.stringify(json));
    return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
  }
  throw new Error(`The app bundles no ${path}.`);
};

const font: Loading['font'] = async (name) => {
  if (name !== 'inter') throw new Error(`The kit ships no font ${String(name)}.`);
  const [json, atlas] = await Promise.all([
    Promise.resolve<unknown>(require('@typegpu/kit/fonts/inter.json')),
    bytesOf(require('@typegpu/kit/fonts/inter.rgba') as number),
  ]);
  return { json, atlas };
};

let cardFonts: ReturnType<typeof readCardFonts> | undefined;

const readCardFonts = async () => {
  const [display, atlas] = await Promise.all([
    font('inter'),
    bytesOf(require('../assets/fonts/mono.rgba') as number),
  ]);
  return { display, mono: { json: require('../assets/fonts/mono.json') as unknown, atlas } };
};

/**
 * The chest's card's fonts, the kit's Inter Display and the site's JetBrains Mono, read once and
 * again after a failed read.
 */
export const cardFontsOf = () =>
  (cardFonts ??= readCardFonts().catch((error: unknown) => {
    cardFonts = undefined;
    throw error;
  }));

/** What the parser's runtime keeps between files. */
interface Decoders {
  draco: Promise<Draco> | undefined;
}

// Worklets holds a runtime weakly, so the parser keeps it alive
let parser:
  | { readonly runtime: WorkletRuntime; readonly decoders: runtimes.Owned<Decoders> }
  | undefined;

/**
 * The runtime that parses, made on first use. Google's JavaScript build of Draco, which Hermes
 * needs for lack of WebAssembly, takes seconds on a large model without a JIT, which would hold the
 * JS thread.
 */
function parsing() {
  if (!parser) {
    const runtime = createWorkletRuntime({ name: 'Files' });
    const decoders = runtimes.own(runtime, (): Decoders => {
      'worklet';
      return { draco: undefined };
    });
    parser = { runtime, decoders };
  }
  return parser.decoders;
}

/**
 * Makes the Draco decoder once, and again after a failure. Requiring it here leaves its code unrun
 * until the first Draco model.
 */
function dracoOf(decoders: Decoders) {
  'worklet';
  decoders.draco ??= (
    require('../vendor/draco/draco_decoder_gltf.js') as () => Promise<DracoModule>
  )()
    .then((module) => draco(module))
    .catch((error: unknown) => {
      decoders.draco = undefined;
      throw error;
    });
  return decoders.draco;
}

/**
 * Reads a model on the parser's runtime. Its parts leave out the model's images they share, which
 * would otherwise cross to the JS thread once per part, and `parse` puts them back.
 */
function readModel(decoders: Decoders, bytes: ArrayBuffer, asset: Glb | Parts<string>) {
  'worklet';
  const options = asset.kind === 'parts' ? { parts: asset.parts } : {};
  const model = asset.draco
    ? dracoOf(decoders).then((decoder) => readGlb(bytes, { ...options, draco: decoder }))
    : Promise.resolve(readGlb(bytes, options));
  return model.then(({ parts, ...rest }) => ({
    ...rest,
    parts: Object.fromEntries(
      Object.entries(parts).map(([name, part]) => [name, { ...part, images: [] }]),
    ),
  }));
}

/** Decodes a Radiance image on the parser's runtime. */
function readHdr(_: Decoders, bytes: ArrayBuffer) {
  'worklet';
  return images.decodeHdr(new Uint8Array(bytes));
}

const parse: Parse = {
  async glb(bytes, asset) {
    const { parts, ...model } = await parsing().run(readModel, bytes, asset);
    const shared = Object.entries(parts).map(([name, part]) => [
      name,
      { ...part, images: model.images },
    ]);
    return { ...model, parts: Object.fromEntries(shared) };
  },
  hdr: (bytes) => parsing().run(readHdr, bytes),
};

/**
 * Reads the package's files and the kit's fonts, saying what it loads through `say`. Images decode
 * to bitmaps here, as the scene's worker has no `createImageBitmap`.
 */
export const loading = (say?: Say): Loading => ({
  read,
  font,
  decode: images.decodeBitmap,
  parse,
  ...(say && { say }),
});
