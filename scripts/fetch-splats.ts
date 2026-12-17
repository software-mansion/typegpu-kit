import { execFile } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createWriteStream, existsSync } from 'node:fs';
import { mkdir, rm } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const SPLATS_DIR = resolve(ROOT, 'apps/typegpu-kit-docs/public/splats');

interface Asset {
  readonly name: string;
  readonly url: string;
  readonly sha256: string;
  readonly sentinel: string;
}

const ASSETS: readonly Asset[] = [
  {
    name: 'residence.tar',
    url: 'https://github.com/software-mansion/typegpu-kit/releases/download/assets-splats-v1/residence.tar',
    sha256: 'df4cdb963807a3feece839ef3f0f752a43091d27202a3c0de81a02919f1af571',
    sentinel: 'residence/lod-meta.json',
  },
];

async function fetchAsset(asset: Asset) {
  const sentinelPath = resolve(SPLATS_DIR, asset.sentinel);
  if (existsSync(sentinelPath)) {
    console.log(`splats: ${asset.sentinel} already present`);
    return;
  }

  await mkdir(SPLATS_DIR, { recursive: true });
  const archive = resolve(SPLATS_DIR, `.${asset.name}.download`);
  try {
    console.log(`splats: downloading ${asset.url}`);
    const response = await fetch(asset.url);
    if (!response.ok || !response.body) {
      throw new Error(`${asset.url}: ${response.status} ${response.statusText}`);
    }

    const hash = createHash('sha256');
    const out = createWriteStream(archive);
    const body = Readable.fromWeb(response.body as Parameters<typeof Readable.fromWeb>[0]);
    body.on('data', (chunk: Buffer) => hash.update(chunk));
    await pipeline(body, out);

    const actual = hash.digest('hex');
    if (actual !== asset.sha256) {
      throw new Error(
        `Checksum mismatch for ${asset.name}: expected ${asset.sha256}, got ${actual}`,
      );
    }

    await execFileAsync('tar', ['-xf', archive, '-C', SPLATS_DIR]);
    if (!existsSync(sentinelPath)) {
      throw new Error(`Archive ${asset.name} did not contain ${asset.sentinel}`);
    }
    console.log(`splats: extracted ${asset.sentinel}`);
  } finally {
    await rm(archive, { force: true });
  }
}

for (const asset of ASSETS) {
  await fetchAsset(asset);
}
