// The code a Beat shows, cut at build time from the starter scene that runs. A cut that no longer
// matches its file fails the build, so a Tour can't drift from its source

import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';

// Through the docs' dependencies, which resolve from wherever the build bundles this file
const resolveFrom = createRequire(import.meta.url).resolve;

/** The lines of `src/scene.ts` in the starter `scene`, such as `lit`. */
const linesOf = (scene: string) =>
  readFileSync(resolveFrom(`@typegpu/create-kit/scenes/${scene}/scene.ts`), 'utf8')
    .trimEnd()
    .split('\n');

/** The index of the one line that holds `pattern`. */
function lineWith(lines: readonly string[], pattern: string, scene: string) {
  const found = lines.flatMap((line, i) => (pattern && line.includes(pattern) ? [i] : []));
  if (found.length === 1) return found[0];
  const where =
    found.length === 0 ? 'on no line' : `on lines ${found.map((i) => i + 1).join(', ')}`;
  throw new Error(`"${pattern}" is ${where} of the starter ${scene}/scene.ts; name one line.`);
}

/** The index of the line that ends the statement or member starting on line `start`. */
function endOf(lines: readonly string[], start: number, scene: string) {
  let depth = 0;
  for (let i = start; i < lines.length; i++) {
    for (const char of lines[i]) {
      if ('([{'.includes(char)) depth++;
      else if (')]}'.includes(char)) depth--;
    }
    if (depth <= 0 && /[;,}]$/.test(lines[i])) return i;
  }
  throw new Error(`Line ${start + 1} of the starter ${scene}/scene.ts starts what never ends.`);
}

/**
 * The lines of a starter's `scene.ts` as written, from the line holding `from` to the end of the
 * statement that starts on the line holding `to`. Throws unless each is on exactly one line.
 */
export function sliceStarter(scene: string, from: string, to: string) {
  const lines = linesOf(scene);
  const start = lineWith(lines, from, scene);
  const last = lineWith(lines, to, scene);
  if (last < start)
    throw new Error(`"${to}" comes before "${from}" in the starter ${scene}/scene.ts.`);
  return lines.slice(start, endOf(lines, last, scene) + 1).join('\n');
}

/**
 * A starter's `scene.ts` from its first line to the end of the statement that starts on the line
 * holding `to`, or the whole file once only closing brackets are left.
 */
export function fileSoFar(scene: string, to: string) {
  const lines = linesOf(scene);
  const end = endOf(lines, lineWith(lines, to, scene), scene) + 1;
  const whole = lines.slice(end).every((line) => /^[\s)\]};,]*$/.test(line));
  return (whole ? lines : lines.slice(0, end)).join('\n');
}
