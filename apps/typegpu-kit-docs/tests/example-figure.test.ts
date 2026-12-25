import { frames, scope, type Frame } from '@typegpu/kit';
import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { describe, expect, it } from 'vitest';
import { examples } from '../src/examples/examples.ts';
import {
  build,
  optionsOf,
  start,
  stepsOf,
  type Embed,
  type SceneStep,
} from '../src/components/viz/example.ts';
import * as loupe from '../src/components/viz/loupe.ts';
import { driven, fromDisk } from 'typegpu-kit-examples/testing';

/** Builds `embed` as an ExampleFigure does, on a recording root, and runs it until it is ready. */
async function embedded(embed: Embed, texels?: number) {
  const recording = recordingRoot({ features: ['indirect-first-instance'] });
  const { root } = recording;
  const surface = offscreenSurface(root, { width: 64, height: 40, format: 'bgra8unorm' });
  const target = offscreenSurface(root, { width: 32, height: 32, format: 'bgra8unorm' });

  const its = scope(root);
  const built = await build(embed, its, surface, fromDisk);
  const { scene } = built;
  const lens = texels === undefined ? undefined : loupe.create(root, surface.format, texels);
  const loop = frames.create(root, (frame: Frame) => {
    scene.frame(frame);
    lens?.draw(frame, surface.texture, target, 32, 20);
  });

  const { run, warmUp } = driven(loop, scene.ready);
  await warmUp();

  const destroy = () => {
    loop.destroy();
    lens?.destroy();
    scene.destroy?.();
    its.destroy();
    target.destroy();
    surface.destroy();
  };
  return { ...recording, built, run, destroy };
}

/** The value of each attribute of each `<ExampleFigure>` in `source`, a page's MDX. */
function figuresIn(source: string): Record<string, unknown>[] {
  const figures: Record<string, unknown>[] = [];
  const tag = '<ExampleFigure';

  for (let at = source.indexOf(tag); at !== -1; at = source.indexOf(tag, at + tag.length)) {
    const attributes: Record<string, unknown> = {};
    let i = at + tag.length;

    const skip = () => {
      while (/\s/.test(source[i] ?? '')) i++;
    };

    for (skip(); source[i] !== '>' && !source.startsWith('/>', i); skip()) {
      const name = /^[A-Za-z]+/.exec(source.slice(i))?.[0];
      if (!name) throw new Error(`Can't read the ExampleFigure at ${source.slice(at, i + 20)}`);
      i += name.length;
      if (source[i] !== '=') {
        attributes[name] = true;
        continue;
      }

      i += 1;
      if (source[i] === '"') {
        const end = source.indexOf('"', i + 1);
        attributes[name] = source.slice(i + 1, end);
        i = end + 1;
        continue;
      }

      // An expression in braces, which may hold strings with braces of their own.
      const from = i;
      let depth = 0;
      let quote: string | undefined;
      do {
        const char = source[i];
        if (quote) {
          if (char === '\\') i++;
          else if (char === quote) quote = undefined;
        } else if (`'"\``.includes(char)) quote = char;
        else if (char === '{') depth++;
        else if (char === '}') depth--;
        i++;
      } while (depth > 0);
      attributes[name] = new Function(`return (${source.slice(from + 1, i - 1)});`)();
    }

    figures.push(attributes);
  }
  return figures;
}

const pages = import.meta.glob<string>('../src/content/docs/**/*.mdx', {
  eager: true,
  query: '?raw',
  import: 'default',
});

const figures = Object.entries(pages).flatMap(([path, source]) =>
  figuresIn(source).map((attributes, i): [string, Record<string, unknown>] => [
    `${path.replace('../src/content/docs/', '')} #${i + 1}`,
    attributes,
  ]),
);

describe.runIf(figures.length > 0).each(figures)('the figure in %s', (_name, attributes) => {
  const steps = (attributes.steps as SceneStep[] | undefined) ?? [];
  const values = (attributes.values as Embed['values'] | undefined) ?? {};
  const stepped = stepsOf(values, steps);

  it('runs its example with its controls, values, steps and loupe, and frees it', async () => {
    const key = attributes.example as string;
    const example = examples.find((each) => each.key === key);
    expect(example, `an example ${key}`).toBeDefined();

    const texels = attributes.loupe ? loupe.TEXELS : undefined;
    const embed: Embed = {
      key,
      options: optionsOf(example?.card, attributes.options as Record<string, unknown>),
      controls: (attributes.controls as string[] | undefined) ?? [],
      values: stepped[0] ?? values,
    };

    const { built, run, destroy } = await embedded(embed, texels);
    await run(3);

    // On from the first step, and back to it
    const { settings } = built.scene;
    for (const step of [...stepped.slice(1), ...stepped.slice(0, 1)]) {
      await start(key, settings, step);
      expect(settings?.values).toMatchObject(step);
      await run(3);
    }
    destroy();
  });
});
