import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, posix } from 'node:path';
import { moved } from '../build/moved.ts';
import { buildIndex, rowsOf } from '../components/site/nav.ts';
import { cardMarkdown, sentence } from './card.ts';
import { moduleById, type ModuleContract } from './contract.ts';
import { extractContracts, repoRoot } from './extract.ts';
import { convertPage, frontmatterOf, modulesOf, relink } from './markdown.ts';
import { relinked, splitPages } from './split.ts';

/** The kit's guide for coding agents, an Agent Skill that TanStack Intent finds by the package's keyword. */
export const skillFile = join(repoRoot, 'packages/typegpu-kit/skills/typegpu-kit/SKILL.md');
/** Where the kit's docs/ is written, two folders above the skill. Not checked in. */
export const docsDir = join(repoRoot, 'packages/typegpu-kit/docs');
export const pagesDir = join(repoRoot, 'apps/typegpu-kit-docs/src/content/docs');
export const examplesDir = join(repoRoot, 'packages/typegpu-kit-examples/src');
/** Whole programs, one a task, and the starter scenes of `npm create @typegpu/kit`. */
export const programsDir = join(repoRoot, 'packages/typegpu-kit-examples/programs');
const startersDir = join(repoRoot, 'packages/typegpu-create-kit/scenes');
/** The site's figures. A folder named for a recipe holds the files that recipe shows. */
export const vizDir = join(repoRoot, 'apps/typegpu-kit-docs/src/components/viz');
/** Project setup, whose setup between its BEGIN:setup and END:setup comments names the patches. */
export const setupPage = join(pagesDir, 'setup.mdx');

/** The kit's version, from its package.json, which the site's Markdown names. */
export const kitVersion = (): string =>
  JSON.parse(readFileSync(join(repoRoot, 'packages/typegpu-kit/package.json'), 'utf8')).version;

const site = 'https://docs.swmansion.com/typegpu-kit/';

/** Every module in docs/, a line each: what it is for, its card, its guide and an example. */
export const modulesFile = 'modules.md';

/** A module's card in docs/: `api/taa.md`. */
export const cardFile = (contract: ModuleContract) => `api/${contract.id.split('/')[1]}.md`;

/** The examples' files that belong to the docs site's host, which runs them, rather than to the kit. */
export const harnessFiles = ['contract.ts', 'hosts.ts', 'settings.ts', 'ui.ts', 'assets.ts'];

/**
 * docs/modules.md: a line per module with what it is for, its card, its section in `sections` and,
 * when an example calls it, the first of those the `skill` or their use picks. `example` links one,
 * as a page does.
 */
export function renderModules(
  contracts: readonly ModuleContract[],
  sections: ReadonlyMap<string, string>,
  skill: string,
  example?: (slug: string) => string,
) {
  const files = exampleFiles();
  const picks = skillPicks(skill, contracts);
  const lines = contracts.map((contract) => {
    const [key] = examplesOf(contract, files, picks);
    const from = contract.specifier === contract.package ? '' : ` from \`${contract.specifier}\``;
    const guide = sections.get(contract.id);
    return [
      `- [\`${contract.namespace}\`](${cardFile(contract)})${from}: ${sentence(contract.summary)}`,
      ...(guide ? [`[Guide](${guide})`] : []),
      ...(key
        ? [`[${key}](${relink(`/examples/${key}/`, modulesFile, modulesFile, example)})`]
        : []),
    ].join(' ');
  });

  return [
    '# Modules',
    '',
    `Each module links its card: its calls, options and members, and what it binds in a stage. Import it from \`${contracts[0]?.package}\` unless its line says otherwise.`,
    '',
    ...lines,
    '',
  ].join('\n');
}

/**
 * The docs site's pages that ship as Markdown, all but 404 and the map, which `modules.md` stands
 * for: each page's collection id, `kit/frames`, and its file.
 */
export function pageFiles(dir = pagesDir) {
  return readdirSync(dir, { recursive: true, encoding: 'utf8' })
    .map((file) => file.replaceAll('\\', '/'))
    .filter((file) => /\.mdx?$/.test(file) && !/(^|\/)_/.test(file))
    .map((file) => ({ id: file.replace(/\.mdx?$/, ''), file: join(dir, file) }))
    .filter(({ id }) => id !== '404' && id !== 'map')
    .toSorted((a, b) => a.id.localeCompare(b.id));
}

/**
 * Every example's source as docs/ ships it, by path from docs/: its `.ts` files and `meta.json`
 * under `examples/<name>/`, and the files they share in `examples/`. Not tests, markup or assets.
 */
export function exampleFiles(dir = examplesDir) {
  const files = new Map<string, string>();
  const paths = readdirSync(dir, { recursive: true, encoding: 'utf8' })
    .map((file) => file.replaceAll('\\', '/'))
    .filter(
      (path) =>
        (/\.tsx?$/.test(path) && !/\.test(\.gpu)?\.tsx?$/.test(path)) ||
        (path.includes('/') && path.endsWith('/meta.json')),
    )
    .toSorted();
  for (const path of paths) files.set(`examples/${path}`, readFileSync(join(dir, path), 'utf8'));
  return files;
}

/**
 * Each recipe's files, which its page shows in parts, whole beside its Markdown by path from docs/:
 * `recipes/lit-models/look.ts`, from the figure that runs them.
 */
export function recipeFiles(pages = pageFiles(), dir = vizDir) {
  const files = new Map<string, string>();
  for (const { id } of pages) {
    const folder = join(dir, id.replace(/^recipes\//, ''));
    if (!id.startsWith('recipes/') || !existsSync(folder)) continue;
    for (const file of readdirSync(folder)
      .filter((each) => each.endsWith('.ts'))
      .toSorted()) {
      files.set(`${id}/${file}`, readFileSync(join(folder, file), 'utf8'));
    }
  }
  return files;
}

/** What each starter scene is, by its name in docs/programs/, and its folder in the starter. */
const starters = {
  'full-screen-shader': ['shader', 'One fragment shader over the whole screen, as on Shadertoy.'],
  'lit-box': ['lit', 'A lit mesh on a floor with a sun shadow: the smallest 3D scene.'],
  swirl: ['simulation', 'Particles stepped by a compute shader at a fixed rate.'],
  finished: [
    'finished',
    'An HDR scene with a shadow, bloom and the final pass: the frame to grow.',
  ],
} as const;

/** Every whole program, by path from docs/: `programs/click-to-select.ts`. */
export function programFiles() {
  const files = new Map<string, string>();
  for (const [name, [folder, line]] of Object.entries(starters)) {
    const scene = readFileSync(join(startersDir, folder, 'scene.ts'), 'utf8');
    files.set(`programs/${name}.ts`, `// ${line}\n${scene}`);
  }
  for (const file of readdirSync(programsDir).toSorted())
    files.set(`programs/${file}`, readFileSync(join(programsDir, file), 'utf8'));
  return files;
}

/** docs/examples/README.md: what an example is, which files are the host's, and how to run one. */
export function examplesReadme() {
  const harness = harnessFiles.map((file) => `\`${file}\``);
  return `# Examples

Each directory holds one example. Its \`scene.ts\` exports \`createScene(root, surface, options?)\`, which builds the example's modules and returns a scene, whose \`frame(frame)\` records a frame. Its \`root\` is a \`Scope\`, which compiles the scene and frees what it made. The modules beside it are the example's own.

${harness.slice(0, -1).join(', ')} and ${harness.at(-1)} here, and an example's own \`ui.ts\` and \`assets.ts\`, belong to the docs site's host, which runs every example with its settings panel, buttons and files. They are not part of \`@typegpu/kit\`, and a program of your own needs none of them. The other files here are helpers several examples share.

Run an example on a canvas with \`web.host\` from \`@typegpu/kit/web\`:

\`\`\`ts
import * as web from '@typegpu/kit/web';
import { createScene } from './slime-mould/scene.ts';

web.host(createScene, { canvas: document.querySelector('canvas')! });
\`\`\`

An example with an \`assets.ts\` takes its loaded files as the scene's options: \`web.host(createScene, { canvas, options })\`.
`;
}

export interface Docs {
  /** Every file of docs/, by its path there. */
  readonly files: ReadonlyMap<string, string>;
  /** Each module's section, from docs/: `kit/frames.md`, `kit/finish.md#bloom`. */
  readonly sections: ReadonlyMap<string, string>;
}

/** Pages read from start to end, which stay in one file. */
const whole = (path: string) => /^(tutorials\/|migrating-to-)/.test(path);

/**
 * The pages as Markdown, long ones in parts, each module's card and modules.md, in memory, as docs/
 * and the site serve them. `example` gives an example's file from its slug where a page links it, by
 * default its folder.
 */
export function renderPages(
  contracts: readonly ModuleContract[],
  example?: (slug: string) => string,
): Docs {
  const pages = new Map<string, string>();
  const shown = new Map<string, string>();
  for (const { id, file } of pageFiles()) {
    const page = convertPage(id, readFileSync(file, 'utf8'), {
      card: (each) => cardFile(moduleById(contracts, each)),
      index: modulesFile,
      example,
    });
    pages.set(page.path, page.text);
    for (const [each, anchor] of page.modules)
      shown.set(each, `${page.path}${anchor ? `#${anchor}` : ''}`);
  }

  const { files: split, placeOf } = splitPages(pages, whole);
  const files = new Map(split);
  const sections = new Map([...shown].map(([each, place]) => [each, placeOf(place)]));

  // A page that moved keeps its Markdown address, as a pointer to where its content is
  for (const [from, to] of Object.entries(moved)) {
    const [page = '', anchor] = to.split('#');
    const target = placeOf(`${page.replace(/\/$/, '')}.md${anchor ? `#${anchor}` : ''}`);
    const href = posix.relative(posix.dirname(from), target);
    files.set(`${from}.md`, `# Moved\n\nThis page is at [${target}](${href}).\n`);
  }

  const skill = readFileSync(skillFile, 'utf8');
  const code = exampleFiles();
  const picks = skillPicks(skill, contracts);
  for (const contract of contracts) {
    const file = cardFile(contract);
    const guide = sections.get(contract.id);
    const users = examplesOf(contract, code, picks).map(
      (key) => `[${key}](${relink(`/examples/${key}/`, file, modulesFile, example)})`,
    );
    const links = [
      ...(guide ? [`Guide: [${guide}](${posix.relative('api', guide)}).`] : []),
      ...(users.length > 0 ? [`Examples: ${users.join(', ')}.`] : []),
      `Source: \`${contract.file}\`.`,
    ];
    const [page = ''] = shown.get(contract.id)?.split('#') ?? [];
    const joined = joinedIn(pages.get(page) ?? '', contract.namespace);
    files.set(file, `${cardMarkdown(contract, contracts, links.join(' '), joined)}\n`);
  }

  files.set(modulesFile, renderModules(contracts, sections, skill, example));
  return { files, sections };
}

/**
 * The shortest block of a page that joins the module to a shader of the author's own, else the first
 * that uses the module.
 */
function joinedIn(page: string, namespace: string) {
  const uses = new RegExp(`\\b${namespace}\\.\\w`);
  const blocks = [...page.matchAll(/^```tsx?\n([^]*?)\n```$/gm)]
    .map(([, code = '']) => code)
    .filter((code) => uses.test(code));
  const shaders = blocks.filter((code) => code.includes("'use gpu'"));
  return shaders.toSorted((a, b) => a.length - b.length)[0] ?? blocks[0];
}

const idOf = (path: string) => path.replace(/\.md$/, '');

/** Pages for people learning the kit, which docs/ links on the site rather than ship. */
const siteOnly = (id: string) =>
  /^(tutorials|getting-started|how-to-read|starter-scenes)(\/|$)/.test(id);

/**
 * docs/, in memory: the pages, the cards, modules.md, the programs, the examples and the recipes'
 * files.
 */
export function renderDocs(contracts: readonly ModuleContract[]): Docs {
  const { files, sections } = renderPages(contracts);
  const all = new Map(
    [...files]
      .filter(([path]) => !siteOnly(idOf(path)))
      .map(([path, text]) => [
        path,
        relinked(text, (href) => {
          const [target = '', anchor] = href.split('#');
          const id = idOf(posix.join(posix.dirname(path), target));
          return siteOnly(id) ? `${site}${id}/${anchor ? `#${anchor}` : ''}` : href;
        }),
      ]),
  );
  for (const [path, text] of programFiles()) all.set(path, text);
  for (const [path, text] of exampleFiles()) all.set(path, text);
  for (const [path, text] of recipeFiles()) all.set(path, text);
  all.set('examples/README.md', examplesReadme());
  return { files: all, sections };
}

/** How a module's entry names it: its namespace, or the names it exports flat. */
function namesOf(contract: ModuleContract) {
  if (!contract.flat) return contract.namespace;
  const factories = [...new Set(contract.factories.map((factory) => factory.name))];
  const names = factories.length > 0 ? factories : contract.functions;
  return names.length > 0 ? names.join(', ') : contract.namespace;
}

/** The files of docs/ the skill names, as `kit/finish.md` or `examples/forest/`. */
export const pathsOf = (skill: string) => [
  ...new Set(
    [...skill.matchAll(/`((?:api|concepts|examples|kit|programs|recipes|setup)\/[^`]*)`/g)].map(
      ([, path]) => path!,
    ),
  ),
];

/**
 * Each example the skill names, with the names its sentence puts in code before it, since the
 * example before: `ao` for robot-arm in "Creases: `ao`; `examples/robot-arm/`".
 */
export function exampleLinks(skill: string) {
  const links: { href: string; names: string[] }[] = [];
  const parts = skill.split('\n').flatMap((line) => line.split(/(?<=\.`?) /));
  for (const part of parts) {
    let names: string[] = [];
    for (const [, code] of part.matchAll(/`([^`]+)`/g)) {
      if (code!.startsWith('examples/')) {
        links.push({ href: code!, names });
        names = [];
      } else if (!code!.endsWith('.md')) names.push(...(code!.match(/\b[a-zA-Z]\w*/g) ?? []));
    }
  }
  return links;
}

/** Each namespace's examples, in order, that the skill links after naming it. */
function skillPicks(skill: string, contracts: readonly ModuleContract[]) {
  const known = new Set(contracts.filter((each) => !each.flat).map((each) => each.namespace));
  const picks = new Map<string, string[]>();
  for (const { href, names } of exampleLinks(skill)) {
    const key = href.match(/^examples\/([\w-]+)\//)?.[1];
    if (!key) continue;
    for (const name of names.filter((each) => known.has(each))) {
      picks.set(name, [...new Set([...(picks.get(name) ?? []), key])]);
    }
  }
  return picks;
}

/**
 * Up to three examples for a module: those the skill links beside it, then those whose files call
 * it most.
 */
function examplesOf(
  contract: ModuleContract,
  files: ReadonlyMap<string, string>,
  picks: ReadonlyMap<string, string[]>,
) {
  const calls = new RegExp(`\\b${contract.namespace}\\.`, 'g');
  const count = (key: string) =>
    [...files]
      .filter(([path]) => path.startsWith(`examples/${key}/`))
      .reduce((sum, [, text]) => sum + (text.match(calls)?.length ?? 0), 0);
  const users = contract.usedBy
    .filter((key) => !key.startsWith('hosts/'))
    .map((key) => [key, count(key)] as const)
    .toSorted((a, b) => b[1] - a[1])
    .map(([key]) => key);
  // A pick whose files never call the module came from a sentence naming several
  const picked = (picks.get(contract.namespace) ?? []).filter((key) => count(key) > 0);
  return [...new Set([...picked, ...users])].slice(0, 3);
}

/** A module's guide and examples, as paths from a file `root` names the package's folder from. */
function pointersOf(
  contract: ModuleContract,
  docs: Docs,
  picks: ReadonlyMap<string, string[]>,
  root: string,
) {
  const examples = examplesOf(contract, docs.files, picks).map(
    (key) => `${root}docs/examples/${key}/`,
  );
  return [
    `Guide: ${root}docs/${docs.sections.get(contract.id) ?? modulesFile}.`,
    examples.length > 0 ? `Examples: ${examples.join(', ')}.` : undefined,
  ]
    .filter(Boolean)
    .join(' ');
}

/**
 * The comments that open each module's declaration file in dist/, by its path there
 * (`render/ao.d.ts`): what the module is, its guide and examples, and where every module is listed,
 * as paths from that file. Agents read declarations before docs, so each one names where to read
 * next.
 */
export function declarationHeaders(
  contracts: readonly ModuleContract[],
  docs: Docs,
  skill: string,
) {
  const picks = skillPicks(skill, contracts);
  const headers = new Map<string, string[]>();
  for (const contract of contracts) {
    if (contract.vendored) continue;
    const path = contract.file.replace(/^src\//, '').replace(/\.tsx?$/, '.d.ts');
    // From dist/ and the folders below it, up to the package's folder
    const root = '../'.repeat(path.split('/').length);
    const lines = headers.get(path) ?? [
      `Every module: ${root}docs/modules.md. Rules and tasks: ${root}skills/typegpu-kit/SKILL.md.`,
    ];
    // Before the line naming every module
    lines.splice(
      -1,
      0,
      `\`${namesOf(contract)}\`: ${sentence(contract.summary)} ${pointersOf(contract, docs, picks, root)}`,
    );
    headers.set(path, lines);
  }
  return new Map(
    [...headers].map(([path, lines]) => [path, lines.map((line) => `// ${line}`).join('\n')]),
  );
}

/**
 * `declaration`, the kit's dist/index.d.ts, with each `export * as name` preceded by its module's
 * summary and guide, so the barrel reads as a catalogue. Each comment shares its export's line, so
 * the declaration map's lines still match.
 */
export function annotatedIndex(
  declaration: string,
  contracts: readonly ModuleContract[],
  docs: Docs,
  skill: string,
) {
  const picks = skillPicks(skill, contracts);
  const main = contracts.filter((each) => each.specifier === each.package && !each.flat);
  return declaration.replace(/^export \* as (\w+) from .*$/gm, (line, name: string) => {
    const contract = main.find((each) => each.namespace === name);
    if (!contract) return line;
    return `/** ${sentence(contract.summary)} ${pointersOf(contract, docs, picks, '../')} */ ${line}`;
  });
}

/** A page of the site as /llms.txt lists it. */
export interface ListedPage {
  /** Its collection id: `kit/frames`, `index`. */
  readonly id: string;
  readonly title: string;
  readonly description?: string | undefined;
}

/** The pages /llms.txt lists, under the sidebar's groups and in its order, each page once. */
export function llmsGroups(contracts: readonly ModuleContract[]) {
  const listed = new Map(
    pageFiles().map(({ id, file }) => {
      const source = readFileSync(file, 'utf8');
      const { fields } = frontmatterOf(source);
      const page: ListedPage = {
        id,
        title: fields.get('title') ?? id,
        description: fields.get('description'),
      };
      return [id === 'index' ? '' : id, { page, modules: modulesOf(source) }] as const;
    }),
  );
  const pages = [...listed].map(([id, { page, modules }]) => ({
    id,
    title: page.title,
    modules: modules.map((each) => ({ id: each })),
  }));

  return buildIndex(contracts, pages).map((group) => ({
    label: group.label,
    pages: [
      ...new Set(
        rowsOf(group)
          .filter((row) => !row.block)
          .map((row) => row.page),
      ),
    ].flatMap((id) => listed.get(id)?.page ?? []),
  }));
}

/** Where an agent with the kit installed reads instead of the site, which may describe another version. */
const installed =
  'If `@typegpu/kit` is installed, read `node_modules/@typegpu/kit/docs/` and its `skills/typegpu-kit/SKILL.md` instead of this site. They match the installed code.';

/**
 * /llms.txt: the site's pages as Markdown, in `groups` of the sidebar's order, each with its
 * description, under the kit's `version`. `href` gives a Markdown file's address, `kit/frames.md`.
 */
export function renderLlms(
  groups: readonly { readonly label: string; readonly pages: readonly ListedPage[] }[],
  href: (path: string) => string,
  version: string,
) {
  const line = (page: ListedPage) =>
    `- [${page.title}](${href(`${page.id}.md`)})${page.description ? `: ${page.description}` : ''}`;

  return [
    '# TypeGPU Kit',
    '',
    "> GPU modules on TypeGPU for WebGPU and React Native. A module borrows the caller's TypeGPU root and records into the encoder or pass it is given; the caller owns the device, the loop and the submit.",
    '',
    `These pages describe \`@typegpu/kit\` ${version}. ${installed}`,
    '',
    `Every page is served as Markdown at its address with \`.md\` in place of the trailing slash. [${modulesFile}](${href(modulesFile)}) says what each module is for, and links its card with every option and member, its guide and an example. A long page lists its parts, a file each.`,
    ...groups.flatMap((group) => ['', `## ${group.label}`, '', ...group.pages.map(line)]),
    '',
  ].join('\n');
}

/** A page of the site as Markdown, its title followed by the kit's `version` it describes. */
export function stamped(text: string, version: string) {
  const stamp = `> \`@typegpu/kit\` ${version}. If it is installed, read \`node_modules/@typegpu/kit/docs/\` instead.`;
  const title = /^# .*\n/.exec(text)?.[0] ?? '';
  return `${title}${title ? '\n' : ''}${stamp}\n\n${text.slice(title.length).replace(/^\n/, '')}`;
}

/** Writes docs/ into `dir`, emptying it first. */
export function writeDocs(dir: string, docs: Docs) {
  rmSync(dir, { recursive: true, force: true });
  for (const [path, text] of docs.files) {
    const file = join(dir, path);
    mkdirSync(dirname(file), { recursive: true });
    writeFileSync(file, text);
  }
}

/** The contracts; throws on the issues that keep them from matching the code. */
export function checkedContracts() {
  const { contracts, issues } = extractContracts();
  if (issues.length > 0) {
    throw new Error(
      [
        'The contracts disagree with the code; fix them first:',
        ...issues.map((each) => `- ${each}`),
      ].join('\n'),
    );
  }
  return contracts;
}

if (import.meta.main) {
  const contracts = checkedContracts();
  const docs = renderDocs(contracts);
  writeDocs(docsDir, docs);
  console.log(`Wrote ${docs.files.size} files into ${docsDir}.`);
}
