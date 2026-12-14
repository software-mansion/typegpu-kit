// Pure parser for SKILL.md's "Find it before you build it" index so humans and coding agents share
// one source of truth.

import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';

export interface TaskLink {
  readonly label: string;
  /** Rooted site path (without base prefix), e.g. `/kit/lighting/#shadows` or `/examples/robot-arm/`. */
  readonly href: string;
}

export interface TaskSegment {
  readonly text: string;
  readonly code: boolean;
}

export interface TaskItem {
  /** What the reader wants to build (before the first `: `), preserving inline backticks. */
  readonly need: string;
  /** Concise fallback note when the row carries prose beyond code spans and links. */
  readonly note: string;
  /** Code spans mentioned in the item (modules, APIs, subpaths). */
  readonly modules: readonly string[];
  /** Docs guide links mapped to rooted site paths. */
  readonly guideLinks: readonly TaskLink[];
  /** Example links mapped to rooted site paths (`/examples/<key>/`). */
  readonly exampleLinks: readonly TaskLink[];
  /** Lowercased text used for client-side instant filtering. */
  readonly search: string;
}

export interface TaskGroup {
  readonly heading: string;
  readonly id: string;
  readonly items: readonly TaskItem[];
}

const SECTION = /^## Find it before you build it\r?\n([\s\S]*?)(?=^## |(?![\s\S]))/m;
const LINK = /\[((?:[^\]`]|`[^`]*`)+)\]\(([^)\s]+)\)/g;
const CODE = /`([^`]+)`/g;

const slugOf = (heading: string) =>
  heading
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '');

/** Splits inline backtick code spans into plain and code segments for safe rendering. */
export function splitCode(text: string): TaskSegment[] {
  const parts: TaskSegment[] = [];
  let index = 0;
  for (const match of text.matchAll(CODE)) {
    const start = match.index ?? 0;
    if (start > index) parts.push({ text: text.slice(index, start), code: false });
    parts.push({ text: match[1]!, code: true });
    index = start + match[0].length;
  }
  if (index < text.length) parts.push({ text: text.slice(index), code: false });
  return parts;
}

interface ConvertedLink {
  readonly kind: 'guide' | 'example';
  readonly href: string;
  /** True for non-Markdown source files (e.g. a recipe `.ts` file) mapped to their parent guide. */
  readonly secondary?: boolean;
}

/** Converts a relative `../../docs/...` link from `SKILL.md` into a rooted site path. */
export function convertSkillHref(raw: string): ConvertedLink {
  if (!raw.startsWith('../../docs/')) {
    throw new Error(`Expected a ../../docs/ link in SKILL.md index, got: ${raw}`);
  }
  const relative = raw.slice('../../docs/'.length);
  const hashIndex = relative.indexOf('#');
  const pathPart = hashIndex >= 0 ? relative.slice(0, hashIndex) : relative;
  const anchor = hashIndex >= 0 ? relative.slice(hashIndex + 1) : '';

  if (pathPart.startsWith('examples/')) {
    const key = pathPart.slice('examples/'.length).split('/')[0];
    if (!key) throw new Error(`Missing example key in SKILL.md link: ${raw}`);
    return { kind: 'example', href: `/examples/${key}/` };
  }

  if (pathPart.endsWith('.md')) {
    const slug = pathPart.slice(0, -3).replace(/(^|\/)index$/, '');
    const base = slug ? `/${slug}/` : '/';
    return { kind: 'guide', href: anchor ? `${base}#${anchor}` : base };
  }

  if (pathPart.startsWith('recipes/')) {
    const recipe = pathPart.slice('recipes/'.length).split('/')[0];
    if (!recipe) throw new Error(`Missing recipe slug in SKILL.md link: ${raw}`);
    return { kind: 'guide', href: `/recipes/${recipe}/`, secondary: true };
  }

  throw new Error(`Unsupported SKILL.md index link target: ${raw}`);
}

/** Extracts plain prose from the right side of an item when it adds guidance beyond bare links/codes. */
function buildNote(rest: string, modules: readonly string[]): string {
  // Remove markdown links along with prose connectors that only introduced those links
  const withoutLinks = rest
    .replace(/,?\s*which\s+\[[^\]]+\]\([^)\s]+\)\s+explains\.?/gi, '')
    .replace(/,?\s*as in\s+\[[^\]]+\]\([^)\s]+\)\.?/gi, '')
    .replace(LINK, '')
    .replace(/;\s*(?:[,;.\s])*$/g, '')
    .replace(/,\s*(?:and|or)?\s*(?=[.,;:]|$)/gi, '')
    .replace(/\b(?:and|or)\s*(?=[.;]|$)/gi, '')
    .replace(/\s+([,;:.])/g, '$1')
    .replace(/([,;])\s*([,;:.])/g, '$2')
    .replace(/^[\s,;:.]+|[\s,;]+$/g, '')
    .replace(/\s+/g, ' ')
    .trim();

  if (!withoutLinks) return '';

  // Skip notes that are only code spans and punctuation/conjunctions already shown as chips
  const withoutCodes = withoutLinks
    .replace(CODE, '')
    .replace(/\b(?:with|or|and|from|via|through|in|on|of|a|the|to|for|as)\b/gi, '')
    .replace(/[^a-z0-9]+/gi, '');
  if (modules.length > 0 && withoutCodes.length < 10) return '';

  return withoutLinks.endsWith('.') ? withoutLinks : `${withoutLinks}.`;
}

/** Finds the first `: ` outside inline backticks so code like `` `out: pass.out` `` is not split. */
function findNeedSeparator(line: string): number {
  let inCode = false;
  for (let i = 0; i < line.length - 1; i++) {
    if (line[i] === '`') {
      inCode = !inCode;
      continue;
    }
    if (!inCode && line[i] === ':' && line[i + 1] === ' ') return i;
  }
  return -1;
}

function parseItem(line: string, heading: string): TaskItem {
  const separator = findNeedSeparator(line);
  const need = (separator >= 0 ? line.slice(0, separator) : line).trim();
  const rest = (separator >= 0 ? line.slice(separator + 2) : '').trim();

  const guideMap = new Map<string, { label: string; secondary: boolean }>();
  const exampleMap = new Map<string, string>();

  for (const match of line.matchAll(LINK)) {
    const label = match[1]!.replace(/`/g, '').trim();
    const rawHref = match[2]!;
    const converted = convertSkillHref(rawHref);

    if (converted.kind === 'example') {
      if (!exampleMap.has(converted.href)) exampleMap.set(converted.href, label);
    } else {
      const existing = guideMap.get(converted.href);
      const secondary = Boolean(converted.secondary);
      if (!existing || (existing.secondary && !secondary)) {
        guideMap.set(converted.href, { label, secondary });
      }
    }
  }

  const modules: string[] = [];
  const seenModules = new Set<string>();
  const addCode = (source: string) => {
    for (const match of source.matchAll(CODE)) {
      const code = match[1]!.trim();
      if (code && !seenModules.has(code)) {
        seenModules.add(code);
        modules.push(code);
      }
    }
  };
  // Prefer code spans from the recommendation side first, then any named in the need itself
  addCode(rest);
  addCode(need);

  const guideLinks: TaskLink[] = [...guideMap.entries()].map(([href, { label }]) => ({
    label,
    href,
  }));
  const exampleLinks: TaskLink[] = [...exampleMap.entries()].map(([href, label]) => ({
    label,
    href,
  }));
  const note = buildNote(rest, modules);

  const search = [
    heading,
    need.replace(/`/g, ''),
    rest.replace(LINK, '$1').replace(/`/g, ''),
    ...modules,
    ...guideLinks.map((each) => `${each.label} ${each.href}`),
    ...exampleLinks.map((each) => `${each.label} ${each.href}`),
  ]
    .join(' ')
    .toLowerCase();

  return { need, note, modules, guideLinks, exampleLinks, search };
}

/** Parses the "Find it before you build it" section of `SKILL.md` into grouped task items. */
export function parseTaskIndex(markdown: string): TaskGroup[] {
  const match = SECTION.exec(markdown);
  if (!match) {
    throw new Error('Could not find "## Find it before you build it" section in SKILL.md.');
  }

  const groups: { heading: string; id: string; items: TaskItem[] }[] = [];
  let current: { heading: string; id: string; items: TaskItem[] } | undefined;

  for (const rawLine of match[1]!.split(/\r?\n/)) {
    const groupMatch = /^- (.+)$/.exec(rawLine);
    if (groupMatch) {
      const heading = groupMatch[1]!.trim();
      current = { heading, id: slugOf(heading), items: [] };
      groups.push(current);
      continue;
    }

    const itemMatch = /^  - (.+)$/.exec(rawLine);
    if (itemMatch) {
      if (!current) {
        throw new Error(`Task item appeared before any group heading: ${rawLine}`);
      }
      current.items.push(parseItem(itemMatch[1]!.trim(), current.heading));
    }
  }

  if (groups.length === 0) {
    throw new Error('Parsed zero groups from "Find it before you build it" in SKILL.md.');
  }

  return groups;
}

/** Resolves `@typegpu/kit`'s shipped `SKILL.md` from anywhere the docs bundle or tests run. */
export function defaultSkillPath(): string {
  const resolveFrom = createRequire(import.meta.url).resolve;
  const kitRoot = dirname(dirname(resolveFrom('@typegpu/kit')));
  return join(kitRoot, 'skills/typegpu-kit/SKILL.md');
}

/** Loads and parses the live `SKILL.md` task index. */
export function loadTaskIndex(filePath = defaultSkillPath()): TaskGroup[] {
  return parseTaskIndex(readFileSync(filePath, 'utf8'));
}
