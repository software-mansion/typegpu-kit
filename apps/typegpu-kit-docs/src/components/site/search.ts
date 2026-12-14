import { callId, hrefOf, referenceOf, type Module } from './modules.ts';
import { areas, ESSENTIALS, type Page } from './nav.ts';
import type { TaskGroup } from './task-index.ts';
import { exampleHref, pageHref, rooted } from './urls.ts';

export type SearchKind = 'module' | 'symbol' | 'task' | 'guide' | 'example';

export interface SearchItem {
  readonly kind: SearchKind;
  readonly title: string;
  readonly subtitle: string;
  readonly href: string;
  readonly keywords: string;
  readonly meta?: string | undefined;
  readonly boost: number;
}

export interface SearchExample {
  readonly key: string;
  readonly title: string;
  readonly line: string;
  readonly description: string;
  readonly category: string;
}

/** Build the unified search index from module contracts, SKILL.md tasks, guides and examples. */
export function buildSearchIndex(input: {
  readonly modules: readonly Module[];
  readonly pages: readonly Page[];
  readonly tasks: readonly TaskGroup[];
  readonly examples: readonly SearchExample[];
}): SearchItem[] {
  const items: SearchItem[] = [];
  const { modules, pages, tasks, examples } = input;
  const essentialIds = new Set(
    areas.find((a) => a.label === ESSENTIALS)?.sections.flatMap((s) => s.modules) ?? [],
  );

  // 1. Modules + their primary calls and exports
  for (const mod of modules) {
    const href = hrefOf(modules, mod);
    if (!href) continue;
    const basePage = href.replace(/#.*$/, '');
    const essential = essentialIds.has(mod.id);
    const factoryNames = mod.factories.map((f) => f.name);
    const namedExports = [
      ...mod.functions,
      ...mod.accessors,
      ...mod.outputs,
      ...mod.schemas,
      ...mod.constants,
    ];

    items.push({
      kind: 'module',
      title: mod.namespace,
      subtitle: mod.summary,
      href,
      keywords: [
        mod.namespace,
        mod.specifier,
        mod.kind,
        essential ? 'essential core' : '',
        ...factoryNames.map((n) => `${mod.namespace}.${n}`),
        ...namedExports.map((n) => `${mod.namespace}.${n}`),
      ]
        .filter(Boolean)
        .join(' '),
      meta: essential ? 'Essential' : mod.kind !== 'module' ? mod.kind : undefined,
      boost: essential ? 90 : 60,
    });

    const seenSymbols = new Set<string>();
    for (const factory of mod.factories) {
      const qualified = `${mod.namespace}.${factory.name}`;
      if (seenSymbols.has(qualified)) continue;
      seenSymbols.add(qualified);
      items.push({
        kind: 'symbol',
        title: qualified,
        subtitle: factory.signature || mod.summary,
        href: `${basePage}#${callId(mod, factory.name)}`,
        keywords: `${qualified} ${factory.name} ${mod.namespace} ${factory.signature}`,
        meta: mod.namespace,
        boost: essential ? 72 : 52,
      });
    }

    const addExports = (names: readonly string[], group: string) => {
      for (const name of names) {
        const qualified = `${mod.namespace}.${name}`;
        if (seenSymbols.has(qualified)) continue;
        seenSymbols.add(qualified);
        items.push({
          kind: 'symbol',
          title: qualified,
          subtitle: mod.summary,
          href: `${basePage}#${referenceOf(mod)}`,
          keywords: `${qualified} ${name} ${mod.namespace} ${group}`,
          meta: mod.namespace,
          boost: essential ? 64 : 44,
        });
      }
    };
    addExports(mod.functions, 'gpu function');
    addExports(mod.accessors, 'accessor hook');
    addExports(mod.outputs, 'output');
    addExports(mod.schemas, 'schema');
    addExports(mod.constants, 'constant preset');
  }

  // 2. Task intents from SKILL.md ("Find it before you build it")
  for (const group of tasks) {
    for (const task of group.items) {
      const target = task.guideLinks[0] ?? task.exampleLinks[0];
      if (!target) continue;
      const mods = task.modules.join(', ');
      items.push({
        kind: 'task',
        title: task.need,
        subtitle: mods || target.label,
        href: rooted(target.href),
        keywords: [
          group.heading,
          task.need,
          ...task.modules,
          ...task.guideLinks.map((l) => l.label),
          ...task.exampleLinks.map((l) => l.label),
        ].join(' '),
        meta: group.heading,
        boost: 55,
      });
    }
  }

  // 3. Guide, tutorial, concept, recipe and setup pages
  for (const page of pages) {
    if (!page.id || page.id === '404' || page.id.startsWith('kit/')) continue;
    const section = page.id.startsWith('tutorials/')
      ? 'Tutorial'
      : page.id.startsWith('concepts/')
        ? 'Concept'
        : page.id.startsWith('recipes/')
          ? 'Recipe'
          : 'Guide';
    items.push({
      kind: 'guide',
      title: page.title,
      subtitle: page.description ?? '',
      href: pageHref(page.id),
      keywords: `${page.title} ${page.id.replace(/[-/]/g, ' ')} ${page.description ?? ''}`,
      meta: section,
      boost: page.id === 'getting-started' || page.id === 'concepts/how-the-kit-works' ? 85 : 68,
    });
  }

  // 4. All live examples, searchable by title, description, category and modules used
  const modulesByExample = new Map<string, string[]>();
  for (const mod of modules) {
    for (const key of mod.usedBy) {
      const list = modulesByExample.get(key) ?? [];
      list.push(mod.namespace);
      modulesByExample.set(key, list);
    }
  }

  for (const ex of examples) {
    const used = [...new Set(modulesByExample.get(ex.key) ?? [])];
    items.push({
      kind: 'example',
      title: ex.title,
      subtitle: ex.line || ex.description,
      href: exampleHref(ex.key),
      keywords: `${ex.key} ${ex.title} ${ex.category} ${ex.line} ${ex.description} ${used.join(' ')}`,
      meta: ex.category,
      boost: 48,
    });
  }

  return items;
}

const normalize = (value: string) => value.toLowerCase().trim();

/** Score one item against a normalized query and its whitespace-separated tokens. */
function scoreItem(item: SearchItem, q: string, tokens: readonly string[]): number {
  const title = item.title.toLowerCase();
  const subtitle = item.subtitle.toLowerCase();
  const keywords = item.keywords.toLowerCase();
  const haystack = `${title} ${subtitle} ${keywords}`;

  // Every query token must match somewhere in the item
  for (const token of tokens) {
    if (!haystack.includes(token)) return -1;
  }

  let score = item.boost;

  // Exact title / exact symbol match wins immediately
  if (title === q) {
    score += 1200;
  } else if (title.startsWith(q)) {
    score += 500;
  } else if (title.includes(q)) {
    score += 260;
  }

  // Symbol-style query like `passes.create` or `drawOf` gets strong preference for symbols/modules
  const looksLikeCode = q.includes('.') || /[A-Z]/.test(q);
  if (looksLikeCode && (item.kind === 'symbol' || item.kind === 'module')) {
    score += 180;
  }

  // Token-level field weighting
  for (const token of tokens) {
    if (title === token) score += 280;
    else if (title.startsWith(token) || title.includes(`.${token}`) || title.includes(` ${token}`))
      score += 140;
    else if (title.includes(token)) score += 90;
    else if (subtitle.includes(token)) score += 45;
    else if (keywords.includes(token)) score += 25;
  }

  // Slightly prefer concise titles on ties
  score -= Math.min(40, Math.floor(title.length / 4));
  return score;
}

/** Rank and deduplicate search items for `query`. */
export function searchItems(items: readonly SearchItem[], query: string, limit = 12): SearchItem[] {
  const q = normalize(query);
  if (!q) return [];
  const tokens = q.split(/\s+/).filter(Boolean);
  if (tokens.length === 0) return [];

  const scored: { item: SearchItem; score: number }[] = [];
  for (const item of items) {
    const score = scoreItem(item, q, tokens);
    if (score >= 0) scored.push({ item, score });
  }

  scored.sort((a, b) => b.score - a.score || a.item.title.localeCompare(b.item.title));

  const seen = new Set<string>();
  const out: SearchItem[] = [];
  for (const { item } of scored) {
    if (seen.has(item.href)) continue;
    seen.add(item.href);
    out.push(item);
    if (out.length >= limit) break;
  }
  return out;
}
