import { dirname, posix } from 'node:path';
import { linesOf, MANAGERS } from '../components/site/managers.ts';
import { terms } from '../components/site/terms.ts';
import { sliceStarter } from '../components/viz/beat.ts';

export interface PageOptions {
  /** A module's card where the page shows one, as Markdown. */
  readonly module: (id: string) => string;
  /** Where every module is listed, from the docs' root. */
  readonly index: string;
  /** An example's file from the docs' root, by its slug: `examples/lattice`, or `examples` for the
   * gallery. Default its folder, `examples/lattice/`. */
  readonly example?: ((slug: string) => string) | undefined;
}

export interface ConvertedPage {
  /** The file, from the docs' root: `kit/frames.md`. */
  readonly path: string;
  readonly text: string;
  /** The modules it shows, each with the anchor of its section, or `''` for the top. */
  readonly modules: ReadonlyMap<string, string>;
}

/** The Markdown file of the page with collection id `id`: `kit/frames.md`, `index.md`. */
export const markdownPath = (id: string) => `${id}.md`;

/** A heading's anchor as GitHub and Astro make it, with `seen` counting repeats. */
export function slugger() {
  const seen = new Map<string, number>();

  return (heading: string) => {
    const base = plainText(heading)
      .toLowerCase()
      .replace(/[^\p{L}\p{M}\p{N}\p{Pc}\- ]/gu, '')
      .replace(/ /g, '-');
    const count = seen.get(base) ?? 0;
    seen.set(base, count + 1);
    return count === 0 ? base : `${base}-${count}`;
  };
}

/**
 * The anchor of a `<Deep>` or a `<Beat>`, on the site and in Markdown: its `id`, or its title's as a
 * heading.
 */
export const deepAnchor = (title: string, id?: string) => id ?? slugger()(title);

/** A heading's text as it renders: no code marks, emphasis or link targets. */
const plainText = (markdown: string) =>
  markdown
    .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/[`*]/g, '')
    .trim();

/**
 * A page's frontmatter keys on one line each, unquoted, and its body. A key holding nested keys or
 * a block list reads as empty.
 */
export function frontmatterOf(source: string) {
  const match = /^---\n([\s\S]*?)\n---\n/.exec(source);
  const fields = new Map<string, string>();
  if (!match) return { fields, body: source };

  for (const [, key, raw] of match[1].matchAll(/^(\w+):[ \t]*(.*)$/gm)) {
    const value = raw!.trim();
    fields.set(key!, /^(["']).*\1$/.test(value) ? value.slice(1, -1) : value);
  }
  return { fields, body: source.slice(match[0].length) };
}

/** The module ids a page's frontmatter lists. */
export function modulesOf(source: string) {
  const listed = frontmatterOf(source).fields.get('modules');
  if (!listed) return [];
  return listed
    .replace(/^\[|\]$/g, '')
    .split(',')
    .map((id) => id.trim())
    .filter(Boolean);
}

/**
 * A site link as a link from `from` (a Markdown file under the docs' root) to another file there:
 * `/kit/frames/#x` is `../kit/frames.md#x`, an example's page what `example` gives, by default its
 * directory, and the map `index`, which stands for it.
 */
export function relink(
  href: string,
  from: string,
  index?: string,
  example = (slug: string) => `${slug}/`,
) {
  if (!href.startsWith('/')) return href;

  const [, path = '', anchor = ''] = /^([^?#]*)(?:\?[^#]*)?(#.*)?$/.exec(href)!;
  const slug = path.replace(/^\/+|\/+$/g, '');

  const target =
    slug === 'examples' || slug.startsWith('examples/')
      ? example(slug)
      : slug === 'map' && index
        ? index
        : markdownPath(slug === '' ? 'index' : slug);
  const relative = posix.relative(dirname(from), target) || target;
  return `${relative}${target.endsWith('/') && !relative.endsWith('/') ? '/' : ''}${anchor}`;
}

/** Links in a line of prose, relinked from `from`. */
function relinkLine(line: string, from: string, options: PageOptions) {
  return line.replace(/\[((?:[^\]`]|`[^`]*`)*)\]\((\/[^)\s]*)\)/g, (_, text: string, href) => {
    const target = relink(href, from, options.index, options.example);
    return `[${text}](${target})`;
  });
}

/** An opening tag's name and attributes, from `<` to its `>`. */
interface Tag {
  readonly name: string;
  /** Each value: the text of a string, the source of any other expression, `true` without one. */
  readonly attributes: ReadonlyMap<string, string>;
  /** The attributes that are no string, whose values are source. */
  readonly expressions: ReadonlySet<string>;
  readonly selfClosing: boolean;
  /** Where in the text the tag ends, after its `>`. */
  readonly end: number;
}

/** Where the braces opening at `start` end, after their `}`, past strings and comments in them. */
function bracesEnd(text: string, start: number) {
  let depth = 0;
  let quote = '';
  for (let i = start; i < text.length; i++) {
    const char = text[i];
    if (quote) {
      if (char === '\\') i++;
      else if (char === quote) quote = '';
    } else if (text.startsWith('/*', i)) {
      const end = text.indexOf('*/', i + 2);
      if (end < 0) return -1;
      i = end + 1;
    } else if (char === '"' || char === "'" || char === '`') {
      quote = char;
    } else if (char === '{') {
      depth++;
    } else if (char === '}' && --depth === 0) {
      return i + 1;
    }
  }
  return -1;
}

/** The text of an expression that is one string, or `undefined`. */
function stringIn(expression: string) {
  const match = /^\s*(["'`])((?:\\[\s\S]|(?!\1)[^\\])*)\1\s*$/.exec(expression);
  if (!match || (match[1] === '`' && match[2].includes('${'))) return undefined;
  return match[2].replace(/\\([\s\S])/g, (_, char: string) => (char === 'n' ? '\n' : char));
}

function readTag(text: string, start: number): Tag {
  const name = /^<([A-Z][\w.]*)/.exec(text.slice(start))![1];
  const attributes = new Map<string, string>();
  const expressions = new Set<string>();
  const unended = () =>
    new Error(`<${name}> has no end: ${text.slice(start, start + 80).replace(/\s+/g, ' ')}`);

  let i = start + name.length + 1;
  for (;;) {
    while (/\s/.test(text[i] ?? '')) i++;
    if (i >= text.length) throw unended();
    if (text[i] === '>') return { name, attributes, expressions, selfClosing: false, end: i + 1 };
    if (text.startsWith('/>', i))
      return { name, attributes, expressions, selfClosing: true, end: i + 2 };

    // A comment or a spread names no attribute
    if (text[i] === '{') {
      i = bracesEnd(text, i);
      if (i < 0) throw unended();
      continue;
    }

    const key = /^[\w:-]+/.exec(text.slice(i, i + 80))?.[0];
    if (!key) throw new Error(`<${name}> can't be read at: ${text.slice(i, i + 40)}`);
    i += key.length;
    if (text[i] !== '=') {
      attributes.set(key, 'true');
      expressions.add(key);
      continue;
    }

    const open = text[++i];
    const braced = open === '{';
    const end = braced
      ? bracesEnd(text, i)
      : open === '"' || open === "'"
        ? text.indexOf(open, i + 1) + 1
        : 0;
    if (end <= 0) throw unended();
    const value = text.slice(i + 1, end - 1);
    const string = braced ? stringIn(value) : value;
    attributes.set(key, string ?? value);
    if (string === undefined) expressions.add(key);
    i = end;
  }
}

/**
 * The line that closes the `<name>` whose opening tag ends on line `from`, past code blocks and
 * components of the same name inside it, or -1.
 */
function closeOf(lines: readonly string[], name: string, from: number) {
  const opening = new RegExp(`^\\s*<${name}(?![\\w.])`);
  let depth = 1;
  for (let i = from + 1; i < lines.length; i++) {
    const fence = FENCE.exec(lines[i]);
    if (fence) {
      i = fenceEnd(lines, i, fence[2]);
      if (i < 0) return -1;
    } else if (lines[i].trim() === `</${name}>`) {
      if (--depth === 0) return i;
    } else if (opening.test(lines[i])) {
      const rest = lines.slice(i).join('\n');
      const tag = readTag(rest, rest.indexOf('<'));
      if (!tag.selfClosing && !rest.slice(tag.end).split('\n')[0].trim()) depth++;
      i += rest.slice(0, tag.end).split('\n').length - 1;
    }
  }
  return -1;
}

const asides: Record<string, string> = {
  note: 'Note',
  tip: 'Tip',
  caution: 'Caution',
  danger: 'Danger',
};

/** Components whose children are page content: their tags go, what they hold stays. */
const containers = new Set([
  'Tabs',
  'TabItem',
  'Steps',
  'FileTree',
  'Aside',
  'Rules',
  'Highlights',
  'Hidden',
  'Deep',
  'Beat',
]);

/** Containers under a heading of their own, which their `title` gives. */
const titled = new Set(['Deep', 'Beat']);

/**
 * Components whose children go with them: a callout for readers of the site alone, and a figure's
 * caption, which addresses someone watching. A page's other figures are those it imports from
 * `components/viz/`. Any other component that holds content is an error, so none is lost unseen.
 */
const decorative: readonly string[] = ['Bridge', 'ExampleFigure'];

/** Components that show every module, standing for the index beside the pages. */
const indexes = new Set(['ModuleMap', 'ModuleTable', 'TaskIndex']);

const FENCE = /^(\s*)(`{3,}|~{3,})(.*)$/;

/** What closes a code block that `marks` opened. */
const closingFence = (marks: string) => new RegExp(`^\\s*${marks[0]}{${marks.length},}\\s*$`);

/** The line that closes the code block `marks` opened on line `open`, or -1. */
const fenceEnd = (lines: readonly string[], open: number, marks: string) => {
  const close = closingFence(marks);
  return lines.findIndex((line, i) => i > open && close.test(line));
};

/**
 * A code block's opening line and lines as Markdown shows them: twoslash's hidden lines and
 * directives gone, and of expressive-code's meta only the title. A block that marks deleted lines
 * becomes a diff.
 */
function codeBlock(open: string, lines: readonly string[]) {
  const [, indent = '', fence = '', info = ''] = FENCE.exec(open)!;
  const [lang = '', ...rest] = info.trim().split(/\s+/);
  const meta = rest.join(' ');
  const title = /\btitle="([^"]*)"/.exec(meta)?.[1];
  const marks = (key: string) => {
    const ranges = new RegExp(`\\b${key}=\\{([^}]*)\\}`).exec(meta)?.[1];
    const marked = new Set<number>();
    for (const range of ranges?.split(',') ?? []) {
      const [from, to = from] = range.split('-').map(Number);
      for (let line = from!; line <= to!; line++) marked.add(line);
    }
    return marked;
  };

  let body = [...lines];
  if (/\btwoslash\b/.test(meta)) {
    const cut = body.findLastIndex((line) => /^\s*\/\/ ---cut(-before)?---\s*$/.test(line));
    if (cut >= 0) body = body.slice(cut + 1);
    const after = body.findIndex((line) => /^\s*\/\/ ---cut-after---\s*$/.test(line));
    if (after >= 0) body = body.slice(0, after);

    const kept: string[] = [];
    let hidden = false;
    for (const line of body) {
      if (/^\s*\/\/ ---cut-start---\s*$/.test(line)) hidden = true;
      else if (/^\s*\/\/ ---cut-end---\s*$/.test(line)) hidden = false;
      else if (!hidden && !/^\s*\/\/\s*(@\w+|\^[?|!^]*\s*$)/.test(line)) kept.push(line);
    }
    body = kept;
  }

  const deleted = marks('del');
  let language = lang;
  if (deleted.size > 0) {
    const inserted = marks('ins');
    language = 'diff';
    body = body.map((line, i) => {
      const sign = deleted.has(i + 1) ? '-' : inserted.has(i + 1) ? '+' : ' ';
      return `${indent}${sign}${line.slice(indent.length)}`;
    });
  }

  const head = `${indent}${fence}${language}${title ? ` title="${title}"` : ''}`;
  return [head, ...body];
}

/**
 * Convert MDX to Markdown and reject malformed components. A `<Deep>` becomes a heading over all it
 * holds, a `<Beat>` one over its `says`, the code it cuts and its prose, a `<Bridge>` goes, and a
 * figure leaves what its `says` states and a link to its example.
 */
export function convertPage(id: string, source: string, options: PageOptions): ConvertedPage {
  const path = markdownPath(id);
  const { fields, body } = frontmatterOf(source);
  const listed = modulesOf(source);
  const lines = body.split('\n');
  const out: string[] = [];
  const modules = new Map<string, string>();
  const slug = slugger();
  /** Anchors as the site makes them, where a `<Deep>` or a `<Beat>` is no heading. */
  const siteSlug = slugger();
  const sections = new Set<string>();
  /** Each `<Deep>` and `<Beat>` by its anchor, with the anchor its title makes. */
  const deeps = new Map<string, { tag: string; named: string; byTitle: string }>();
  const dropped = new Set(decorative);

  const title = fields.get('title') ?? id;
  slug(title);

  let anchor = '';
  let indexed = false;
  /** The level of the heading the line is under, and for each open `titled` the one it is under. */
  let level = 1;
  const outer: number[] = [];
  /** Open blockquotes, `:::` asides and `<Aside>`s, each with the indent of its content. */
  const quotes: { indent: string; strip: number | undefined; directive: boolean }[] = [];

  const emit = (line: string) => {
    const quote = quotes.at(-1);
    if (!quote) {
      out.push(line);
      return;
    }
    quote.strip ??= line.trim() ? line.length - line.trimStart().length : undefined;
    const rest = line.slice(Math.min(quote.strip ?? 0, line.length - line.trimStart().length));
    out.push(rest.trim() ? `${quote.indent}> ${rest}` : `${quote.indent}>`);
  };
  const paragraph = (indent: string, text: string) => {
    emit('');
    emit(`${indent}${text}`);
    emit('');
  };
  /** The line that closes `tag`, which line `from` ends. */
  const closing = (tag: Tag, from: number) => {
    const close = closeOf(lines, tag.name, from);
    if (close < 0) throw new Error(`${id}: <${tag.name}> at line ${from + 1} has no end.`);
    return close;
  };
  /** Moves the lines between `from` and `to` left to `indent`, where their component's tag was. */
  const dedent = (from: number, to: number, indent: string) => {
    const held = lines.slice(from + 1, to).filter((line) => line.trim());
    const extra = Math.min(...held.map((line) => /^ */.exec(line)![0].length)) - indent.length;
    if (held.length === 0 || extra <= 0) return;
    for (let i = from + 1; i < to; i++) lines[i] = lines[i].slice(extra);
  };
  /** A module's card, quoted, its links relinked. */
  const card = (indent: string, module: string) =>
    options
      .module(module)
      .split('\n')
      .map((line) => `${indent}>${line ? ` ${relinkLine(line, path, options)}` : ''}`);
  const openQuote = (indent: string, label: string, directive: boolean) => {
    emit('');
    emit(`${indent}> **${label}**`);
    emit(`${indent}>`);
    quotes.push({ indent, strip: undefined, directive });
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const indent = /^\s*/.exec(line)![0];
    const trimmed = line.trim();

    const fence = FENCE.exec(line);
    if (fence) {
      const end = fenceEnd(lines, i, fence[2]);
      if (end < 0) throw new Error(`${id}: a code block at line ${i + 1} has no end.`);
      for (const each of codeBlock(line, lines.slice(i + 1, end))) emit(each);
      emit(lines[end]);
      i = end;
      continue;
    }

    if (/^import\s/.test(line)) {
      while (!/(^import\s+['"]|\bfrom\s+['"][^'"]+['"]);?\s*$/.test(lines[i])) i++;
      const figure = /^import\s+(\w+)\s+from\s+['"][^'"]*\/components\/viz\//.exec(line);
      if (figure) dropped.add(figure[1]);
      continue;
    }

    if (trimmed.startsWith('{/*')) {
      while (!lines[i].includes('*/}')) i++;
      continue;
    }

    const directive = /^:::(\w+)(?:\[(.*)\])?\s*$/.exec(trimmed);
    if (directive) {
      const kind = asides[directive[1]] ?? directive[1];
      openQuote(indent, directive[2] ? `${kind}: ${directive[2]}` : kind, true);
      continue;
    }
    if (trimmed === ':::') {
      if (!quotes.at(-1)?.directive)
        throw new Error(`${id}: a ::: at line ${i + 1} closes nothing.`);
      quotes.pop();
      emit('');
      continue;
    }

    const closed = /^<\/([A-Z][\w.]*)>$/.exec(trimmed)?.[1];
    if (closed) {
      if (closed === 'Aside') quotes.pop();
      if (titled.has(closed)) level = outer.pop() ?? level;
      emit('');
      continue;
    }

    if (/^<[A-Z]/.test(trimmed)) {
      const rest = lines.slice(i).join('\n');
      const start = line.indexOf('<');
      const tag = readTag(rest, start);
      const used = rest.slice(0, tag.end).split('\n').length - 1;
      const after = rest.slice(tag.end).split('\n')[0].trim();
      const drops = dropped.has(tag.name);
      /** Whether the tag, what it holds and its closing tag share a line. */
      const inline = !tag.selfClosing && drops && after.endsWith(`</${tag.name}>`);
      if (after && !inline)
        throw new Error(`${id}: text after <${tag.name}> on its line: ${after}`);
      i += used;

      const attribute = (key: string) => tag.attributes.get(key);
      /** An attribute whose words go into the Markdown, on one line. */
      const words = (key: string) => {
        if (tag.expressions.has(key))
          throw new Error(`${id}: write ${key} on <${tag.name}> as a string, not an expression.`);
        return attribute(key)?.replace(/\s+/g, ' ').trim();
      };

      if (containers.has(tag.name)) {
        // A tab's label is no heading on the site, so it takes no anchor here either
        if (tag.name === 'TabItem') {
          paragraph(indent, `**${attribute('label') ?? ''}**`);
        } else if (tag.name === 'Aside') {
          const kind = asides[attribute('type') ?? 'note'] ?? 'Note';
          const named = attribute('title');
          openQuote(indent, named ? `${kind}: ${named}` : kind, false);
        } else if (tag.name === 'Hidden') {
          dedent(i, closing(tag, i), indent);
        } else if (titled.has(tag.name)) {
          const named = words('title');
          if (!named || tag.selfClosing)
            throw new Error(`${id}: <${tag.name}> at line ${i + 1} needs a title and content.`);
          dedent(i, closing(tag, i), indent);

          const own = deepAnchor(named, words('id'));
          if (deeps.has(own))
            throw new Error(`${id}: two <${tag.name}>s have the anchor "${own}"; give one an id.`);
          deeps.set(own, { tag: tag.name, named, byTitle: slugger()(named) });
          outer.push(level);
          level = Math.min(6, Math.max(3, level + 1));
          anchor = slug(named);
          emit('');
          // Where the title makes another anchor than the site's, one that links still reach
          if (anchor !== own) emit(`${indent}<a id="${own}"></a>`);
          if (anchor !== own) emit('');
          emit(`${indent}${'#'.repeat(level)} ${named}`);
          emit('');

          if (tag.name === 'Beat') {
            const [scene, from, to, says] = ['scene', 'from', 'to', 'says'].map(words);
            if (!scene || !from || !to || !says)
              throw new Error(`${id}: <Beat title="${named}"> needs a scene, from, to and says.`);
            paragraph(indent, relinkLine(says, path, options));
            for (const each of [
              '```ts title="src/scene.ts"',
              ...sliceStarter(scene, from, to).split('\n'),
              '```',
            ])
              emit(`${indent}${each}`);
            emit('');
          }
        }
        continue;
      }

      if (!tag.selfClosing) {
        if (!drops) {
          throw new Error(
            `${id}: <${tag.name}> at line ${i + 1} holds content that Markdown would lose. List it in markdown.ts as a container or as decorative.`,
          );
        }
        if (!inline) i = closing(tag, i);
      }

      const says = words('says');
      if (says) paragraph(indent, relinkLine(says, path, options));

      if (tag.name === 'ExampleFigure') {
        const key = words('example');
        if (!key) throw new Error(`${id}: <ExampleFigure> at line ${i + 1} names no example.`);
        const href = relink(`/examples/${key}/`, path, options.index, options.example);
        paragraph(indent, `Example: [${key}](${href}).`);
      } else if (tag.name === 'Install') {
        const commands = Object.fromEntries(tag.attributes);
        emit('');
        for (const each of ['```sh', ...linesOf(MANAGERS[0], commands), '```'])
          emit(`${indent}${each}`);
        emit('');
      } else if (tag.name === 'Module') {
        const module = attribute('id')!;
        modules.set(module, anchor);
        emit('');
        for (const each of card(indent, module)) emit(each);
        emit('');
      } else if (tag.name === 'LinkCard') {
        const href = relink(attribute('href')!, path, options.index, options.example);
        const label = attribute('title')!;
        const link = `[${label}](${href})`;
        paragraph(indent, `${link}: ${attribute('description') ?? ''}`.replace(/: $/, '.'));
      } else if (tag.name === 'Words') {
        emit('');
        for (const { term, means } of terms) emit(`${indent}- **${term}** ${means}`);
        emit('');
      } else if (indexes.has(tag.name)) {
        if (!indexed) {
          const href = posix.relative(dirname(path), options.index);
          paragraph(
            indent,
            `Every module, with its import and what it is for: [${href}](${href}).`,
          );
        }
        indexed = true;
      }
      // Other figures and components leave nothing more
      continue;
    }

    const section = /^\s*(#{1,6})\s+(.*)$/.exec(line);
    if (section) {
      anchor = slug(section[2]);
      level = section[1].length;
      sections.add(siteSlug(section[2]));
    }

    emit(relinkLine(line, path, options));
  }

  if (quotes.length > 0) throw new Error(`${id}: an aside has no end.`);
  for (const [own, { tag, named, byTitle }] of deeps) {
    const taken = [own, byTitle].find((each) => sections.has(each));
    if (taken)
      throw new Error(
        `${id}: <${tag} title="${named}"> shares "${taken}" with a heading; rename it.`,
      );
  }

  const head = [`# ${title}`];
  const description = fields.get('description');
  if (description) head.push('', description);
  if (listed.length === 1) {
    head.push('', ...card('', listed[0]));
    modules.set(listed[0], '');
  }

  // A quote's blank lines go at its end and where they repeat
  const kept = [...head, '', ...out].filter(
    (line, i, all) => !(/^\s*>$/.test(line) && (!all[i + 1]?.trim() || /^\s*>$/.test(all[i + 1]))),
  );
  const text = `${kept
    .join('\n')
    .replace(/[ \t]+$/gm, '')
    .replace(/\n{3,}/g, '\n\n')
    .trim()}\n`;

  const empty = emptyHeading(text);
  if (empty) throw new Error(`${id}: "${empty}" has nothing under it in Markdown.`);
  return { path, text, modules };
}

/** The first heading in `markdown` with nothing before the next heading at its level or above. */
function emptyHeading(markdown: string) {
  // Each line with text, and its level if it is a heading outside a code block
  const lines: { readonly text: string; readonly level?: number }[] = [];
  let fence: RegExp | undefined;
  for (const text of markdown.split('\n')) {
    if (!text.trim()) continue;
    if (fence) {
      if (fence.test(text)) fence = undefined;
      lines.push({ text });
      continue;
    }
    const open = FENCE.exec(text);
    if (open) fence = closingFence(open[2]);
    const level = open ? undefined : /^(#{1,6})\s/.exec(text)?.[1].length;
    lines.push(level ? { text, level } : { text });
  }
  return lines.find(({ level }, i) => {
    if (level === undefined) return false;
    const next = lines[i + 1];
    return !next || (next.level !== undefined && next.level <= level);
  })?.text;
}

/** The lines of `markdown` outside its code blocks, with inline code blanked. */
export function proseOf(markdown: string) {
  const prose: string[] = [];
  let fence: RegExp | undefined;

  for (const line of markdown.split('\n')) {
    const quoted = line.replace(/^(\s*>)+/, '');
    if (fence) {
      if (fence.test(quoted)) fence = undefined;
      continue;
    }
    const open = FENCE.exec(quoted);
    if (open) {
      fence = closingFence(open[2]);
      continue;
    }
    prose.push(line.replace(/(`+)[\s\S]*?\1/g, (code) => ' '.repeat(code.length)));
  }
  return prose;
}

/**
 * The headings in `markdown` by their anchors, as GitHub makes them, each with its text. An
 * `<a id="…"></a>` is another anchor of the heading after it, and in a page's MDX a `<Deep>` or a
 * `<Beat>` is a heading by its title.
 */
export function headingsOf(markdown: string) {
  const slug = slugger();
  const headings = new Map<string, string>();
  const lines = markdown.split('\n');
  let named: string[] = [];
  let fence: RegExp | undefined;

  for (const [i, raw] of lines.entries()) {
    const line = raw.replace(/^(\s*>)+/, '');
    if (fence) {
      if (fence.test(line)) fence = undefined;
      continue;
    }
    const open = FENCE.exec(line);
    if (open) {
      fence = closingFence(open[2]);
      continue;
    }
    const id = /^\s*<a id="([^"]+)"><\/a>\s*$/.exec(line);
    if (id) named.push(id[1]);

    if (/^\s*<(?:Deep|Beat)(?![\w.])/.test(line)) {
      const rest = lines.slice(i).join('\n');
      const { attributes } = readTag(rest, rest.indexOf('<'));
      const title = attributes.get('title') ?? '';
      headings.set(deepAnchor(title, attributes.get('id')), plainText(title));
    }

    const heading = /^\s*#{1,6}\s+(.*)$/.exec(line);
    if (!heading) continue;
    const text = plainText(heading[1]);
    for (const each of [slug(heading[1]), ...named]) headings.set(each, text);
    named = [];
  }
  return headings;
}

/** The anchors of the headings in `markdown`, as GitHub makes them. */
export const anchorsOf = (markdown: string) => new Set(headingsOf(markdown).keys());

/** The targets of the links in `markdown`'s prose. */
export const linksOf = (markdown: string) =>
  proseOf(markdown).flatMap((line) =>
    [...line.matchAll(/\]\(([^)\s]+)\)/g)].map(([, href]) => href!),
  );
