import { dirname, posix } from 'node:path';
import { headingsOf } from './markdown.ts';

/** A page this short stays whole, and a section this short stays with the one before it. */
const WHOLE = 5000;
const SHORT = 600;

const fences = /^[\s>]*(`{3,}|~{3,})/;

/** The line that leads from a page to its module's card. */
const toCard = /^In your own code, .*$/m;

/** Each line of `markdown`, and whether it is code. */
function* linesOf(markdown: string) {
  let fence = '';
  for (const line of markdown.split('\n')) {
    const marks = fences.exec(line)?.[1];
    yield { line, code: !!fence || !!marks };
    if (marks && !fence) fence = marks;
    else if (marks?.startsWith(fence)) fence = '';
  }
}

/** `text` cut before each `##` and `###`, its opening first. */
function sectionsOf(text: string) {
  const sections: string[][] = [[]];
  for (const { line, code } of linesOf(text)) {
    if (!code && /^#{2,3} /.test(line)) {
      // The heading's other anchors come before it
      const last = sections.at(-1)!;
      sections.push(
        last.splice(last.findLastIndex((each) => each && !each.startsWith('<a id=')) + 1),
      );
    }
    sections.at(-1)!.push(line);
  }
  return sections.map((lines) => lines.join('\n').trim());
}

/** `markdown` with the target of each link outside code changed by `to`. */
export const relinked = (markdown: string, to: (href: string) => string) =>
  [...linesOf(markdown)]
    .map(({ line, code }) =>
      code
        ? line
        : line.replace(
            /\[((?:[^\]`]|`[^`]*`)*)\]\(([^)\s]+)\)/g,
            (_, text: string, href: string) => `[${text}](${to(href)})`,
          ),
    )
    .join('\n');

interface Part {
  /** Its heading, then those of the short sections that joined it. */
  readonly titles: string[];
  readonly file: string;
  text: string;
}

export interface Split {
  readonly files: ReadonlyMap<string, string>;
  /** Where a link to a heading leads now: `kit/instances.md#culling` to `kit/instances/culling.md`. */
  readonly placeOf: (target: string) => string;
}

/**
 * `pages` with each long one cut at its headings, so a link gives an agent the text it needs and no
 * more: `kit/instances.md` keeps its opening and lists its parts, such as
 * `kit/instances/culling.md`. A part without a shader leads to the card, which joins the module to
 * one. Links follow their headings. `whole` keeps a page in one file.
 */
export function splitPages(
  pages: ReadonlyMap<string, string>,
  whole: (path: string) => boolean,
): Split {
  const places = new Map<string, string>();
  const placeOf = (target: string) => places.get(target) ?? target;
  /** A link in the text of page `from` as a link in `file`, which holds that text now. */
  const follow = (from: string, file: string) => (href: string) => {
    if (/^[a-z]+:/.test(href)) return href;
    const target = href.startsWith('#') ? from + href : posix.join(dirname(from), href);
    const [at = '', anchor] = placeOf(target).split('#');
    if (at === file && anchor) return `#${anchor}`;
    const relative = posix.relative(dirname(file), at);
    return `${relative}${at.endsWith('/') ? '/' : ''}${anchor ? `#${anchor}` : ''}`;
  };

  const cut = [...pages].map(([path, text]) => {
    const parts: Part[] = [];
    if (!path.endsWith('.md') || text.length < WHOLE || whole(path)) return { path, text, parts };

    const [opening = '', ...sections] = sectionsOf(text);
    const anchors = [...headingsOf(text).keys()];
    for (const section of sections) {
      const [, heading = '', body = ''] = /^(?:<a id.*\n+)*#+ (.*)\n?([\s\S]*)$/.exec(section)!;
      const own = [...headingsOf(section).keys()].map((each) => {
        // A repeated heading's anchor is numbered on its page
        const at = anchors.findIndex((anchor) => anchor === each || anchor.startsWith(`${each}-`));
        return anchors.splice(at, 1)[0]!;
      });
      // A heading over nothing but others only groups them
      if (body.trim() === '') {
        for (const each of own) places.set(`${path}#${each}`, path);
        continue;
      }
      const last = parts.at(-1);
      if (last && section.length < SHORT) {
        last.text += `\n\n${section}`;
        last.titles.push(heading);
        for (const each of own) places.set(`${path}#${each}`, `${last.file}#${each}`);
        continue;
      }
      const named = [...section.matchAll(/^<a id="([^"]+)"/gm)].map(([, id]) => id!);
      const file = `${path.slice(0, -'.md'.length)}/${named[0] ?? own[0]}.md`;
      parts.push({ titles: [heading], file, text: body.trim() });
      for (const each of own)
        places.set(
          `${path}#${each}`,
          each === own[0] || named.includes(each) ? file : `${file}#${each}`,
        );
    }
    const card = toCard.exec(opening)?.[0];
    for (const part of parts) {
      if (card && !toCard.test(part.text) && !part.text.includes("'use gpu'"))
        part.text += `\n\n${card}`;
    }
    return { path, text: opening, parts };
  });

  const files = new Map<string, string>();
  for (const { path, text, parts } of cut) {
    const title = /^# (.*)$/m.exec(text)?.[1];
    const listed = parts.map(({ titles: [first, ...joined], file, text: body }) => {
      const words = [...body.matchAll(/^Words: (.*)$/gm)].map(([, each]) => each);
      const more = [...joined, ...words].join(', ');
      return `- [${first}](${posix.relative(dirname(path), file)})${more ? `: ${more}` : ''}`;
    });
    const main = path.endsWith('.md') ? relinked(text, follow(path, path)) : text;
    files.set(path, listed.length > 0 ? `${main}\n\n## Parts\n\n${listed.join('\n')}\n` : main);
    for (const part of parts)
      files.set(
        part.file,
        `# ${title}: ${part.titles[0]}\n\n${relinked(part.text, follow(path, part.file))}\n`,
      );
  }
  return { files, placeOf };
}
