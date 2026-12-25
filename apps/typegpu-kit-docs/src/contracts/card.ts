import type { ModuleContract, Options } from './contract.ts';
import { cardOf, factMarkdown, importOf, type FactKey } from './facets.ts';
import { textOf } from './signature.ts';

/** A field or member of a declaration: its line without the comment, and what the comment says. */
interface Line {
  readonly name: string;
  readonly code: string;
  readonly comment: string;
}

interface Declaration {
  readonly name: string;
  readonly note: string;
  readonly lines: readonly Line[];
}

/** What an agent decides with, past the calls and the declarations. */
const facts = new Set<FactKey>([
  'platform',
  'records',
  'allocates',
  'submits',
  'injects',
  'needs',
  'reads',
  'requires',
  'binds',
  'functions',
  'accessors',
  'outputs',
  'constants',
  'helpers',
]);

export const sentence = (text: string) => (/[.!?]$/.test(text) ? text : `${text}.`);

const typed = (name: string, optional: boolean | undefined, type: string) =>
  `${name}${optional ? '?' : ''}: ${type}`;

const comment = (...parts: readonly (string | false | undefined)[]) =>
  parts
    .filter((part): part is string => !!part)
    .map(sentence)
    .join(' ');

const field = (each: Options['fields'][number]): Line => ({
  name: each.name,
  code: typed(each.name, each.optional, each.type),
  comment: comment(each.gpu && "'use gpu'", each.doc, each.default && `Default ${each.default}`),
});

function declarationsOf(contract: ModuleContract): Declaration[] {
  return [
    ...contract.options.map((table) => ({
      name: table.name,
      note: `${table.takenBy.join(', ')} takes it${table.parameter.includes('.') ? ` as ${table.parameter}` : ''}`,
      lines: table.fields.map(field),
    })),
    ...contract.structs.map((struct) => ({
      name: struct.name,
      note: 'a schema',
      lines: struct.fields.map((each) => ({
        name: each.name,
        code: typed(each.name, false, each.type),
        comment: comment(each.doc),
      })),
    })),
    ...contract.handles.map((handle) => ({
      name: handle.name,
      note: `from ${handle.from.join(', ')}`,
      lines: handle.members.map((each) => ({
        name: each.name,
        code: each.signature ?? typed(each.name, each.optional, each.type!),
        comment: comment(each.doc),
      })),
    })),
  ];
}

const same = (a: Line, b: Line) => a.code === b.code && a.comment === b.comment;

/**
 * The declaration `each` can extend, of those written before it: one whose every member it has by
 * name, repeating the most of them.
 */
function baseOf(each: Declaration, before: readonly Declaration[]) {
  const shared = (other: Declaration) =>
    each.lines.filter((line) => other.lines.some((twin) => same(line, twin))).length;
  return before
    .filter((other) =>
      other.lines.every((line) => each.lines.some(({ name }) => name === line.name)),
    )
    .toSorted((a, b) => shared(b) - shared(a))
    .find((other) => shared(other) > 2);
}

/** Every options type, schema and handle, shortest first, each extending one it repeats. */
function declared(contract: ModuleContract) {
  const all = declarationsOf(contract);
  const written = all.toSorted((a, b) => a.lines.length - b.lines.length);
  return all.map((each) => {
    const base = baseOf(each, written.slice(0, written.indexOf(each)));
    const own = each.lines.filter((line) => !base?.lines.some((twin) => same(line, twin)));
    return [
      `interface ${each.name}${base ? ` extends ${base.name}` : ''} { // ${each.note}`,
      ...own.map((line) => `  ${line.code};${line.comment ? ` // ${line.comment}` : ''}`),
      '}',
    ].join('\n');
  });
}

/**
 * docs/api/<module>.md: the module `joined` to an author's own code, what its calls take and return
 * as declarations, with each field's meaning and default beside it, then what it does in a frame.
 * `links` leads to its guide.
 */
export function cardMarkdown(
  contract: ModuleContract,
  contracts: readonly ModuleContract[],
  links: string,
  joined?: string,
) {
  const card = cardOf(contract, contracts);
  const { lines, rest } = card.signature;
  const calls = [...lines.map((line) => textOf(line).replace(' → ', ': ')), ...rest];
  return [
    `# ${contract.namespace}`,
    `${sentence(contract.summary)} ${links}`,
    joined && `Joined to your own code:\n\n\`\`\`ts\n${joined}\n\`\`\``,
    [
      '```ts',
      importOf(contract),
      ...(calls.length > 0 ? ['', ...calls] : []),
      ...declared(contract).flatMap((each) => ['', each]),
      '```',
    ].join('\n'),
    card.facts
      .filter((fact) => facts.has(fact.key))
      .map((fact) => `- ${factMarkdown(fact)}`)
      .join('\n'),
  ]
    .filter(Boolean)
    .join('\n\n');
}
