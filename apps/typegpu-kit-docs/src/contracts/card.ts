import type { Member, ModuleContract, Options } from './contract.ts';
import { cardOf, factMarkdown, importOf, type FactKey } from './facets.ts';
import type { Line as Call } from './signature.ts';

/** A field or member of a declaration: its line without the comment, and what the comment says. */
interface Line {
  readonly name: string;
  readonly code: string;
  readonly comment: string;
}

interface Declaration {
  readonly name: string;
  readonly note: string | undefined;
  readonly lines: readonly Line[];
  readonly bases?: readonly string[] | undefined;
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

const member = (each: Member): Line => ({
  name: each.name,
  code: each.signature ?? typed(each.name, each.optional, each.type!),
  comment: comment(each.doc),
});

function declarationsOf(contract: ModuleContract): Declaration[] {
  return [
    ...contract.options.map((table) => ({
      ...table,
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
      ...handle,
      note: `from ${handle.from.join(', ')}`,
      lines: handle.members.map(member),
    })),
    ...contract.named.flatMap(({ members, ...each }) =>
      members
        ? [{ ...each, note: each.doc && sentence(each.doc), lines: members.map(member) }]
        : [],
    ),
  ];
}

const same = (a: Line, b: Line) => a.code === b.code && a.comment === b.comment;
const holds = (each: Declaration, line: Line) => each.lines.some((twin) => same(line, twin));

/**
 * Every options type, schema, handle and type they name. One leaves out the lines of a type it
 * extends, when the card gives it, and names those another repeats: `goal, pose: as in Orbit`.
 */
function declared(contract: ModuleContract) {
  const all = declarationsOf(contract);
  // The lines each writes out, shortest first
  const own = new Map<Declaration, readonly Line[]>();
  const texts = new Map<Declaration, string>();
  for (const each of all.toSorted((a, b) => a.lines.length - b.lines.length)) {
    const bases = all.filter(
      (other) =>
        other !== each &&
        each.bases?.includes(other.name) &&
        other.lines.every((line) => each.lines.some(({ name }) => name === line.name)),
    );
    const left = each.lines.filter((line) => !bases.some((base) => holds(base, line)));
    const repeated = (lines: readonly Line[]) => left.filter((a) => lines.some((b) => same(a, b)));
    const [twin, lines] = [...own]
      .map(([other, written]) => [other, repeated(written)] as const)
      .toSorted((a, b) => b[1].length - a[1].length)[0] ?? [undefined, []];
    const borrowed = twin && lines.length > 3 ? lines : [];
    const written = left.filter((line) => !borrowed.includes(line));
    own.set(each, written);
    texts.set(
      each,
      [
        `interface ${each.name}${bases.length > 0 ? ` extends ${bases.map(({ name }) => name).join(', ')}` : ''} {${each.note ? ` // ${each.note}` : ''}`,
        ...written.map((line) => `  ${line.code};${line.comment ? ` // ${line.comment}` : ''}`),
        ...(borrowed.length > 0
          ? [`  // ${borrowed.map(({ name }) => name).join(', ')}: as in ${twin!.name}`]
          : []),
        '}',
      ].join('\n'),
    );
  }
  return all.map((each) => texts.get(each)!);
}

/** The types a card gives on a line each, such as `type Rank = (candidate: Candidate) => number`. */
const aliases = (contract: ModuleContract) =>
  contract.named.flatMap(({ name, type, members, doc }) =>
    members ? [] : [`type ${name}${type ? ` = ${type}` : ''};${doc ? ` // ${sentence(doc)}` : ''}`],
  );

/** Past this many characters, a type taken by position hides the call it is in. */
const LONG = 60;

/** A call as a declaration writes it: `poses.create(root, skin: SkinData, { capacity }): Poses`. */
const callOf = (line: Call) =>
  line.tokens
    .map(({ text, type }) => (type && type.length < LONG ? `${text}: ${type}` : text))
    .join('')
    .replace(' → ', ': ');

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
  const calls = card.signature.lines.map(callOf);
  const named = aliases(contract);
  return [
    `# ${contract.namespace}`,
    `${sentence(contract.summary)} ${links}`,
    joined && `Joined to your own code:\n\n\`\`\`ts\n${joined}\n\`\`\``,
    [
      '```ts',
      importOf(contract),
      ...(calls.length > 0 ? ['', ...calls] : []),
      ...declared(contract).flatMap((each) => ['', each]),
      ...(named.length > 0 ? ['', ...named] : []),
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
