import { readFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import ts from 'typescript';
import { describe, expect, it } from 'vitest';
import { cardMarkdown } from '../src/contracts/card.ts';
import { moduleContract, type Factory } from '../src/contracts/contract.ts';
import { extractContracts, repo } from '../src/contracts/extract.ts';

const { contracts, issues } = extractContracts();

/** Every public namespace, read from the package's entries without a type checker. */
function publicNamespaces() {
  const ids: string[] = [];
  const json = JSON.parse(readFileSync(join(repo.package, 'package.json'), 'utf8'));
  const short = json.name.split('/')[1];
  const entries = Object.entries(json.exports as Record<string, string>).filter(
    ([subpath, file]) => file.endsWith('.ts') && !repo.skipped?.includes(subpath),
  );
  const files = new Set<string>();
  const wrappers = new Set<string>();
  for (const [subpath, target] of entries) {
    const entry = join(repo.package, target);
    const source = ts.createSourceFile(entry, readFileSync(entry, 'utf8'), ts.ScriptTarget.Latest);
    for (const statement of source.statements) {
      if (
        ts.isExportDeclaration(statement) &&
        statement.exportClause &&
        ts.isNamespaceExport(statement.exportClause) &&
        statement.moduleSpecifier &&
        ts.isStringLiteral(statement.moduleSpecifier)
      ) {
        ids.push(`${short}/${statement.exportClause.name.text}`);
        files.add(join(dirname(entry), statement.moduleSpecifier.text));
        wrappers.add(subpath);
      }
    }
  }
  for (const [subpath, file] of entries) {
    if (subpath !== '.' && !wrappers.has(subpath) && !files.has(join(repo.package, file))) {
      ids.push(`${short}/${basename(subpath)}`);
    }
  }

  return ids.toSorted();
}

describe('module contracts', () => {
  it('agree with the code, and each passes the strict schema', () => {
    expect(issues).toEqual([]);
    for (const contract of contracts) moduleContract.parse(contract);
  });

  it('cover every public namespace', () => {
    const ids = new Set(contracts.map((contract) => contract.id));
    expect(publicNamespaces().filter((id) => !ids.has(id))).toEqual([]);
  });

  it('take the root first, then at most three inputs by position before the options', () => {
    const shapes = contracts
      .filter((contract) => !contract.vendored && contract.kind !== 'platform')
      .flatMap((contract) =>
        contract.factories.flatMap((factory) => {
          const [first, ...rest] = factory.parameters;
          const after = first?.root ? rest : factory.parameters;
          const positional = after.filter(
            (parameter, i) => !(i === after.length - 1 && /options$/i.test(parameter.name)),
          );
          const name = `${contract.id} ${factory.signature}`;
          return [
            ...(after.some((parameter) => parameter.root)
              ? [`${name}: a root after the first`]
              : []),
            ...(positional.length > 3 ? [`${name}: ${positional.length} by position`] : []),
          ];
        }),
      );
    expect(shapes).toEqual([]);
  });

  it('give every optional field of an options type its default, but one another choice needs', () => {
    const undefaulted = contracts
      .filter((contract) => !contract.vendored)
      .flatMap((contract) =>
        contract.options.flatMap((table) =>
          table.fields
            .filter((field) => field.optional && field.default === undefined)
            .filter((field) => !table.alternatives?.some((way) => way.needs.includes(field.name)))
            .map((field) => `${contract.id} ${table.name}.${field.name}`),
        ),
      );
    expect(undefaulted).toEqual([]);
  });

  it('say what every factory returns, and what each input it takes by position is', () => {
    const unsaid = contracts
      .filter((contract) => !contract.vendored)
      .flatMap((contract) =>
        contract.factories.flatMap((factory) => {
          const name = `${contract.id} ${factory.signature}`;
          const last = factory.parameters.length - 1;
          const inputs = factory.parameters.filter(
            (parameter, i) => !parameter.root && !(i === last && /options$/i.test(parameter.name)),
          );
          return [
            ...(factory.result === undefined ? [`${name}: @returns`] : []),
            ...inputs
              .filter((parameter) => parameter.note === undefined)
              .map((parameter) => `${name}: @param ${parameter.name}`),
          ];
        }),
      );
    expect(unsaid).toEqual([]);
  });

  it('pin each options type of more than ten fields, so that none grows unseen', () => {
    const long = contracts.flatMap((each) =>
      each.options
        .filter(({ fields }) => fields.length > 10)
        .map(({ name, fields }) => [`${each.namespace}.${name}`, fields.length]),
    );

    expect(
      Object.fromEntries(long),
      'Before adding a field, see if a function or pass of the caller can do it',
    ).toMatchInlineSnapshot(`
      {
        "cameras.OrbitOptions": 14,
        "finish.Options": 13,
        "host.HostOptions": 21,
        "lighting.ShadowOptions": 15,
        "lines.Options": 16,
        "particles.Options": 15,
        "passes.DrawingOptions": 15,
        "passes.Plan": 13,
        "react.UseSceneOptions": 14,
        "taa.Options": 13,
        "trails.Options": 13,
        "web.HostOptions": 18,
      }
    `);
  });

  it('give every factory, and every exported type that a card names', () => {
    const given = new Map(
      contracts.map((each) => [
        each,
        new Set(
          [each.options, each.structs, each.handles, each.named].flat().map(({ name }) => name),
        ),
      ]),
    );
    const missing = contracts.flatMap((contract) => {
      const card = cardMarkdown(contract, contracts, '');
      const code = card
        .split('```')
        .at(-2)!
        .replace(/\/\/.*$/gm, '');
      const calls = contract.factories.filter(({ name }) => !code.includes(`${name}(`));
      const types = [...code.matchAll(/(?<![\w.'"])(?:(\w+)\.)?([A-Z]\w*)/g)].filter(
        ([, space, name = '']) => {
          const from = contracts.filter((each) => (space ? each.namespace === space : true));
          return (
            from.some((each) => each.types.includes(name)) &&
            !from.some((each) => given.get(each)!.has(name))
          );
        },
      );
      return [...calls.map(({ name }) => name), ...types.map(([text]) => text)].map(
        (name) => `${contract.id}: ${name}`,
      );
    });

    expect(missing, 'Give the type a TSDoc, or a form a card can write').toEqual([]);
  });

  it('describe every required field of an options type', () => {
    const undescribed = contracts
      .filter((contract) => !contract.vendored)
      .flatMap((contract) =>
        contract.options.flatMap((table) =>
          table.fields
            .filter((field) => !field.optional && field.doc === undefined)
            .map((field) => `${contract.id} ${table.name}.${field.name}`),
        ),
      );
    expect(undescribed).toEqual([]);
  });
});

/** Whether a name is PascalCase, not a constant in capitals. */
const pascal = (name: string) => /^[A-Z]/.test(name) && !/^[A-Z][A-Z0-9_]*$/.test(name);
/** A React component, which takes `props`. */
const component = (factory: Factory) => factory.parameters[0]?.name === 'props';

/** Pairs of names that differ only in case. */
const clashesIn = (where: string, names: readonly string[]) => {
  const seen = new Map<string, string>();
  return [...new Set(names)].flatMap((name) => {
    const other = seen.get(name.toLowerCase());
    seen.set(name.toLowerCase(), name);
    return other === undefined ? [] : [`${where}: ${other} / ${name}`];
  });
};

describe('names', () => {
  const kit = contracts.filter((contract) => !contract.vendored);
  const valueGroups = ['functions', 'accessors', 'outputs', 'constants', 'helpers'] as const;

  it('write PascalCase values only for schemas, table definitions and React components', async () => {
    const others: string[] = [];
    for (const contract of kit) {
      for (const factory of contract.factories) {
        if (pascal(factory.name) && !component(factory))
          others.push(`${contract.id}.${factory.name}`);
      }
      const named = valueGroups.flatMap((group) => contract[group]).filter(pascal);
      if (named.length === 0) continue;
      const entry = await import(contract.specifier);
      const values = entry[contract.namespace] ?? entry;
      for (const name of named) {
        if (!('~parts' in values[name])) others.push(`${contract.id}.${name}`);
      }
    }
    expect(others).toEqual([]);
  });

  it('never name a factory result like a schema', () => {
    const schemas = new Set(kit.flatMap((contract) => contract.schemas));
    const clashes = kit.flatMap((contract) =>
      contract.factories
        .map((factory) => factory.returns?.match(/^(?:Promise<)?(\w+)/)?.[1])
        .filter((type) => type !== undefined && schemas.has(type))
        .map((type) => `${contract.id}: ${type}`),
    );
    expect(clashes).toEqual([]);
  });

  it('never give two values names that differ only in case', async () => {
    const clashes = kit.flatMap((contract) =>
      clashesIn(contract.id, [
        contract.namespace,
        ...contract.factories.filter((factory) => !component(factory)).map(({ name }) => name),
        ...valueGroups.flatMap((group) => contract[group]),
        ...contract.schemas,
      ]),
    );
    clashes.push(...clashesIn('@typegpu/kit', Object.keys(await import('@typegpu/kit'))));
    expect(clashes).toEqual([]);
  });
});
