import { describe, expect, it } from 'vitest';
import { homeOf } from '../src/build/terms.ts';
import { plain, terms } from '../src/components/site/terms.ts';
import { pageFiles } from '../src/contracts/agents.ts';

describe('the terms', () => {
  it('are told apart by every form', () => {
    const forms = [...terms.flatMap((term) => [term.term, ...(term.also ?? [])]), ...plain];
    const lower = forms.map((form) => form.toLowerCase());
    expect(forms.filter((form, at) => lower.indexOf(form.toLowerCase()) !== at)).toEqual([]);
  });

  it('each have a home on a page: a section, its opening or their row among the words', () => {
    const pages = new Set(pageFiles().map(({ id }) => (id === 'index' ? '/' : `/${id}/`)));
    expect(terms.filter(({ home }) => !pages.has(home.replace(/#.*$/, '')))).toEqual([]);
    for (const term of terms) expect(homeOf(term).label, term.term).not.toBe('');
  });
});
