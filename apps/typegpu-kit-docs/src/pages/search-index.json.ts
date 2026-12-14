// Static search index of modules, symbols, SKILL.md tasks, guides and examples.
// Works in both dev and static builds; production builds layer Pagefind full-text results beneath.
import { loadModules } from '../components/site/load.ts';
import { buildSearchIndex } from '../components/site/search.ts';
import { loadIndex } from '../components/site/sidebar.ts';
import { loadTaskIndex } from '../components/site/task-index.ts';
import { examples } from '../examples/examples.ts';

export async function GET() {
  const [modules, { pages }] = await Promise.all([loadModules(), loadIndex()]);
  const tasks = loadTaskIndex();
  const items = buildSearchIndex({ modules, pages, tasks, examples });
  return Response.json(items);
}
