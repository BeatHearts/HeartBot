// about.html: the few numbers in the text come from bots/manifest.json.

import { listBots } from '../bots/registry.js';
import { weightBytes } from '../bots/net.js';
import { trainedBots, esc, count, list, megabytes, words } from './data.js';

function fill(name, html) {
  for (const el of document.querySelectorAll(`[data-fill="${name}"]`)) el.innerHTML = html;
}

export async function init() {
  const bots = await trainedBots();
  const a = bots.find((bot) => bot.kind === 'A');
  if (a && a.input) fill('input', count(a.input));
  // Download sizes, worked out from the layer sizes: "0.7 MB for Soloist (System A) and 4.1 MB for Ensemble (System B)"
  if (bots.length) fill('sizes', list(bots.map((bot) => `${megabytes(weightBytes(bot))} for ${esc(bot.name)}`)));
  // "the two bots we trained, Soloist (System A) and Ensemble (System B), and against five rule bots"
  const rules = listBots().filter((b) => b.kind === 'rule').length;
  if (bots.length) fill('bots', `the ${words(bots.length)} bot${bots.length === 1 ? '' : 's'} we trained, ${list(bots.map((b) => esc(b.name)))}, and against ${words(rules)} rule bot${rules === 1 ? '' : 's'}`);
}
