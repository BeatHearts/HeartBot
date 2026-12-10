// bots.html: the strength table, one section per trained bot (from bots/manifest.json), and the
// rule bots (from the registry). Only the explanation of how a trained bot decides is keyed by
// its kind, A or B.

import { listBots } from '../bots/registry.js';
import { weightBytes } from '../bots/net.js';
import { avatarHTML, markOf, tintOf, nameParts } from '../ui/art.js';
import { trainedBots, XINXIN, esc, points, count, hands, hiddenLayers, megabytes, words } from './data.js';

// "Trained bot, one network", "Trained bot, six networks"
function kindOf(bot) {
  const n = Object.keys(bot.nets || {}).length;
  return n ? `Trained bot, ${words(n)} network${n === 1 ? '' : 's'}` : 'A trained bot';
}

const HOW = {
  A(bot) {
    const layers = bot.nets && bot.nets.policy ? bot.nets.policy.layers : null;
    const sees = bot.input ? `the ${count(bot.input)} numbers` : 'the numbers';
    const net = hiddenLayers(layers) ? `A network with ${hiddenLayers(layers)}` : 'A network';
    return `<p>It reads ${sees} that describe what its seat can see: its hand, the cards it passed and received, every card played so far and who played it, and the points each player has taken. ${net} gives each card a score, and the bot plays the legal card with the highest score.</p>`;
  },
  B(bot) {
    const nets = Object.values(bot.nets || {});
    const shapes = nets.map((net) => hiddenLayers(net.layers));
    const same = nets.length && shapes.every((s) => s && s === shapes[0]);
    const sizes = same ? ` Each of its ${words(nets.length)} networks has ${shapes[0]}.` : '';
    return `<p>The selector network reads what its seat can see. For the pass, it chooses between a specialist for normal passing and one that passes to set up a moon shot. For each card played, it chooses among one for normal play, one that tries to shoot the moon, and one that tries to stop someone else from shooting it. The chosen specialist gives each card a score, and the bot plays the legal card with the highest score.${sizes}</p>`;
  },
};

function avatar(bot, order) {
  return avatarHTML(markOf(bot), tintOf(bot.id, order.indexOf(bot.id)));
}

function strengthRow(bot, order) {
  const s = bot.stats || {};
  const [main, tag] = nameParts(bot.name); // "(System A)" on its own line keeps the table narrow on phones
  return `<tr><th scope="row"><span class="who">${avatar(bot, order)}<span>${esc(main)}${tag ? `<span class="name-tag">${esc(tag)}</span>` : ''}</span></span></th>` +
    `<td class="num">${hands(s.hands_trained)}</td><td class="num">${points(s.vs_xinxin_greedy)}</td><td class="num">${points(s.vs_xinxin_sampled)}</td></tr>`;
}

function section(bot, order) {
  const id = esc(bot.id);
  const s = bot.stats || {};
  const facts = [];
  if (typeof s.hands_trained === 'number') facts.push(['Trained on', `${hands(s.hands_trained)} hands`]);
  if (typeof s.vs_xinxin_greedy === 'number') facts.push(['Against xinxin', `${points(s.vs_xinxin_greedy)} points per hand`]);
  if (bot.nets) facts.push(['Download', megabytes(weightBytes(bot))]);
  return `<section class="bot" id="${id}" aria-labelledby="bot-${id}">
  <div class="bot-head">${avatar(bot, order)}<div><h2 id="bot-${id}">${esc(bot.name)}</h2><p class="bot-kind">${kindOf(bot)}</p></div></div>
  <div class="bot-body">
  ${bot.description ? `<p>${esc(bot.description)}</p>` : ''}
  ${HOW[bot.kind] ? HOW[bot.kind](bot) : ''}
  ${facts.length ? `<dl class="facts">${facts.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('')}</dl>` : ''}
  <p><a class="go" href="./?left=${encodeURIComponent(bot.id)}">Play against ${esc(bot.name)}</a></p>
  </div>
</section>`;
}

function ruleItem(bot, order) {
  return `<li>${avatar(bot, order)}<span class="name">${esc(bot.name)}</span>` +
    `<p>${esc(bot.description)}</p><a class="go" href="./?left=${encodeURIComponent(bot.id)}">Play against ${esc(bot.name)}</a></li>`;
}

const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

export async function init() {
  const trained = await trainedBots();
  const rules = listBots().filter((b) => b.kind === 'rule');
  // The same order as the table's list, so every bot keeps its colour
  const order = [...trained.map((b) => b.id), ...rules.map((b) => b.id)];

  const body = document.getElementById('strength-body');
  body.innerHTML = trained.map((b) => strengthRow(b, order)).join('') +
    `<tr class="is-ref"><th scope="row">xinxin itself</th><td class="num">–</td><td class="num">${points(XINXIN)}</td><td class="num">–</td></tr>`;

  // "Seven bots can sit at the table: two we trained ... class project, and five that follow fixed rules."
  const all = trained.length + rules.length;
  document.getElementById('bots-lede').textContent = `${cap(words(all))} bots can sit at the table: ${words(trained.length)} we trained with reinforcement learning for our MIT 6.7920 class project, and ${words(rules.length)} that follow${rules.length === 1 ? 's' : ''} fixed rules. You choose who fills the other three seats.`;

  const box = document.getElementById('trained');
  box.innerHTML = trained.map((b) => section(b, order)).join('');
  box.removeAttribute('aria-busy');

  document.getElementById('rule-list').innerHTML = rules.map((b) => ruleItem(b, order)).join('');

  // A link such as bots.html#system-b lands on that bot once its section exists
  const target = location.hash && document.getElementById(decodeURIComponent(location.hash.slice(1)));
  if (target) target.scrollIntoView();
}
