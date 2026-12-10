// rules.html: draws the example cards. Each <span class="pc" data-card="Q♠"> gets a real card.
// A card inside a picture that already has a label (role="img") stays silent; any other card
// is labelled with its full name ("Queen of spades").

import { cardSVG, cardLabel } from '../ui/card-art.js';
import { parseCard } from '../game/cards.js';

export function init() {
  for (const el of document.querySelectorAll('.pc[data-card]')) {
    let card;
    try {
      card = parseCard(el.dataset.card);
    } catch (err) {
      console.error(err);
      continue;
    }
    el.innerHTML = `<span class="card">${cardSVG(card)}</span>`;
    if (el.parentElement.closest('[role="img"]')) {
      el.setAttribute('aria-hidden', 'true');
    } else {
      el.setAttribute('role', 'img');
      const name = cardLabel(card);
      el.setAttribute('aria-label', name[0].toUpperCase() + name.slice(1));
    }
  }
}
