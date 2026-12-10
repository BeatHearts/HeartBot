// The pages around the table (rules.html, bots.html, about.html): the suit shapes and the brand
// mark, then the page's own module from js/pages/ (named by <body data-page>).

import { SPRITE } from './ui/card-art.js';
import { BRAND_MARK } from './ui/art.js';

document.body.insertAdjacentHTML('afterbegin', SPRITE);
for (const el of document.querySelectorAll('[data-brand-mark]')) el.innerHTML = BRAND_MARK;

const PAGES = ['bots', 'rules', 'about'];
const page = document.body.dataset.page;
if (PAGES.includes(page)) {
  import(`./pages/${page}.js`)
    .then((module) => module.init())
    .catch((err) => console.error(`The ${page} page could not finish loading.`, err));
}
