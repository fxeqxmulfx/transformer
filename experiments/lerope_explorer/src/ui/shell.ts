// The page frame: the language switch, the chapter list, the article, and previous and next links.
// It mounts exactly one chapter at a time. It rebuilds the frame when the language changes, and
// remounts the chapter when the navigation names another one.

import type { Kernel } from '../kernel/kernel';
import type { ChapterId } from '../kernel/messages';
import { CHAPTERS, type ChapterSpec } from '../chapters';
import { LOCALES, LOCALE_NAMES, translator, type Locale } from '../i18n';
import { button, clear, h } from './dom';

interface Frame {
  toc: HTMLElement;
  article: HTMLElement;
  links: Map<ChapterId, HTMLAnchorElement>;
}

export function mountShell(root: HTMLElement, kernel: Kernel): () => void {
  let frameLocale: Locale | null = null;
  let article: HTMLElement | null = null;
  let links = new Map<ChapterId, HTMLAnchorElement>();
  let current: ChapterId | null = null;
  let dispose: () => void = () => {};

  const unsubscribe = kernel.watch(
    (s) => [s.nav.chapter, s.locale] as const,
    ([id, locale]) => {
      if (locale !== frameLocale) {
        dispose();
        dispose = () => {};
        current = null;
        clear(root);
        const frame = buildFrame(kernel, locale);
        links = frame.links;
        article = frame.article;
        root.append(frame.toc, frame.article);
        frameLocale = locale;
      }
      if (id === current || !article) return;
      dispose();
      clear(article);
      current = id;
      const index = CHAPTERS.findIndex((c) => c.id === id);
      const spec: ChapterSpec = CHAPTERS[index];
      for (const [key, link] of links) link.classList.toggle('active', key === id);
      dispose = spec.mount(article, kernel);
      article.append(pager(index, kernel, locale));
      document.title = `${translator(locale).t(spec.titleKey)} · LeRoPE explorer`;
      window.scrollTo({ top: 0 });
    },
  );
  return () => {
    dispose();
    unsubscribe();
  };
}

function buildFrame(kernel: Kernel, locale: Locale): Frame {
  const tr = translator(locale);
  const links = new Map<ChapterId, HTMLAnchorElement>();
  const toc = h(
    'nav',
    { className: 'toc', attrs: { 'aria-label': tr.t('toc.label') } },
    h('div', { className: 'brand' }, 'LeRoPE explorer'),
    h(
      'div',
      { className: 'lang', attrs: { role: 'group', 'aria-label': tr.t('ui.language') } },
      LOCALES.map((l) =>
        h(
          'button',
          {
            className: `btn${l === locale ? ' active' : ''}`,
            attrs: { 'aria-pressed': l === locale ? 'true' : 'false', lang: l },
            on: { click: () => kernel.send({ type: 'locale', locale: l }) },
          },
          LOCALE_NAMES[l],
        ),
      ),
    ),
    h(
      'ol',
      null,
      CHAPTERS.map((c, i) => {
        const link = h(
          'a',
          {
            attrs: { href: `#${c.id}` },
            on: {
              click: (e) => {
                e.preventDefault();
                kernel.send({ type: 'nav', chapter: c.id });
              },
            },
          },
          h('span', { className: 'num' }, String(i + 1).padStart(2, '0')),
          h('span', null, tr.t(c.titleKey)),
        );
        links.set(c.id, link);
        return h('li', null, link);
      }),
    ),
    h('p', { className: 'toc-note' }, tr.t('toc.note')),
  );
  return { toc, article: h('main', { className: 'article' }), links };
}

function pager(index: number, kernel: Kernel, locale: Locale): HTMLElement {
  const tr = translator(locale);
  const prev = CHAPTERS[index - 1];
  const next = CHAPTERS[index + 1];
  return h(
    'footer',
    { className: 'pager' },
    prev
      ? button(`← ${tr.t(prev.titleKey)}`, () => kernel.send({ type: 'nav', chapter: prev.id }), 'ghost')
      : h('span'),
    next
      ? button(`${tr.t(next.titleKey)} →`, () => kernel.send({ type: 'nav', chapter: next.id }), 'ghost')
      : h('span'),
  );
}
