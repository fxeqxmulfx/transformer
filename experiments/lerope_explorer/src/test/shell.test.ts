// @vitest-environment happy-dom
// The frame: the contents list and the article follow the chosen language, and the chapter in
// view stays the same when the language changes.

import { describe, expect, it } from 'vitest';
import { createKernel } from '../kernel/kernel';
import { mountShell } from '../ui/shell';
import { LOCALES, translator } from '../i18n';

describe('shell', () => {
  it('shows the contents list in the chosen language and keeps the chapter in view', () => {
    const kernel = createKernel();
    const root = document.createElement('div');
    document.body.append(root);
    const unmount = mountShell(root, kernel);
    for (const locale of LOCALES) {
      kernel.send({ type: 'locale', locale });
      const tr = translator(locale);
      expect(root.querySelector('.toc')?.textContent).toContain(tr.t('title.rotate'));
      expect(root.querySelector('.article')?.textContent).toContain(tr.t('rotate.h2'));
      expect(document.title).toBe(`${tr.t('title.rotate')} · LeRoPE explorer`);
    }
    unmount();
    root.remove();
  });
});
