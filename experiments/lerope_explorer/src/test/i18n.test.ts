// The dictionaries: every locale has every key, each translation keeps the placeholders of the
// English text, and the helpers fill them in order. Also: every English key is used in the code.

import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';
import { describe, expect, it } from 'vitest';
import { DICTIONARIES, LOCALES, localeFromTag, rich, translator, type Key } from '../i18n';

const en = DICTIONARIES.en;
const keys = Object.keys(en) as Key[];

function placeholders(text: string): string[] {
  return [...text.matchAll(/\{(\d+)\}/g)].map((m) => m[1]).sort();
}

describe('dictionaries', () => {
  for (const locale of LOCALES) {
    const dict = DICTIONARIES[locale];

    it(`${locale} has exactly the English keys, none empty`, () => {
      expect(Object.keys(dict).sort()).toEqual([...keys].sort());
      for (const key of keys) expect(dict[key].trim(), key).not.toBe('');
    });

    it(`${locale} keeps the placeholders of each English text`, () => {
      for (const key of keys) {
        expect(placeholders(dict[key]), key).toEqual(placeholders(en[key]));
      }
    });
  }

  it('every English key is used by some source file', () => {
    const src = join(__dirname, '..');
    const files: string[] = [];
    const walk = (dir: string) => {
      for (const name of readdirSync(dir)) {
        const path = join(dir, name);
        if (statSync(path).isDirectory()) {
          if (relative(src, path) !== 'i18n') walk(path);
        } else if (path.endsWith('.ts') && !path.endsWith('.test.ts')) {
          files.push(readFileSync(path, 'utf8'));
        }
      }
    };
    walk(src);
    const code = files.join('\n');
    const unused = keys.filter((key) => !code.includes(`'${key}'`) && !code.includes(`"${key}"`));
    expect(unused).toEqual([]);
  });
});

describe('rich', () => {
  it('places the parts where the placeholders stand, in the order the template gives', () => {
    expect(rich('{1} comes before {0}', ['a', 'b'])).toEqual(['b', ' comes before ', 'a']);
  });

  it('keeps the text around the placeholders', () => {
    expect(rich('x = {0}.', ['1'])).toEqual(['x = ', '1', '.']);
  });

  it('throws when a placeholder has no part', () => {
    expect(() => rich('needs {1}', ['only one'])).toThrow();
  });
});

describe('translator', () => {
  it('fills string placeholders with format and node placeholders with rich', () => {
    const tr = translator('en');
    expect(tr.format('axes.mapBand', '2', 'y')).toBe('band 2: cos(θ̂ · Δy) / B');
    expect(tr.rich('chapter', 3)).toEqual(['Chapter ', 3]);
  });
});

describe('localeFromTag', () => {
  it('takes the first two letters of a supported tag and rejects the rest', () => {
    expect(localeFromTag('en-US')).toBe('en');
    expect(localeFromTag('fr-FR')).toBeNull();
    expect(localeFromTag(null)).toBeNull();
  });
});
