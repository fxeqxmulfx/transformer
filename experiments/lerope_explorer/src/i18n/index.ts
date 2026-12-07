// Translations. A view asks a translator for a key; the translator returns the text of the
// locale, with its formulas and nodes placed where the {n} placeholders stand. A locale whose
// dictionary lacks a key does not typecheck, so every string a view shows has every translation.

import type { Child } from '../ui/dom';
import { en, type Key } from './en';
import { ru } from './ru';
import { ja } from './ja';

export type { Key } from './en';

export const LOCALES = ['en', 'ru', 'ja'] as const;
export type Locale = (typeof LOCALES)[number];

export const LOCALE_NAMES: Record<Locale, string> = {
  en: 'English',
  ru: 'Русский',
  ja: '日本語',
};

export const DICTIONARIES: Record<Locale, Record<Key, string>> = {
  en,
  ru,
  ja,
};

/** Split a template at its {n} placeholders and put the given parts in their places, in order. */
export function rich(template: string, parts: readonly Child[]): Child[] {
  const out: Child[] = [];
  let last = 0;
  for (const match of template.matchAll(/\{(\d+)\}/g)) {
    const at = match.index ?? 0;
    if (at > last) out.push(template.slice(last, at));
    const i = Number(match[1]);
    if (i >= parts.length) throw new Error(`template "${template}" needs part ${i}, got ${parts.length}`);
    out.push(parts[i]);
    last = at + match[0].length;
  }
  if (last < template.length) out.push(template.slice(last));
  return out;
}

export interface Translator {
  /** The plain text of a key. */
  t(key: Key): string;
  /** The text of a key with its placeholders filled by nodes (formulas, emphasis), in order. */
  rich(key: Key, ...parts: Child[]): Child[];
  /** The text of a key with its placeholders filled by strings, for titles and labels that take plain text. */
  format(key: Key, ...parts: string[]): string;
}

export function translator(locale: Locale): Translator {
  const dict = DICTIONARIES[locale];
  return {
    t: (key) => dict[key],
    rich: (key, ...parts) => rich(dict[key], parts),
    format: (key, ...parts) => dict[key].replace(/\{(\d+)\}/g, (_, i: string) => parts[Number(i)] ?? `{${i}}`),
  };
}

/** The first supported locale that a language tag such as "ru-RU" or "ja" names, or null. */
export function localeFromTag(tag: string | null | undefined): Locale | null {
  const language = (tag ?? '').slice(0, 2).toLowerCase();
  return (LOCALES as readonly string[]).includes(language) ? (language as Locale) : null;
}
