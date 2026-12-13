/** The languages a page can be read in; English is the original of every note. */
export const languages = ["en", "ru", "fr", "ja"] as const;
export type Lang = (typeof languages)[number];

export function isLang(value: string): value is Lang {
  return (languages as readonly string[]).includes(value);
}

/** Each language's name in that language, for the switcher. */
export const languageNames: Readonly<Record<Lang, string>> = {
  en: "English",
  ru: "Русский",
  fr: "Français",
  ja: "日本語",
};

/** The site's own words around an article. */
export interface Chrome {
  /** The name of the site's main navigation, for screen readers. */
  readonly navigation: string;
  readonly journal: string;
  readonly created: string;
  readonly updated: string;
  readonly minutes: (minutes: number) => string;
  /** The label of the language switcher. */
  readonly languages: string;
  readonly topics: { readonly experiments: string; readonly methods: string };
  readonly repository: string;
  /** Added after the title of a linked note that exists only in English. */
  readonly inEnglish: string;
}

export const chrome: Readonly<Record<Lang, Chrome>> = {
  en: {
    navigation: "Main",
    journal: "Journal",
    created: "Created",
    updated: "Updated",
    minutes: (minutes) => `${minutes} min read`,
    languages: "Languages",
    topics: { experiments: "Experiments", methods: "Methods" },
    repository: "GitHub repository",
    inEnglish: "",
  },
  ru: {
    navigation: "Основная навигация",
    journal: "Журнал",
    created: "Создано",
    updated: "Обновлено",
    minutes: (minutes) => `${minutes} мин чтения`,
    languages: "Языки",
    topics: { experiments: "Эксперименты", methods: "Методы" },
    repository: "Репозиторий на GitHub",
    inEnglish: " (на английском)",
  },
  fr: {
    navigation: "Navigation principale",
    journal: "Journal",
    created: "Créé",
    updated: "Mis à jour",
    minutes: (minutes) => `${minutes} min de lecture`,
    languages: "Langues",
    topics: { experiments: "Expériences", methods: "Méthodes" },
    repository: "Dépôt GitHub",
    inEnglish: " (en anglais)",
  },
  ja: {
    navigation: "メインナビゲーション",
    journal: "ジャーナル",
    created: "作成",
    updated: "更新",
    minutes: (minutes) => `${minutes}分で読めます`,
    languages: "言語",
    topics: { experiments: "実験", methods: "手法" },
    repository: "GitHub リポジトリ",
    inEnglish: "（英語）",
  },
};

/** How a language writes numbers: grouped digits, its decimal sign and a true minus sign. */
export interface Numbers {
  /** A whole number with the language's digit groups: 4,656 or 4 656. */
  readonly int: (n: number) => string;
  /** `digits` decimals, without "−0". */
  readonly fixed: (x: number, digits?: number) => string;
  /** As `fixed`, with "+" before a positive number. */
  readonly plus: (x: number, digits?: number) => string;
  /** x · 10^e to two significant digits: 5.6 × 10⁻⁴. */
  readonly scientific: (x: number) => string;
  /** A complex number x + iy. */
  readonly complex: (z: { readonly x: number; readonly y: number }) => string;
}

/** An exponent in superscript, with a true minus. */
export function power(e: number): string {
  return String(e).replace(/-/g, "⁻").replace(/\d/g, (digit) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(digit)]);
}

/** Languages that write the decimal sign as a comma. */
const decimalComma: ReadonlySet<Lang> = new Set(["ru", "fr"]);

export function numbers(lang: Lang): Numbers {
  const point = decimalComma.has(lang) ? "," : ".";
  const fixed = (x: number, digits = 2) => {
    const text = x.toFixed(digits);
    return (Number(text) === 0 ? (0).toFixed(digits) : text).replace("-", "−").replace(".", point);
  };
  return {
    int: (n) => n.toLocaleString(lang),
    fixed,
    plus: (x, digits = 2) => (x > 0 ? "+" : "") + fixed(x, digits),
    scientific: (x) => {
      const [mantissa, exponent] = x.toExponential(1).split("e");
      return `${mantissa.replace(".", point)} × 10${power(Number(exponent))}`;
    },
    complex: ({ x, y }) => {
      const imaginary = fixed(Math.abs(y));
      return `${fixed(x)} ${y < 0 && Number(Math.abs(y).toFixed(2)) !== 0 ? "−" : "+"} ${imaginary}i`;
    },
  };
}

/** A no-break space, to keep two words on one line. */
export const nbsp = "\u00a0";

/**
 * French spacing: a no-break space before a colon and inside « », and a narrow
 * no-break space before ; ! ? and %. Write the text with plain spaces; this puts
 * the right ones in.
 */
export function frenchSpacing(text: string): string {
  return text
    .replace(/ ([;!?%])/g, "\u202f$1")
    .replace(/ :/g, "\u00a0:")
    .replace(/« /g, "«\u00a0")
    .replace(/ »/g, "\u00a0»");
}

/** `value` with `f` applied to every string in it, including the strings its functions return. */
export function mapStrings<T>(value: T, f: (text: string) => string): T {
  if (typeof value === "string") return f(value) as T;
  if (typeof value === "function") return ((...args: unknown[]) => mapStrings((value as (...args: unknown[]) => unknown)(...args), f)) as T;
  if (Array.isArray(value)) return value.map((item) => mapStrings(item, f)) as T;
  if (value !== null && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, mapStrings(item, f)])) as T;
  return value;
}
