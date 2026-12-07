// Small DOM and SVG helpers. Views build their nodes with these and never touch the state.
// All strings passed here come from this code base, never from a user or a file.

import katex from 'katex';

export type Child = Node | string | number | null | undefined | false | readonly Child[];

interface Props {
  className?: string;
  style?: Partial<Record<'width' | 'height' | 'left' | 'top' | 'color' | 'background' | 'opacity', string>>;
  attrs?: Record<string, string | number | boolean>;
  on?: Partial<Record<'click' | 'input' | 'change' | 'pointerdown' | 'pointermove' | 'pointerup' | 'mouseenter' | 'mouseleave', (e: Event) => void>>;
}

function append(node: Node, children: readonly Child[]): void {
  for (const child of children) {
    if (child === null || child === undefined || child === false) continue;
    if (Array.isArray(child)) append(node, child as readonly Child[]);
    else if (child instanceof Node) node.appendChild(child);
    else node.appendChild(document.createTextNode(String(child)));
  }
}

export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props?: Props | null,
  ...children: Child[]
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (props?.className) node.className = props.className;
  if (props?.style) Object.assign(node.style, props.style);
  if (props?.attrs) for (const [k, v] of Object.entries(props.attrs)) node.setAttribute(k, String(v));
  if (props?.on) for (const [k, fn] of Object.entries(props.on)) if (fn) node.addEventListener(k, fn);
  append(node, children);
  return node;
}

const SVG_NS = 'http://www.w3.org/2000/svg';

export function svg<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string | number | undefined> = {},
  ...children: Child[]
): SVGElementTagNameMap[K] {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined) node.setAttribute(k, String(v));
  append(node, children);
  return node;
}

/** Remove every child of a node. */
export function clear(node: Element): void {
  while (node.firstChild) node.removeChild(node.firstChild);
}

/** A formula, typeset by KaTeX. The source is a constant written in this code base. */
export function tex(source: string, display = false): HTMLElement {
  const span = document.createElement(display ? 'div' : 'span');
  span.className = display ? 'math display' : 'math';
  span.innerHTML = katex.renderToString(source, { throwOnError: false, displayMode: display });
  return span;
}

export interface SliderOptions {
  label: Child;
  min: number;
  max: number;
  step: number;
  value: number;
  format?: (v: number) => string;
  onInput: (v: number) => void;
}

/** A labelled range input that reports its value on every input event. */
export function slider(o: SliderOptions): HTMLElement {
  const format = o.format ?? ((v: number) => String(Number(v.toFixed(3))));
  const readout = h('output', { className: 'readout' }, format(o.value));
  const input = h('input', {
    attrs: { type: 'range', min: o.min, max: o.max, step: o.step, value: o.value },
    on: {
      input: (e) => {
        const v = Number((e.target as HTMLInputElement).value);
        readout.textContent = format(v);
        o.onInput(v);
      },
    },
  });
  return h('label', { className: 'control' }, h('span', { className: 'control-label' }, o.label), input, readout);
}

export function button(label: Child, onClick: () => void, className = ''): HTMLButtonElement {
  return h('button', { className: `btn ${className}`.trim(), on: { click: () => onClick() } }, label);
}

/** A row of exclusive choices. The active one is marked. */
export function choice<T extends string | number | boolean>(
  options: readonly { value: T; label: Child }[],
  current: T,
  onChoose: (value: T) => void,
): HTMLElement {
  return h(
    'div',
    { className: 'choice' },
    options.map((o) =>
      h(
        'button',
        {
          className: `btn${o.value === current ? ' active' : ''}`,
          attrs: { 'aria-pressed': o.value === current ? 'true' : 'false' },
          on: { click: () => onChoose(o.value) },
        },
        o.label,
      ),
    ),
  );
}

/** Explanatory text. Child arguments may be strings, nodes or tex() results. */
export function p(...children: Child[]): HTMLParagraphElement {
  return h('p', null, ...children);
}

/** A "before reading on" question, answered below it in a disclosure element. The label is translated by the caller. */
export function quiz(question: Child, answer: Child, label: Child): HTMLElement {
  return h(
    'details',
    { className: 'quiz' },
    h('summary', null, label, ' ', question),
    h('div', { className: 'answer' }, answer),
  );
}

/** A widget frame: a title line, the figure, and its controls. */
export function panel(title: Child, ...children: Child[]): HTMLElement {
  return h('section', { className: 'panel' }, h('h3', { className: 'panel-title' }, title), ...children);
}

export function controls(...children: Child[]): HTMLElement {
  return h('div', { className: 'controls' }, ...children);
}

/** Map a value from [a0, a1] to [b0, b1] linearly. */
export function lerp(value: number, a0: number, a1: number, b0: number, b1: number): number {
  return b0 + ((value - a0) / (a1 - a0)) * (b1 - b0);
}

/** The colour language: rows and keys, the two axes, and the value of a signed score. */
export const COLOR = {
  query: '#ffd166',
  key: '#4cc9f0',
  value: '#c77dff',
  y: '#4ea8ff',
  x: '#6ee7a0',
  text: '#e9c46a',
  control: '#94a3b8',
  window: '#c77dff',
  positive: '#4cc9f0',
  negative: '#ff6b6b',
  muted: '#8b98a5',
  grid: '#243041',
  ink: '#e6edf3',
} as const;

/** Colors for bands: fixed, cycled by band index. */
export const BAND_COLORS = [
  '#ffd166', '#4cc9f0', '#ef476f', '#06d6a0', '#c77dff', '#f78c6b', '#8ecae6', '#b5e48c',
  '#ffb703', '#90be6d', '#f4a261', '#adb5bd', '#e76f51', '#2a9d8f', '#e9c46a', '#a8dadc',
];

export function bandColor(j: number): string {
  return BAND_COLORS[j % BAND_COLORS.length];
}

/** Signed value in [−1, 1] to a colour: coral below zero, cyan above, dark at zero. */
export function signedColor(v: number): string {
  const a = Math.min(1, Math.abs(v));
  const base = v >= 0 ? [76, 201, 240] : [255, 107, 107];
  const mix = (c: number) => Math.round(11 + (c - 11) * a);
  return `rgb(${mix(base[0])}, ${mix(base[1])}, ${mix(base[2])})`;
}

/** Sequential colour from dark to amber, for a weight in [0, 1]. */
export function weightColor(w: number): string {
  const a = Math.min(1, Math.max(0, w));
  const mix = (lo: number, hi: number) => Math.round(lo + (hi - lo) * a);
  return `rgb(${mix(16, 255)}, ${mix(21, 209)}, ${mix(28, 102)})`;
}
