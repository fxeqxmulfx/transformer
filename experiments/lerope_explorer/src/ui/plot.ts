// Plain SVG plots: lines, heat maps and columns. Each returns an element that a view can place.

import { COLOR, svg, weightColor } from './dom';

export interface Series {
  ys: readonly number[];
  color: string;
  width?: number;
  opacity?: number;
  dashed?: boolean;
}

export interface LinePlotOptions {
  xs: readonly number[];
  series: readonly Series[];
  width: number;
  height: number;
  yMin: number;
  yMax: number;
  xLabel?: string;
  yLabel?: string;
  xTicks?: number[];
  yTicks?: number[];
}

/** A line plot with fixed axes. Its series are drawn in order, so later ones sit on top. */
export function linePlot(o: LinePlotOptions): SVGSVGElement {
  const pad = { l: 46, r: 14, t: 12, b: 34 };
  const iw = o.width - pad.l - pad.r;
  const ih = o.height - pad.t - pad.b;
  const xMin = o.xs[0];
  const xMax = o.xs[o.xs.length - 1];
  const sx = (x: number) => pad.l + ((x - xMin) / (xMax - xMin)) * iw;
  const sy = (y: number) => pad.t + ((o.yMax - y) / (o.yMax - o.yMin)) * ih;
  const xTicks = o.xTicks ?? [xMin, xMax];
  const yTicks = o.yTicks ?? [o.yMin, 0, o.yMax];
  const children: (SVGElement | string)[] = [];
  for (const t of yTicks) {
    children.push(svg('line', { x1: pad.l, x2: o.width - pad.r, y1: sy(t), y2: sy(t), stroke: t === 0 ? COLOR.muted : COLOR.grid, 'stroke-dasharray': t === 0 ? undefined : '2 4' }));
    children.push(svg('text', { x: pad.l - 8, y: sy(t) + 4, fill: COLOR.muted, 'font-size': 12, 'text-anchor': 'end' }, String(t)));
  }
  for (const t of xTicks) {
    children.push(svg('text', { x: sx(t), y: o.height - 14, fill: COLOR.muted, 'font-size': 12, 'text-anchor': 'middle' }, String(t)));
  }
  if (o.xLabel) children.push(svg('text', { x: o.width - pad.r, y: o.height - 2, fill: COLOR.muted, 'font-size': 12, 'text-anchor': 'end' }, o.xLabel));
  for (const s of o.series) {
    const d = o.xs.map((x, i) => `${i === 0 ? 'M' : 'L'} ${sx(x).toFixed(2)} ${sy(s.ys[i]).toFixed(2)}`).join(' ');
    children.push(svg('path', { d, fill: 'none', stroke: s.color, 'stroke-width': s.width ?? 1.5, opacity: s.opacity ?? 1, 'stroke-dasharray': s.dashed ? '5 4' : undefined, 'stroke-linejoin': 'round' }));
  }
  return svg('svg', { viewBox: `0 0 ${o.width} ${o.height}`, width: o.width, height: o.height, class: 'figure', role: 'img' }, ...children);
}

export interface HeatOptions {
  rows: number;
  cols: number;
  cell: number;
  /** Value of a cell, or null for a cell that is not visible. */
  value: (r: number, c: number) => number | null;
  color: (v: number) => string;
  /** Called with the cell coordinates when a visible cell is clicked. */
  onCell?: (r: number, c: number) => void;
  /** Cells to outline, for example the row of the query. */
  highlightRow?: number;
  rowLabels?: readonly string[];
  colLabels?: readonly string[];
  title?: string;
  /** Format the number shown inside each cell. */
  format?: (v: number) => string;
  showValues?: boolean;
  /** Colour of the number inside a cell, for cells that are light or dark. */
  textColor?: (v: number) => string;
}

/** A grid of coloured cells. Hidden cells are drawn empty, so causal masks read at a glance. */
export function heatMap(o: HeatOptions): SVGSVGElement {
  const labelW = o.rowLabels ? 40 : 6;
  const labelH = o.colLabels ? 20 : 6;
  const w = labelW + o.cols * o.cell + 6;
  const h = labelH + o.rows * o.cell + 6;
  const children: (SVGElement | string)[] = [];
  for (let r = 0; r < o.rows; r++) {
    if (o.rowLabels) children.push(svg('text', { x: labelW - 6, y: labelH + r * o.cell + o.cell / 2 + 4, fill: COLOR.muted, 'font-size': 12, 'text-anchor': 'end' }, o.rowLabels[r]));
    for (let c = 0; c < o.cols; c++) {
      const v = o.value(r, c);
      const x = labelW + c * o.cell;
      const y = labelH + r * o.cell;
      if (v === null) {
        children.push(svg('rect', { x: x + 1, y: y + 1, width: o.cell - 2, height: o.cell - 2, fill: 'none', stroke: COLOR.grid, 'stroke-dasharray': '2 3' }));
        continue;
      }
      const cell = svg('rect', {
        x: x + 1,
        y: y + 1,
        width: o.cell - 2,
        height: o.cell - 2,
        fill: o.color(v),
        stroke: o.highlightRow === r ? COLOR.query : 'none',
        'stroke-width': o.highlightRow === r ? 2 : 0,
        rx: 3,
        style: o.onCell ? 'cursor:pointer' : undefined,
      });
      if (o.onCell) {
        const row = r;
        const col = c;
        cell.addEventListener('click', () => o.onCell?.(row, col));
      }
      children.push(cell);
      if (o.showValues && o.format) {
        children.push(svg('text', { x: x + o.cell / 2, y: y + o.cell / 2 + 4, fill: o.textColor?.(v) ?? COLOR.ink, 'font-size': 11, 'text-anchor': 'middle', 'pointer-events': 'none' }, o.format(v)));
      }
    }
  }
  if (o.colLabels) {
    o.colLabels.forEach((label, c) => children.push(svg('text', { x: labelW + c * o.cell + o.cell / 2, y: labelH - 6, fill: COLOR.muted, 'font-size': 12, 'text-anchor': 'middle' }, label)));
  }
  return svg('svg', { viewBox: `0 0 ${w} ${h}`, width: w, height: h, class: 'figure', role: 'img', 'aria-label': o.title ?? 'heat map' }, ...children);
}

/** Heat colour for weights in [0, 1]. */
export const heatColor = (v: number) => weightColor(v);

export interface ColumnOptions {
  values: readonly number[];
  labels: readonly string[];
  width: number;
  height: number;
  min: number;
  max: number;
  colors: readonly string[];
  format?: (v: number) => string;
}

/** Vertical columns with labels underneath. Used for weights and logits. */
export function columns(o: ColumnOptions): SVGSVGElement {
  const pad = { t: 18, b: 34, l: 8, r: 8 };
  const n = o.values.length;
  const slot = (o.width - pad.l - pad.r) / n;
  const bw = Math.min(56, slot * 0.6);
  const ih = o.height - pad.t - pad.b;
  const zero = pad.t + ((o.max - 0) / (o.max - o.min)) * ih;
  const children: (SVGElement | string)[] = [
    svg('line', { x1: pad.l, x2: o.width - pad.r, y1: zero, y2: zero, stroke: COLOR.muted, 'stroke-width': 1 }),
  ];
  o.values.forEach((v, i) => {
    const cx = pad.l + slot * i + slot / 2;
    const top = pad.t + ((o.max - Math.max(v, 0)) / (o.max - o.min)) * ih;
    const bottom = pad.t + ((o.max - Math.min(v, 0)) / (o.max - o.min)) * ih;
    children.push(svg('rect', { x: cx - bw / 2, y: top, width: bw, height: Math.max(1, bottom - top), fill: o.colors[i], rx: 3 }));
    children.push(svg('text', { x: cx, y: top - 5 < 12 ? bottom + 14 : top - 5, fill: COLOR.ink, 'font-size': 12, 'text-anchor': 'middle' }, (o.format ?? ((x: number) => x.toFixed(2)))(v)));
    children.push(svg('text', { x: cx, y: o.height - 12, fill: COLOR.muted, 'font-size': 13, 'text-anchor': 'middle' }, o.labels[i]));
  });
  return svg('svg', { viewBox: `0 0 ${o.width} ${o.height}`, width: o.width, height: o.height, class: 'figure', role: 'img' }, ...children);
}
