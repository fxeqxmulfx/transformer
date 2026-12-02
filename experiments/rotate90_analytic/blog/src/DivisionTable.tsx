import { useStore } from "zustand";
import type { Store } from "./store.ts";

const modulus = 97;
const windowSize = 7;
const numerators = Array.from({ length: modulus }, (_, index) => index);
const denominators = numerators.slice(1);
const inverses = [0, ...denominators.map((b) => denominators.find((i) => (b * i) % modulus === 1)!)];

function quotient(a: number, b: number) {
  return (a * inverses[b]) % modulus;
}

function windowAround(values: readonly number[], value: number) {
  const first = Math.min(Math.max(0, value - values[0] - Math.floor(windowSize / 2)), values.length - windowSize);
  return values.slice(first, first + windowSize);
}

export function DivisionTable({ store }: { store: Store }) {
  const { numerator: a, denominator: b } = useStore(store, (state) => state.division);
  const { send } = store;
  const q = quotient(a, b);
  const rows = windowAround(numerators, a);
  const columns = windowAround(denominators, b);

  return (
    <div className="division-demo">
      <div className="division-controls">
        <label>
          Numerator a
          <select value={a} onChange={(event) => send({
            type: "set-division", operands: { numerator: Number(event.currentTarget.value) },
          })}>
            {numerators.map((value) => <option key={value} value={value}>{value}</option>)}
          </select>
        </label>
        <label>
          Denominator b
          <select value={b} onChange={(event) => send({
            type: "set-division", operands: { denominator: Number(event.currentTarget.value) },
          })}>
            {denominators.map((value) => <option key={value} value={value}>{value}</option>)}
          </select>
        </label>
        <output className="division-equation">
          <span>{a} / {b} mod 97 = <strong>{q}</strong></span>
          <small>{b} × {q} = {b * q} ≡ {a} (mod 97)</small>
        </output>
      </div>
      <table className="division-table">
        <caption>Numerators down the rows, denominators across the columns</caption>
        <thead>
          <tr>
            <th scope="col">a / b</th>
            {columns.map((col) => <th scope="col" key={col} data-axis-selected={col === b}>{col}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row}>
              <th scope="row" data-axis-selected={row === a}>{row}</th>
              {columns.map((col) => (
                <td key={col} data-axis-selected={row === a || col === b}>
                  <button
                    type="button"
                    aria-label={`${row} divided by ${col} equals ${quotient(row, col)} modulo 97`}
                    aria-pressed={row === a && col === b}
                    onClick={() => send({ type: "set-division", operands: { numerator: row, denominator: col } })}
                  >
                    {quotient(row, col)}
                  </button>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const rowTicks = [0, 24, 48, 72, 96];
const columnTicks = [1, 24, 48, 72, 96];
const traces = [49, 1].map((q) => ({
  q,
  rows: denominators.map((b) => (b * q) % modulus),
}));

export function DivisionTrace({ store }: { store: Store }) {
  const b = useStore(store, (state) => state.divisionTraceColumn);

  return (
    <figure className="analysis-figure division-trace">
      <figcaption>Where 49 and 1 appear</figcaption>
      <ul className="division-trace-key" aria-label="Plot key">
        {traces.map(({ q }) => (
          <li key={q}>
            <span className="division-trace-point" data-quotient={q} aria-hidden="true" />
            Quotient {q}
          </li>
        ))}
      </ul>
      <div className="division-trace-plot" aria-hidden="true">
        <span className="division-trace-row-axis">Row a</span>
        <div className="division-trace-grid">
          {rowTicks.map((a) => (
            <span className="division-trace-row" key={a} style={{ gridRow: a + 1 }}>
              <span>{a}</span>
            </span>
          ))}
          {columnTicks.map((column) => (
            <span className="division-trace-column" key={column} style={{ gridColumn: column }}>
              <span>{column}</span>
            </span>
          ))}
          <span className="division-trace-selected-column" style={{ gridColumn: b }} />
          {traces.map(({ q, rows }) => rows.map((a, index) => (
            <span
              className="division-trace-point"
              key={`${q}/${index + 1}`}
              data-quotient={q}
              data-selected={b === index + 1}
              style={{ gridColumn: index + 1, gridRow: a + 1 }}
            />
          )))}
        </div>
        <span className="division-trace-column-axis">Column b</span>
      </div>
      <div className="analysis-controls division-trace-controls">
        <label>
          Inspect column b
          <select value={b} onChange={(event) => store.send({
            type: "set-division-trace-column", column: Number(event.currentTarget.value),
          })}>
            {denominators.map((column) => <option key={column} value={column}>{column}</option>)}
          </select>
        </label>
        <output aria-live="polite" aria-atomic="true" className="division-trace-readout">
          {traces.map(({ q, rows }) => {
            const a = rows[b - 1];
            return (
              <span key={q}>
                <span><strong>Quotient {q}</strong> · Row {a}</span>{" "}
                <span>{a} ≡ {b} × {q} (mod 97)</span>
              </span>
            );
          })}
        </output>
      </div>
    </figure>
  );
}
