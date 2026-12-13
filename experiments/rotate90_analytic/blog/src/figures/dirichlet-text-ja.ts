import { numbers } from "../i18n.ts";
import type { DirichletText } from "./dirichlet-text.ts";

/** The Japanese figure texts. */

const n = numbers("ja");
const list = (values: readonly number[]) => values.map((x) => n.fixed(x)).join("、");
const threshold = `ln 2 / ${n.int(4656)}`;

export const dirichletTextJa: DirichletText = {
  numbers: n,
  play: "再生",
  pause: "一時停止",
  order: "並び順",
  natural: "自然な順",
  byLogarithm: "対数の順",
  roots: {
    caption: "図 1. 一つの波の 96 本の矢印 exp(2πi·kt/96)（t = 0, …, 95）を、前の矢印の先に次の矢印の根元をつないで並べたもの",
    circleLabel: (laid, visited) => `単位円上の 96 点。ここまでに置いた ${laid} 本の矢印は、そのうち ${visited} 点を指している`,
    circle: "どの矢印も 0 から",
    chainLabel: (laid, end) => `最初の ${laid} 本の矢印をつないだもの。終点は ${end}`,
    chain: "同じ矢印をつないだもの",
    frequency: "周波数 k",
    laid: (laid, total) => `置いた矢印：${total} 本中 ${laid} 本`,
    sum: (laid, sum) => `${laid} 本の矢印の和：${sum}`,
    average: (average) => ` · 96 本すべての平均：${average}`,
  },
  walk: {
    caption: "図 2. 97 を法として 5 を何度も掛けていく。剰余は自然な順、または対数の順に並べる",
    label: (byLog, steps) => `円周上の剰余 1〜96（${byLog ? "対数の順" : "自然な順"}）。巡回の ${steps} 歩を弦として描いている`,
    group: "剰余の並び順",
    steps: (steps, total) => `歩数：${total} 歩中 ${steps} 歩`,
    start: "5⁰ = 1 なので log 1 = 0",
    back: "5⁹⁶ ≡ 1 (mod 97)：96 個の剰余をすべて訪れて出発点に戻った",
    step: (power, reached, steps) => `5${power} ≡ ${reached} (mod 97) なので log ${reached} = ${steps}`,
  },
  characters: {
    caption: "図 3. a、b、a / b での指標 χₖ。割り算は a の矢印を b の角度だけ逆向きに回す",
    label: (k, a, b, q, notches) => `周波数 ${k} では、${a} の矢印は目盛り ${notches.a}、${b} の矢印は目盛り ${notches.b}、${a} / ${b} = ${q} の矢印は目盛り ${notches.q} にある`,
    frequency: (k) => `周波数 k：${k}`,
    notches: (chi, a, b, q, notches) => `${chi}(${a}) は目盛り ${notches.a}、${chi}(${b}) は目盛り ${notches.b}。${notches.a} − ${notches.b} ≡ ${notches.q} (mod 96) は ${chi}(${q}) の目盛りで、実際 ${a} / ${b} = ${q}。`,
    candidates: (chi, a, b, count, shown) => `${chi}(${a} / (${b} q)) = 1 となる候補 q は ${count === 1 ? "ただ一つ：" : `${count} 個：`}${shown}`,
  },
  clock: {
    caption: "図 4. 選んだ周波数についての時計 f(d) = Σ cos(2π·k·d/96)（重みはどれも 1）、または訓練後のシード 11 の時計（固有の重みと位相つき）。答えは上端の目盛り d = 0。棒はスコアが正なら外向き、負なら内向き",
    empty: "空の文字盤：周波数が一つも選ばれていない",
    label: (trained, frequencies, readout) => `${trained ? "訓練後のシード 11 の時計" : `${frequencies} 個の周波数による時計`}：${readout}`,
    answer: "答え",
    presets: "プリセット",
    presetNames: { seed11: "シード 11", all: "48 個すべて", none: "なし" },
    trained: "訓練後のシード 11",
    frequencies: "周波数 k（1〜48）",
    readout: (answer, rival, rivalScore, margin) => `f(0) = ${answer} · 最良の誤答候補 d = ${rival}：${rivalScore} · マージン ${margin}`,
    choose: "周波数を一つ以上選んでください。",
  },
  neurons: {
    caption: "図 5. 訓練中のシード 11 のニューロン一つ。対数の 96 目盛り上の u、v、w（それぞれ自分の最大値で正規化）、周波数 1〜48 でのパワー、u の主周波数での位相 φu − φv − φw",
    panels: ["log a に対する u(a)", "log b に対する v(b)", "log q に対する w(q)"],
    power: (panel) => `${panel} の周波数ごとのパワー`,
    phase: "位相 φu − φv − φw",
    phaseLabel: "ニューロンの位相差を矢印で示す。右を向いていれば、ニューロンは答えに票を投じている",
    forAnswer: ["答えに", "投票"],
    unit: "ニューロン",
    epoch: "エポック",
    readout: (unit, epoch, ks, conc, k, align) => `ニューロン ${unit}、エポック ${n.int(epoch)}：u、v、w の主周波数 ${ks.join("、")} · 集中度 ${list(conc)} · k = ${k} での整列度 cos(φu − φv − φw)：${n.fixed(align)}`,
    cohort: (conc, percent, align) => `このエポックの全 128 ニューロン：集中度の中央値 ${list(conc)} · u、v、w が周波数を共有するニューロンに強さの ${percent}% · 整列度の中央値 ${n.fixed(align)}`,
  },
  table: {
    caption: "図 6. a / b mod 97 の表。シード 11 の訓練用の半分を灰色で、選んだマスと答えが同じマスを色つきで示す。並びは自然な順または対数の順。マスをクリックすると選べます。",
    label: (byLog, q) => `a / b mod 97 の表（${byLog ? "行と列を対数の順に並べたもの" : "自然な順"}）。答えが ${q} のマスを強調している`,
    column: (byLog) => (byLog ? "列 b（log b の順）→" : "列 b →"),
    row: (byLog) => (byLog ? "← 行 a（log a の順）" : "← 行 a"),
    group: "行と列の並び順",
    numerator: "分子 a",
    denominator: "分母 b",
    cell: (a, b, q, hidden) => `${a} / ${b} = ${q}。シード 11 は${hidden ? "このマスを一度も見ていない" : "このマスで訓練された"}。`,
    count: (count, q) => `答えが ${q} の 96 マスのうち ${count} マスが訓練用の半分に入っている。`,
    rowZero: "行 0 には対数がないので上端に残る。この行の答えはすべて 0。",
    diagonal: (q, log) => `対数の順では、これらは一本の対角線に並ぶ：log a − log b ≡ log ${q} = ${log} (mod 96)。`,
  },
  margins: {
    caption: "図 7. 停止時点での各シードの最も弱い隠したマス。時計が答えに与える最強のライバルに対するリード、続いて他の各部分が足したり引いたりする量、そして最後に残るマージン",
    parts: "部分",
    partNames: ["時計", "バイアス", "a 部分", "b 部分", "残り"],
    label: "10 個のシードのどれでも、時計は最も弱い隠したマスに 23〜30 点のリードを与え、a 部分、b 部分、残りがそのほとんどを奪って、0.02〜2.5 のマージンだけが残る。正確な値は下の表にある",
    lead: "最強のライバルに対する答えのリード",
    margin: "マージン",
    seed: (seed) => `シード ${seed}`,
    bar: (seed, cell, answer, rival, part, value) => `シード ${seed}、マス ${cell}、答え ${answer} 対 ${rival}：${part} ${value}`,
  },
  loss: {
    caption: `図 8. 10 個のシードの隠した半分での損失をエポックに対して描いたもの。両軸とも対数目盛りで、一つのシードを前面に出している。破線は ${threshold}、下の帯はどちらかの半分に誤答があったエポックを示す`,
    label: (seed, readout) => `シード ${seed} の隠した半分での損失をエポックに対して描いたもの。他の 9 シードは灰色。${readout}`,
    heldLoss: "隠した半分での損失",
    epoch: "エポック",
    threshold,
    stop: "停止",
    wrong: "誤答",
    front: "前面のシード",
    seed: "シード",
    history: (seed, first, epochs, most, last, stop) =>
      `シード ${seed}：エポック ${n.int(first)} で初めて全問正解。その後 ${epochs} エポックで誤答があり、一度に誤ったのは最大 ${most} マス、最後の誤答はエポック ${n.int(last)}。その後 ${n.int(1000)} エポック全問正解が続き、エポック ${n.int(stop)} で停止。`,
    wrongAgain: (continued, epochs, first, last, most) =>
      `エポック ${n.int(continued)} まで続行：エポック ${n.int(first)} から ${n.int(last)} の間の ${epochs} エポックで再び誤答があり、一度に誤った隠したマスは最大 ${most} 個。`,
    allRight: (continued) => `エポック ${n.int(continued)} まで続行し、全問正解のままだった。`,
    below: (first, from, end) => `隠した半分での損失はエポック ${n.int(first)} で初めて ${threshold} を下回り、エポック ${n.int(from)} から最後まで下回り続けた。最終値は ${end}。`,
    end: (end, below, first) =>
      `隠した半分での損失の最終値は ${end} で、${threshold} を${below ? "下回っている" : "上回っている"}${first !== null ? `（初めて下回ったのはエポック ${n.int(first)}）` : ""}。`,
  },
};
