import { describe, expect, it } from 'vitest';
import { makeRng, gaussianMatrix } from '../math/random';
import {
  angles1D,
  axialAngles,
  axialFrequencies,
  bandAxis,
  dot,
  learnedFrequencies,
  ropeFrequencies,
  rotatePaper,
  rotateSplit,
} from '../math/rope';
import { causalAttention, decodeStep, EMPTY_CACHE, type Cache, type Options } from '../math/attention';
import { layoutStream, pixelPosition, windowVisitOrder, type Segment } from '../math/stream';
import { logits, rmsNormRow, sampleIndex, softmaxTemperature } from '../math/readout';
import { computeToy, bandContributions } from '../math/pipeline';

const PLAIN: Options = { scoring: 'plain', gain: 1, qkEps: 1e-5, scoreEps: 1e-5 };
const CAPRI: Options = { ...PLAIN, scoring: 'capri', gain: 1.3 };

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol);

describe('frequencies', () => {
  it('Eq. (1): d_h = 8 gives 1, 0.1, 0.01, 0.001', () => {
    const f = ropeFrequencies(8);
    [1, 0.1, 0.01, 0.001].forEach((want, m) => close(f[m], want, 1e-12));
  });

  it('Eq. (5) at α = 0 is plain RoPE', () => {
    const f = ropeFrequencies(16);
    expect(learnedFrequencies(f, new Array(8).fill(0))).toEqual(f);
  });

  it('a learned α multiplies the frequency by e^α', () => {
    const f = ropeFrequencies(8);
    const learned = learnedFrequencies(f, [1, 0, 0, 0]);
    close(learned[0], Math.E * f[0]);
    close(learned[1], f[1]);
  });

  it('Capri-Centi bands: even bands follow y, odd bands follow x, pairs share a base', () => {
    const f = axialFrequencies(8, [0, 0, 0, 0]);
    expect(f.map((x) => Number(x.toFixed(12)))).toEqual([1, 1, 0.01, 0.01]);
    expect([0, 1, 2, 3].map(bandAxis)).toEqual([0, 1, 0, 1]);
    expect(axialAngles([2, 5], f)).toEqual([2, 5, 0.02, 0.05]);
  });
});

describe('rotation', () => {
  it('the score of a rotated pair depends only on the offset t − s (paper pairing)', () => {
    const rng = makeRng(3);
    const freqs = ropeFrequencies(16);
    const [q, k] = gaussianMatrix(rng, 2, 16);
    for (const [s, t] of [[0, 5], [7, 12], [30, 35], [100, 105]]) {
      const left = dot(rotatePaper(q, angles1D(s, freqs)), rotatePaper(k, angles1D(t, freqs)));
      const right = dot(q, rotatePaper(k, angles1D(t - s, freqs)));
      close(left, right);
    }
  });

  it('the code pairing (split-half) is the paper pairing with channels relabelled', () => {
    const rng = makeRng(5);
    const bands = 4;
    const v = gaussianMatrix(rng, 1, 2 * bands)[0];
    const angles = [0.3, -1.1, 2.0, 0.05];
    const split = rotateSplit(v, angles);
    // Relabel: paper slot 2m holds split slot m, paper slot 2m+1 holds split slot m + bands.
    const relabel = (x: number[]) => {
      const out = new Array(2 * bands).fill(0);
      for (let m = 0; m < bands; m++) {
        out[2 * m] = x[m];
        out[2 * m + 1] = x[m + bands];
      }
      return out;
    };
    const paper = rotatePaper(relabel(v), angles);
    const back = relabel(split);
    paper.forEach((x, i) => close(x, back[i]));
  });

  it('axial scores are additive over the two axes: S(a,b) + S(c,d) = S(a,d) + S(c,b)', () => {
    // S(dy, dx) = F(dy) + G(dx): each band sees one axis, so no band couples dy with dx.
    const rng = makeRng(11);
    const dh = 16;
    const deltas = gaussianMatrix(rng, 1, dh / 2)[0].map((x) => 0.2 * x);
    const freqs = axialFrequencies(dh, deltas);
    const [q, k] = gaussianMatrix(rng, 2, dh);
    const S = (dy: number, dx: number) =>
      dot(rotateSplit(q, axialAngles([0, 0], freqs)), rotateSplit(k, axialAngles([dy, dx], freqs)));
    close(S(2, 3) + S(-1, 4), S(2, 4) + S(-1, 3));
    close(S(5, -2) + S(0, 7), S(5, 7) + S(0, -2));
  });

  it('the score depends on the offset only, on each axis', () => {
    const rng = makeRng(13);
    const dh = 8;
    const freqs = axialFrequencies(dh, [0.1, -0.3, 0.2, 0]);
    const [q, k] = gaussianMatrix(rng, 2, dh);
    const at = (qy: number, qx: number, ky: number, kx: number) =>
      dot(rotateSplit(q, axialAngles([qy, qx], freqs)), rotateSplit(k, axialAngles([ky, kx], freqs)));
    close(at(2, 3, 7, 9), at(0, 0, 5, 6));
    close(at(10, 0, 12, 4), at(0, 0, 2, 4));
  });
});

describe('causal attention', () => {
  const T = 9;
  const dh = 8;
  const freqs = learnedFrequencies(ropeFrequencies(dh), [0.2, -0.1, 0, 0.3]);
  const rng = makeRng(21);
  const head = {
    q: gaussianMatrix(rng, T, dh),
    k: gaussianMatrix(rng, T, dh),
    v: gaussianMatrix(rng, T, 4),
  };
  const angles = Array.from({ length: T }, (_, i) => angles1D(i, freqs));

  for (const opts of [PLAIN, CAPRI]) {
    it(`cached decoding reproduces the full causal rows (${opts.scoring})`, () => {
      const full = causalAttention(head, angles, opts);
      let cache: Cache = EMPTY_CACHE;
      for (let t = 0; t < T; t++) {
        const step = decodeStep(cache, head.q[t], head.k[t], head.v[t], angles[t], opts);
        cache = step.cache;
        step.row.out.forEach((x, c) => close(x, full.out[t][c]));
      }
      expect(cache.keys.length).toBe(T);
    });
  }

  it('identical content gives a Toeplitz raw score matrix: raw[i][j] depends on i − j', () => {
    const q = Array.from({ length: T }, () => head.q[0]);
    const k = Array.from({ length: T }, () => head.k[0]);
    const result = causalAttention({ q, k, v: head.v }, angles, PLAIN);
    for (let i = 0; i + 1 < T; i++) {
      for (let j = 0; j + 1 <= i; j++) close(result.raw[i][j], result.raw[i + 1][j + 1]);
    }
  });

  it('Capri scores: score = raw / rms(visible raw) · gain · log(i + e)', () => {
    const result = causalAttention(head, angles, CAPRI);
    const i = 6;
    const raw = result.raw[i].slice(0, i + 1);
    const rms = Math.sqrt(raw.reduce((a, r) => a + r * r, 0) / (i + 1) + CAPRI.scoreEps);
    raw.forEach((r, j) => close(result.scores[i][j], (r / rms) * CAPRI.gain * Math.log(i + Math.E), 1e-9));
  });

  it('weights are a distribution over visible rows only', () => {
    const result = causalAttention(head, angles, PLAIN);
    for (let i = 0; i < T; i++) {
      close(result.weights[i].slice(0, i + 1).reduce((a, b) => a + b, 0), 1, 1e-12);
    }
  });
});

describe('typed stream positions (README "One typed stream")', () => {
  const segments: Segment[] = [
    { kind: 'text', tokens: 99 },
    { kind: 'image', gridRows: 2, gridCols: 3 },
  ];

  it('IMAGE at row 99 gives origin 100; checkerboard windows land on the documented points', () => {
    const rows = layoutStream(segments, 'checkerboard');
    expect(rows[99].kind).toBe('imageBegin');
    expect(rows[99].pos).toEqual([99, 99]);
    const windows = rows.filter((r) => r.kind === 'window').map((r) => r.pos);
    expect(windows).toEqual([
      [100, 100],
      [100, 102],
      [101, 101],
      [100, 101],
      [101, 100],
      [101, 102],
    ]);
  });

  it('END_IMAGE takes row 106 on the diagonal; a following IMAGE at row 107 makes its first summary (108, 108)', () => {
    const rows = layoutStream(
      [...segments, { kind: 'image', gridRows: 1, gridCols: 1 }],
      'checkerboard',
    );
    expect(rows[106].kind).toBe('imageEnd');
    expect(rows[106].pos).toEqual([106, 106]);
    expect(rows[107].kind).toBe('imageBegin');
    expect(rows[107].pos).toEqual([107, 107]);
    expect(rows[108].pos).toEqual([108, 108]);
  });

  it('a window is entered after the rows before it: entry length 100 + visit order', () => {
    const rows = layoutStream(segments, 'raster').filter((r) => r.kind === 'window');
    expect(rows.map((r) => r.entryLength)).toEqual([100, 101, 102, 103, 104, 105]);
    // Raster visit 3 is cell (1, 0), entered with 103 rows already in the prefix.
    expect(pixelPosition(rows[3].entryLength!, 2, 1)).toEqual([105, 104]);
  });

  it('checkerboard reads even cells first, then odd, each in raster order', () => {
    expect(windowVisitOrder(2, 3, 'checkerboard')).toEqual([
      [0, 0],
      [0, 2],
      [1, 1],
      [0, 1],
      [1, 0],
      [1, 2],
    ]);
  });
});

describe('readout', () => {
  it('RMSNorm gives a row with mean square 1', () => {
    const row = rmsNormRow([3, -4, 0, 1]);
    close(row.reduce((a, x) => a + x * x, 0) / row.length, 1, 1e-4);
  });

  it('a logit is the dot product with the normalized row, so scaling a table row changes nothing', () => {
    const h = [0.5, -1.0, 2.0];
    const table = [
      [1, 2, 3],
      [3, 6, 9],
    ];
    const [a, b] = logits(h, table);
    // Exact up to the ε inside the square root of RMSNorm, which is what the tolerance covers.
    close(a, b, 1e-4);
  });

  it('softmax with a small temperature concentrates on the largest logit', () => {
    const p = softmaxTemperature([1, 2, 0.5], 0.01);
    expect(p[1]).toBeGreaterThan(0.99);
  });

  it('sampleIndex maps u to the cumulative distribution', () => {
    const probs = [0.2, 0.3, 0.5];
    expect(sampleIndex(probs, 0.1)).toBe(0);
    expect(sampleIndex(probs, 0.4)).toBe(1);
    expect(sampleIndex(probs, 0.99)).toBe(2);
  });
});

describe('pipeline', () => {
  it('per-band contributions add up to the raw score', async () => {

    const dh = 16;
    const computed = computeToy(6, dh, new Array(32).fill(0.1), 7, false, 'capri');
    for (let i = 0; i < 6; i++) {
      for (let j = 0; j <= i; j++) {
        const parts = bandContributions(computed.result, i, j);
        close(parts.reduce((a, b) => a + b, 0), computed.result.raw[i][j], 1e-9);
      }
    }
  });
});

describe('the diagonal of the typed stream (text rows)', () => {
  it('text rows (k, k) turn every band by k times its axial frequency, so bands of one pair agree', async () => {

    const dh = 8;
    const axial = axialFrequencies(dh, [0, 0, 0, 0]);
    // The paper's 1D grid for d_h = 8 is 1, 0.1, 0.01, 0.001. The typed stream's diagonal uses the
    // axial grid instead: each frequency appears on both axes, so 1, 1, 0.01, 0.01.
    expect(axial.map((x) => Number(x.toFixed(9)))).toEqual([1, 1, 0.01, 0.01]);
    expect(ropeFrequencies(dh).map((x) => Number(x.toFixed(9)))).toEqual([1, 0.1, 0.01, 0.001]);
    const k = 9;
    const angles = axialAngles([k, k], axial);
    angles.forEach((a, j) => close(a, k * axial[j]));
  });
});
