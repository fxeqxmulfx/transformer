//! The kernels of Capri-Milli v2 on `(a / b + c) mod 97`, each one kernite proves safe: every thread
//! writes only its own element of each output, reads nothing that the kernel writes, and stays
//! inside the memory it is lent. A kernel runs a thread for each element of its output and works it
//! out with loops of its own; the model is small enough that repeated reads cost little. Every
//! product, sum and division is in FP32.
//!
//! `norm_rows`, `mm_nn`, `mm_nt`, `mm_tn`, `silu`, `silu_back`, `residual`, `norm_back`, `add`,
//! `xent`, `score`, `adamw` and the helpers below them are copied from
//! `experiments/capri_micro_v2/src/gpu.rs`. A tensor of heads is stored row after row, each row its
//! heads one after another, `x[(r · heads + h) · width + i]`; the kernels that work on heads take
//! their channel `i` along x and the pair `r · heads + h` along y. A head of `width = 2 · bands`
//! channels turns channel `j` with channel `j + bands` (split-half LeRoPE). The attention weights
//! of sequence `s` are `p[((s · heads + h) · positions + t) · positions + u]`, query `t`, key `u`.

#[kernite_macros::kernels]
pub mod kernels {
    /// `y[r][c] = x[r][c] / √(mean of x[r]² + eps)`: an RMSNorm of each of `rows` rows of `cols`.
    pub extern "ptx-kernel" fn norm_rows(x: *const f32, y: *mut f32, rows: u32, cols: u32, eps: f32) {
        let (c, r, base, k, e): (u32, u32, u32, u32, u32);
        global_x(c);
        global_y(r);
        let past: pred;
        setp.ge.u32(past, c, cols);
        if past {
            ret();
        }
        setp.ge.u32(past, r, rows);
        if past {
            ret();
        }
        mul.lo.u32(base, r, cols);
        let (v, sum, n): (f32, f32, f32);
        let at: u64;
        mov.f32(sum, 0.0);
        mov.u32(k, 0);
        label(squares);
        setp.ge.u32(past, k, cols);
        if past {
            bra(summed);
        }
        add.u32(e, base, k);
        mad.wide.u32(at, e, 4, x);
        ld.global.f32(v, [at]);
        fma.rn.f32(sum, v, v, sum);
        add.u32(k, k, 1);
        bra(squares);
        label(summed);
        cvt.rn.f32.u32(n, cols);
        div.rn.f32(sum, sum, n);
        add.rn.f32(sum, sum, eps);
        sqrt.rn.f32(sum, sum);
        mad.lo.u32(e, r, cols, c);
        mad.wide.u32(at, e, 4, x);
        ld.global.f32(v, [at]);
        div.rn.f32(v, v, sum);
        mad.wide.u32(at, e, 4, y);
        st.global.f32([at], v);
    }

    /// `c[r][j] = Σ_k a[r][k] b[k][j]`: `a` is `rows × inner`, `b` is `inner × cols`.
    pub extern "ptx-kernel" fn mm_nn(a: *const f32, b: *const f32, c: *mut f32, rows: u32, inner: u32, cols: u32) {
        let (j, r, base, k, e): (u32, u32, u32, u32, u32);
        global_x(j);
        global_y(r);
        let past: pred;
        setp.ge.u32(past, j, cols);
        if past {
            ret();
        }
        setp.ge.u32(past, r, rows);
        if past {
            ret();
        }
        mul.lo.u32(base, r, inner);
        let (sum, av, bv): (f32, f32, f32);
        let at: u64;
        mov.f32(sum, 0.0);
        mov.u32(k, 0);
        label(top);
        setp.ge.u32(past, k, inner);
        if past {
            bra(done);
        }
        add.u32(e, base, k);
        mad.wide.u32(at, e, 4, a);
        ld.global.f32(av, [at]);
        mad.lo.u32(e, k, cols, j);
        mad.wide.u32(at, e, 4, b);
        ld.global.f32(bv, [at]);
        fma.rn.f32(sum, av, bv, sum);
        add.u32(k, k, 1);
        bra(top);
        label(done);
        mad.lo.u32(e, r, cols, j);
        mad.wide.u32(at, e, 4, c);
        st.global.f32([at], sum);
    }

    /// `c[r][j] = Σ_k a[r][k] b[j][k]`: `a` is `rows × inner`, `b` is `cols × inner`.
    pub extern "ptx-kernel" fn mm_nt(a: *const f32, b: *const f32, c: *mut f32, rows: u32, inner: u32, cols: u32) {
        let (j, r, base, other, k, e): (u32, u32, u32, u32, u32, u32);
        global_x(j);
        global_y(r);
        let past: pred;
        setp.ge.u32(past, j, cols);
        if past {
            ret();
        }
        setp.ge.u32(past, r, rows);
        if past {
            ret();
        }
        mul.lo.u32(base, r, inner);
        mul.lo.u32(other, j, inner);
        let (sum, av, bv): (f32, f32, f32);
        let at: u64;
        mov.f32(sum, 0.0);
        mov.u32(k, 0);
        label(top);
        setp.ge.u32(past, k, inner);
        if past {
            bra(done);
        }
        add.u32(e, base, k);
        mad.wide.u32(at, e, 4, a);
        ld.global.f32(av, [at]);
        add.u32(e, other, k);
        mad.wide.u32(at, e, 4, b);
        ld.global.f32(bv, [at]);
        fma.rn.f32(sum, av, bv, sum);
        add.u32(k, k, 1);
        bra(top);
        label(done);
        mad.lo.u32(e, r, cols, j);
        mad.wide.u32(at, e, 4, c);
        st.global.f32([at], sum);
    }

    /// `c[r][j] = Σ_k a[k][r] b[k][j]`: `a` is `inner × rows`, `b` is `inner × cols`. A weight's
    /// gradient, summed over the `inner` rows of a batch.
    pub extern "ptx-kernel" fn mm_tn(a: *const f32, b: *const f32, c: *mut f32, rows: u32, inner: u32, cols: u32) {
        let (j, r, k, e): (u32, u32, u32, u32);
        global_x(j);
        global_y(r);
        let past: pred;
        setp.ge.u32(past, j, cols);
        if past {
            ret();
        }
        setp.ge.u32(past, r, rows);
        if past {
            ret();
        }
        let (sum, av, bv): (f32, f32, f32);
        let at: u64;
        mov.f32(sum, 0.0);
        mov.u32(k, 0);
        label(top);
        setp.ge.u32(past, k, inner);
        if past {
            bra(done);
        }
        mad.lo.u32(e, k, rows, r);
        mad.wide.u32(at, e, 4, a);
        ld.global.f32(av, [at]);
        mad.lo.u32(e, k, cols, j);
        mad.wide.u32(at, e, 4, b);
        ld.global.f32(bv, [at]);
        fma.rn.f32(sum, av, bv, sum);
        add.u32(k, k, 1);
        bra(top);
        label(done);
        mad.lo.u32(e, r, cols, j);
        mad.wide.u32(at, e, 4, c);
        st.global.f32([at], sum);
    }

    /// `y[i] = silu(x[i]) = x[i] σ(x[i])` for each `i < n`.
    pub extern "ptx-kernel" fn silu(x: *const f32, y: *mut f32, n: u32) {
        let i: u32;
        global_x(i);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let at: u64;
        mad.wide.u32(at, i, 4, x);
        let (v, s): (f32, f32);
        ld.global.f32(v, [at]);
        sigmoid(s, v);
        mul.rn.f32(v, v, s);
        mad.wide.u32(at, i, 4, y);
        st.global.f32([at], v);
    }

    /// `dx[i] = dy[i] silu'(x[i])`, `silu'(x) = σ(x) (1 + x (1 − σ(x)))`, for each `i < n`.
    pub extern "ptx-kernel" fn silu_back(x: *const f32, dy: *const f32, dx: *mut f32, n: u32) {
        let i: u32;
        global_x(i);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let at: u64;
        mad.wide.u32(at, i, 4, x);
        let (v, s, d, g): (f32, f32, f32, f32);
        ld.global.f32(v, [at]);
        sigmoid(s, v);
        mul.rn.f32(d, v, s);
        sub.rn.f32(v, 1.0, s);
        fma.rn.f32(d, d, v, s);
        mad.wide.u32(at, i, 4, dy);
        ld.global.f32(g, [at]);
        mul.rn.f32(d, d, g);
        mad.wide.u32(at, i, 4, dx);
        st.global.f32([at], d);
    }

    /// `y[r][c] = x[r][c] + gain · w[r][c] / √(mean of w[r]² + eps)`: a block's normalized write,
    /// scaled, added to the skip.
    pub extern "ptx-kernel" fn residual(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        rows: u32,
        cols: u32,
        gain: f32,
        eps: f32,
    ) {
        let (c, r, base, k, e): (u32, u32, u32, u32, u32);
        global_x(c);
        global_y(r);
        let past: pred;
        setp.ge.u32(past, c, cols);
        if past {
            ret();
        }
        setp.ge.u32(past, r, rows);
        if past {
            ret();
        }
        mul.lo.u32(base, r, cols);
        let (v, sum, n, s): (f32, f32, f32, f32);
        let at: u64;
        mov.f32(sum, 0.0);
        mov.u32(k, 0);
        label(squares);
        setp.ge.u32(past, k, cols);
        if past {
            bra(summed);
        }
        add.u32(e, base, k);
        mad.wide.u32(at, e, 4, w);
        ld.global.f32(v, [at]);
        fma.rn.f32(sum, v, v, sum);
        add.u32(k, k, 1);
        bra(squares);
        label(summed);
        cvt.rn.f32.u32(n, cols);
        div.rn.f32(sum, sum, n);
        add.rn.f32(sum, sum, eps);
        sqrt.rn.f32(sum, sum);
        mad.lo.u32(e, r, cols, c);
        mad.wide.u32(at, e, 4, w);
        ld.global.f32(v, [at]);
        div.rn.f32(v, v, sum);
        mad.wide.u32(at, e, 4, x);
        ld.global.f32(s, [at]);
        fma.rn.f32(s, gain, v, s);
        mad.wide.u32(at, e, 4, y);
        st.global.f32([at], s);
    }

    /// The gradient of `scale · RMSNorm(x)` of each row: with `s = √(mean of x[r]² + eps)` and
    /// `u = scale · dy[r]`, `dx[r][c] = (u[c] − x[r][c] mean(u · x[r]) / s²) / s`.
    pub extern "ptx-kernel" fn norm_back(
        x: *const f32,
        dy: *const f32,
        dx: *mut f32,
        rows: u32,
        cols: u32,
        scale: f32,
        eps: f32,
    ) {
        let (c, r, base, k, e): (u32, u32, u32, u32, u32);
        global_x(c);
        global_y(r);
        let past: pred;
        setp.ge.u32(past, c, cols);
        if past {
            ret();
        }
        setp.ge.u32(past, r, rows);
        if past {
            ret();
        }
        mul.lo.u32(base, r, cols);
        let (v, g, squares, cross, n): (f32, f32, f32, f32, f32);
        let at: u64;
        mov.f32(squares, 0.0);
        mov.f32(cross, 0.0);
        mov.u32(k, 0);
        label(top);
        setp.ge.u32(past, k, cols);
        if past {
            bra(done);
        }
        add.u32(e, base, k);
        mad.wide.u32(at, e, 4, x);
        ld.global.f32(v, [at]);
        mad.wide.u32(at, e, 4, dy);
        ld.global.f32(g, [at]);
        fma.rn.f32(squares, v, v, squares);
        fma.rn.f32(cross, v, g, cross);
        add.u32(k, k, 1);
        bra(top);
        label(done);
        cvt.rn.f32.u32(n, cols);
        div.rn.f32(squares, squares, n);
        add.rn.f32(squares, squares, eps);
        div.rn.f32(cross, cross, n);
        div.rn.f32(cross, cross, squares);
        sqrt.rn.f32(squares, squares);
        mad.lo.u32(e, r, cols, c);
        mad.wide.u32(at, e, 4, x);
        ld.global.f32(v, [at]);
        mad.wide.u32(at, e, 4, dy);
        ld.global.f32(g, [at]);
        neg.f32(v, v);
        fma.rn.f32(g, v, cross, g);
        mul.rn.f32(g, g, scale);
        div.rn.f32(g, g, squares);
        mad.wide.u32(at, e, 4, dx);
        st.global.f32([at], g);
    }

    /// `z[i] = x[i] + y[i]` for each `i < n`.
    pub extern "ptx-kernel" fn add(x: *const f32, y: *const f32, z: *mut f32, n: u32) {
        let i: u32;
        global_x(i);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let at: u64;
        let (u, v): (f32, f32);
        mad.wide.u32(at, i, 4, x);
        ld.global.f32(u, [at]);
        mad.wide.u32(at, i, 4, y);
        ld.global.f32(v, [at]);
        add.rn.f32(u, u, v);
        mad.wide.u32(at, i, 4, z);
        st.global.f32([at], u);
    }

    /// `d[r][q] = scale · ∂(cross-entropy of row r)/∂z[r][q]`: the share `p_q` of class `q`, and at
    /// the target minus the shares of the other classes, which keeps its digits once `p_t` rounds
    /// to 1.
    pub extern "ptx-kernel" fn xent(
        logits: *const f32,
        labels: *const u32,
        d: *mut f32,
        rows: u32,
        classes: u32,
        scale: f32,
    ) {
        let (q, r, t, base, k, e): (u32, u32, u32, u32, u32, u32);
        global_x(q);
        global_y(r);
        let past: pred;
        setp.ge.u32(past, q, classes);
        if past {
            ret();
        }
        setp.ge.u32(past, r, rows);
        if past {
            ret();
        }
        let at: u64;
        mad.wide.u32(at, r, 4, labels);
        ld.global.u32(t, [at]);
        mul.lo.u32(base, r, classes);
        let (top, z, sum, others, own): (f32, f32, f32, f32, f32);
        mad.wide.u32(at, base, 4, logits);
        ld.global.f32(top, [at]);
        mov.u32(k, 1);
        label(highest);
        setp.ge.u32(past, k, classes);
        if past {
            bra(found);
        }
        add.u32(e, base, k);
        mad.wide.u32(at, e, 4, logits);
        ld.global.f32(z, [at]);
        max.f32(top, top, z);
        add.u32(k, k, 1);
        bra(highest);
        label(found);
        mov.f32(sum, 0.0);
        mov.f32(others, 0.0);
        let other: pred;
        mov.u32(k, 0);
        label(weights);
        setp.ge.u32(past, k, classes);
        if past {
            bra(weighed);
        }
        add.u32(e, base, k);
        mad.wide.u32(at, e, 4, logits);
        ld.global.f32(z, [at]);
        exp_below(z, top);
        add.rn.f32(sum, sum, z);
        setp.ne.u32(other, k, t);
        if other {
            add.rn.f32(others, others, z);
        }
        add.u32(k, k, 1);
        bra(weights);
        label(weighed);
        add.u32(e, base, q);
        mad.wide.u32(at, e, 4, logits);
        ld.global.f32(own, [at]);
        exp_below(own, top);
        setp.eq.u32(other, q, t);
        if other {
            neg.f32(own, others);
        }
        div.rn.f32(own, own, sum);
        mul.rn.f32(own, own, scale);
        mad.wide.u32(at, e, 4, d);
        st.global.f32([at], own);
    }

    /// The cross-entropy of each of `rows` rows, and 1 where its first highest logit is its
    /// target, else 0.
    pub extern "ptx-kernel" fn score(
        logits: *const f32,
        labels: *const u32,
        losses: *mut f32,
        hits: *mut u32,
        rows: u32,
        classes: u32,
    ) {
        let (r, t, base, k, e, best): (u32, u32, u32, u32, u32, u32);
        global_x(r);
        let past: pred;
        setp.ge.u32(past, r, rows);
        if past {
            ret();
        }
        let at: u64;
        mad.wide.u32(at, r, 4, labels);
        ld.global.u32(t, [at]);
        setp.ge.u32(past, t, classes);
        if past {
            ret();
        }
        mul.lo.u32(base, r, classes);
        let (top, z, sum, target): (f32, f32, f32, f32);
        mad.wide.u32(at, base, 4, logits);
        ld.global.f32(top, [at]);
        mov.u32(best, 0);
        let higher: pred;
        mov.u32(k, 1);
        label(highest);
        setp.ge.u32(past, k, classes);
        if past {
            bra(found);
        }
        add.u32(e, base, k);
        mad.wide.u32(at, e, 4, logits);
        ld.global.f32(z, [at]);
        setp.gt.f32(higher, z, top);
        selp.b32(best, k, best, higher);
        max.f32(top, top, z);
        add.u32(k, k, 1);
        bra(highest);
        label(found);
        mov.f32(sum, 0.0);
        mov.u32(k, 0);
        label(weights);
        setp.ge.u32(past, k, classes);
        if past {
            bra(weighed);
        }
        add.u32(e, base, k);
        mad.wide.u32(at, e, 4, logits);
        ld.global.f32(z, [at]);
        exp_below(z, top);
        add.rn.f32(sum, sum, z);
        add.u32(k, k, 1);
        bra(weights);
        label(weighed);
        add.u32(e, base, t);
        mad.wide.u32(at, e, 4, logits);
        ld.global.f32(target, [at]);
        lg2.approx.f32(sum, sum);
        mul.rn.f32(sum, sum, 0.6931471805599453);
        sub.rn.f32(z, top, target);
        add.rn.f32(z, z, sum);
        mad.wide.u32(at, r, 4, losses);
        st.global.f32([at], z);
        let hit: u32;
        setp.eq.u32(higher, best, t);
        selp.u32(hit, 1, 0, higher);
        mad.wide.u32(at, r, 4, hits);
        st.global.u32([at], hit);
    }

    /// One AdamW update of each of `n` weights, as the original trainer makes it:
    /// `p ← p · shrink − speed · m / (√v / root + epsilon)`, with `m` and `v` the moving averages
    /// of the gradient and its square, `speed` the rate over the first moment's bias correction,
    /// `shrink = 1 − rate · decay` and `root` the square root of the second's.
    pub extern "ptx-kernel" fn adamw(
        params: *mut f32,
        moments: *mut f32,
        variances: *mut f32,
        grad: *const f32,
        n: u32,
        speed: f32,
        shrink: f32,
        root: f32,
        first_mix: f32,
        beta2: f32,
        second_mix: f32,
        epsilon: f32,
    ) {
        let i: u32;
        global_x(i);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let (at_p, at_m, at_v, at_g): (u64, u64, u64, u64);
        mad.wide.u32(at_p, i, 4, params);
        mad.wide.u32(at_m, i, 4, moments);
        mad.wide.u32(at_v, i, 4, variances);
        mad.wide.u32(at_g, i, 4, grad);
        let (p, m, v, g, z): (f32, f32, f32, f32, f32);
        ld.global.f32(p, [at_p]);
        ld.global.f32(m, [at_m]);
        ld.global.f32(v, [at_v]);
        ld.global.f32(g, [at_g]);
        sub.rn.f32(z, g, m);
        fma.rn.f32(m, first_mix, z, m);
        mul.rn.f32(z, g, g);
        mul.rn.f32(v, v, beta2);
        fma.rn.f32(v, second_mix, z, v);
        st.global.f32([at_m], m);
        st.global.f32([at_v], v);
        sqrt.rn.f32(z, v);
        div.rn.f32(z, z, root);
        add.rn.f32(z, z, epsilon);
        mul.rn.f32(m, m, speed);
        div.rn.f32(m, m, z);
        mul.rn.f32(p, p, shrink);
        sub.rn.f32(p, p, m);
        st.global.f32([at_p], p);
    }

    /// `x[r][c] = table[tokens[r]][c]`: the normalized row of each of `rows` tokens.
    pub extern "ptx-kernel" fn embed(
        tokens: *const u32,
        table: *const f32,
        x: *mut f32,
        rows: u32,
        vocab: u32,
        cols: u32,
    ) {
        let (c, r, q, e): (u32, u32, u32, u32);
        global_x(c);
        global_y(r);
        let past: pred;
        setp.ge.u32(past, c, cols);
        if past {
            ret();
        }
        setp.ge.u32(past, r, rows);
        if past {
            ret();
        }
        let at: u64;
        mad.wide.u32(at, r, 4, tokens);
        ld.global.u32(q, [at]);
        setp.ge.u32(past, q, vocab);
        if past {
            ret();
        }
        let v: f32;
        mad.lo.u32(e, q, cols, c);
        mad.wide.u32(at, e, 4, table);
        ld.global.f32(v, [at]);
        mad.lo.u32(e, r, cols, c);
        mad.wide.u32(at, e, 4, x);
        st.global.f32([at], v);
    }

    /// The gradient of the normalized table: `classes[q][c]`, the readout's part, plus `dx[r][c]`
    /// of each of the `rows` positions whose token is `q`.
    pub extern "ptx-kernel" fn embed_grad(
        tokens: *const u32,
        dx: *const f32,
        classes: *const f32,
        d: *mut f32,
        rows: u32,
        vocab: u32,
        cols: u32,
    ) {
        let (c, q, r, t, e): (u32, u32, u32, u32, u32);
        global_x(c);
        global_y(q);
        let past: pred;
        setp.ge.u32(past, c, cols);
        if past {
            ret();
        }
        setp.ge.u32(past, q, vocab);
        if past {
            ret();
        }
        let (sum, v): (f32, f32);
        let at: u64;
        mad.lo.u32(e, q, cols, c);
        mad.wide.u32(at, e, 4, classes);
        ld.global.f32(sum, [at]);
        let hit: pred;
        mov.u32(r, 0);
        label(top);
        setp.ge.u32(past, r, rows);
        if past {
            bra(done);
        }
        mad.wide.u32(at, r, 4, tokens);
        ld.global.u32(t, [at]);
        mad.lo.u32(e, r, cols, c);
        mad.wide.u32(at, e, 4, dx);
        setp.eq.u32(hit, t, q);
        if hit {
            ld.global.f32(v, [at]);
            add.rn.f32(sum, sum, v);
        }
        add.u32(r, r, 1);
        bra(top);
        label(done);
        mad.lo.u32(e, q, cols, c);
        mad.wide.u32(at, e, 4, d);
        st.global.f32([at], sum);
    }

    /// The angle of band `j` at position `t`, `θ = t · (base[j] · e^offsets[j])`, its cosine and
    /// its sine, each at `[t · bands + j]`. `cos.approx` and `sin.approx` are within `2^−20.5`
    /// over `|θ| < 100π`.
    pub extern "ptx-kernel" fn angles(
        offsets: *const f32,
        base: *const f32,
        theta: *mut f32,
        cosines: *mut f32,
        sines: *mut f32,
        positions: u32,
        bands: u32,
    ) {
        let (j, t, e): (u32, u32, u32);
        global_x(j);
        global_y(t);
        let past: pred;
        setp.ge.u32(past, j, bands);
        if past {
            ret();
        }
        setp.ge.u32(past, t, positions);
        if past {
            ret();
        }
        let (o, b, a, v): (f32, f32, f32, f32);
        let at: u64;
        mad.wide.u32(at, j, 4, offsets);
        ld.global.f32(o, [at]);
        mad.wide.u32(at, j, 4, base);
        ld.global.f32(b, [at]);
        mul.rn.f32(o, o, 1.4426950408889634);
        ex2.approx.f32(o, o);
        mul.rn.f32(b, b, o);
        cvt.rn.f32.u32(a, t);
        mul.rn.f32(a, a, b);
        mad.lo.u32(e, t, bands, j);
        mad.wide.u32(at, e, 4, theta);
        st.global.f32([at], a);
        cos.approx.f32(v, a);
        mad.wide.u32(at, e, 4, cosines);
        st.global.f32([at], v);
        sin.approx.f32(v, a);
        mad.wide.u32(at, e, 4, sines);
        st.global.f32([at], v);
    }

    /// Split-half LeRoPE of each head: with `θ` of band `j` at the position `t` of row `rh / heads`,
    /// channel `j < bands` becomes `x_j cos θ − x_{j+bands} sin θ` and channel `j + bands` becomes
    /// `x_{j+bands} cos θ + x_j sin θ`. The partner of channel `i` is `(i + bands) mod width`.
    pub extern "ptx-kernel" fn turn(
        x: *const f32,
        cosines: *const f32,
        sines: *const f32,
        y: *mut f32,
        pairs: u32,
        positions: u32,
        heads: u32,
        bands: u32,
    ) {
        let (i, rh, width, t, j, own, other, e): (u32, u32, u32, u32, u32, u32, u32, u32);
        global_x(i);
        global_y(rh);
        add.u32(width, bands, bands);
        let past: pred;
        setp.ge.u32(past, i, width);
        if past {
            ret();
        }
        setp.ge.u32(past, rh, pairs);
        if past {
            ret();
        }
        div.u32(t, rh, heads);
        rem.u32(t, t, positions);
        setp.ge.u32(past, t, positions);
        if past {
            ret();
        }
        rem.u32(j, i, bands);
        setp.ge.u32(past, j, bands);
        if past {
            ret();
        }
        add.u32(other, i, bands);
        rem.u32(other, other, width);
        setp.ge.u32(past, other, width);
        if past {
            ret();
        }
        mad.lo.u32(other, rh, width, other);
        mad.lo.u32(own, rh, width, i);
        mad.lo.u32(e, t, bands, j);
        let (c, s, a, b, v): (f32, f32, f32, f32, f32);
        let at: u64;
        mad.wide.u32(at, e, 4, cosines);
        ld.global.f32(c, [at]);
        mad.wide.u32(at, e, 4, sines);
        ld.global.f32(s, [at]);
        mad.wide.u32(at, own, 4, x);
        ld.global.f32(a, [at]);
        mad.wide.u32(at, other, 4, x);
        ld.global.f32(b, [at]);
        let side: pred;
        setp.lt.u32(side, i, bands);
        if side {
            neg.f32(b, b);
        }
        mul.rn.f32(v, a, c);
        fma.rn.f32(v, b, s, v);
        mad.wide.u32(at, own, 4, y);
        st.global.f32([at], v);
    }

    /// The gradient of `turn`, a turn by `−θ`: channel `j < bands` gets
    /// `dy_j cos θ + dy_{j+bands} sin θ`, channel `j + bands` gets `dy_{j+bands} cos θ − dy_j sin θ`.
    pub extern "ptx-kernel" fn turn_back(
        dy: *const f32,
        cosines: *const f32,
        sines: *const f32,
        dx: *mut f32,
        pairs: u32,
        positions: u32,
        heads: u32,
        bands: u32,
    ) {
        let (i, rh, width, t, j, own, other, e): (u32, u32, u32, u32, u32, u32, u32, u32);
        global_x(i);
        global_y(rh);
        add.u32(width, bands, bands);
        let past: pred;
        setp.ge.u32(past, i, width);
        if past {
            ret();
        }
        setp.ge.u32(past, rh, pairs);
        if past {
            ret();
        }
        div.u32(t, rh, heads);
        rem.u32(t, t, positions);
        setp.ge.u32(past, t, positions);
        if past {
            ret();
        }
        rem.u32(j, i, bands);
        setp.ge.u32(past, j, bands);
        if past {
            ret();
        }
        add.u32(other, i, bands);
        rem.u32(other, other, width);
        setp.ge.u32(past, other, width);
        if past {
            ret();
        }
        mad.lo.u32(other, rh, width, other);
        mad.lo.u32(own, rh, width, i);
        mad.lo.u32(e, t, bands, j);
        let (c, s, a, b, v): (f32, f32, f32, f32, f32);
        let at: u64;
        mad.wide.u32(at, e, 4, cosines);
        ld.global.f32(c, [at]);
        mad.wide.u32(at, e, 4, sines);
        ld.global.f32(s, [at]);
        mad.wide.u32(at, own, 4, dy);
        ld.global.f32(a, [at]);
        mad.wide.u32(at, other, 4, dy);
        ld.global.f32(b, [at]);
        let side: pred;
        setp.ge.u32(side, i, bands);
        if side {
            neg.f32(b, b);
        }
        mul.rn.f32(v, a, c);
        fma.rn.f32(v, b, s, v);
        mad.wide.u32(at, own, 4, dx);
        st.global.f32([at], v);
    }

    /// `y = x · (gains[h] · ssmax[t])` on head `h` of the row at position `t`, `rh = r · heads + h`:
    /// SSMax's scale of a query, its learned gain times `ln(t + e)/√width`.
    pub extern "ptx-kernel" fn scale_heads(
        x: *const f32,
        gains: *const f32,
        ssmax: *const f32,
        y: *mut f32,
        pairs: u32,
        positions: u32,
        heads: u32,
        width: u32,
    ) {
        let (i, rh, h, t, e): (u32, u32, u32, u32, u32);
        global_x(i);
        global_y(rh);
        let past: pred;
        setp.ge.u32(past, i, width);
        if past {
            ret();
        }
        setp.ge.u32(past, rh, pairs);
        if past {
            ret();
        }
        rem.u32(h, rh, heads);
        setp.ge.u32(past, h, heads);
        if past {
            ret();
        }
        div.u32(t, rh, heads);
        rem.u32(t, t, positions);
        setp.ge.u32(past, t, positions);
        if past {
            ret();
        }
        let (g, m, v): (f32, f32, f32);
        let at: u64;
        mad.wide.u32(at, h, 4, gains);
        ld.global.f32(g, [at]);
        mad.wide.u32(at, t, 4, ssmax);
        ld.global.f32(m, [at]);
        mul.rn.f32(g, g, m);
        mad.lo.u32(e, rh, width, i);
        mad.wide.u32(at, e, 4, x);
        ld.global.f32(v, [at]);
        mul.rn.f32(v, v, g);
        mad.wide.u32(at, e, 4, y);
        st.global.f32([at], v);
    }

    /// `terms[rh] = ssmax[t] · Σ_i dy[rh][i] x[rh][i]`: the share of pair `rh = r · heads + h`, at
    /// position `t`, in the gradient of the SSMax gain of head `h`, with `x` the turned queries
    /// before the scale and `dy` the gradient of the scaled ones. `column_sums` adds the shares.
    pub extern "ptx-kernel" fn gain_terms(
        dy: *const f32,
        x: *const f32,
        ssmax: *const f32,
        terms: *mut f32,
        pairs: u32,
        positions: u32,
        heads: u32,
        width: u32,
    ) {
        let (rh, t, i, e): (u32, u32, u32, u32);
        global_x(rh);
        let past: pred;
        setp.ge.u32(past, rh, pairs);
        if past {
            ret();
        }
        div.u32(t, rh, heads);
        rem.u32(t, t, positions);
        setp.ge.u32(past, t, positions);
        if past {
            ret();
        }
        let (inner, m, a, b): (f32, f32, f32, f32);
        let at: u64;
        mov.f32(inner, 0.0);
        mov.u32(i, 0);
        label(channels);
        setp.ge.u32(past, i, width);
        if past {
            bra(summed);
        }
        mad.lo.u32(e, rh, width, i);
        mad.wide.u32(at, e, 4, dy);
        ld.global.f32(a, [at]);
        mad.wide.u32(at, e, 4, x);
        ld.global.f32(b, [at]);
        fma.rn.f32(inner, a, b, inner);
        add.u32(i, i, 1);
        bra(channels);
        label(summed);
        mad.wide.u32(at, t, 4, ssmax);
        ld.global.f32(m, [at]);
        mul.rn.f32(inner, inner, m);
        mad.wide.u32(at, rh, 4, terms);
        st.global.f32([at], inner);
    }

    /// `terms[rh][j] = θ (dy_{j+bands} y_j − dy_j y_{j+bands})`: the share of pair `rh` in the
    /// gradient of the LeRoPE offset of band `j` through one turned tensor `y` with gradient `dy`,
    /// since `dθ/d offset = θ`. `column_sums` adds the shares.
    pub extern "ptx-kernel" fn offset_terms(
        dy: *const f32,
        y: *const f32,
        theta: *const f32,
        terms: *mut f32,
        pairs: u32,
        positions: u32,
        heads: u32,
        bands: u32,
    ) {
        let (j, rh, width, t, e, ea, eb): (u32, u32, u32, u32, u32, u32, u32);
        global_x(j);
        global_y(rh);
        add.u32(width, bands, bands);
        let past: pred;
        setp.ge.u32(past, j, bands);
        if past {
            ret();
        }
        setp.ge.u32(past, rh, pairs);
        if past {
            ret();
        }
        div.u32(t, rh, heads);
        rem.u32(t, t, positions);
        setp.ge.u32(past, t, positions);
        if past {
            ret();
        }
        let (th, ya, yb, da, db, v): (f32, f32, f32, f32, f32, f32);
        let at: u64;
        mad.lo.u32(e, t, bands, j);
        mad.wide.u32(at, e, 4, theta);
        ld.global.f32(th, [at]);
        mad.lo.u32(ea, rh, width, j);
        add.u32(eb, ea, bands);
        mad.wide.u32(at, ea, 4, y);
        ld.global.f32(ya, [at]);
        mad.wide.u32(at, eb, 4, y);
        ld.global.f32(yb, [at]);
        mad.wide.u32(at, ea, 4, dy);
        ld.global.f32(da, [at]);
        mad.wide.u32(at, eb, 4, dy);
        ld.global.f32(db, [at]);
        mul.rn.f32(v, db, ya);
        neg.f32(da, da);
        fma.rn.f32(v, da, yb, v);
        mul.rn.f32(v, v, th);
        mad.lo.u32(e, rh, bands, j);
        mad.wide.u32(at, e, 4, terms);
        st.global.f32([at], v);
    }

    /// `out[k][c] = Σ x[r][c]` over the rows of chunk `k`, `k · chunk ≤ r < min((k + 1) · chunk,
    /// rows)`, for each of `chunks` chunks: with one chunk of all the rows, the column sums.
    pub extern "ptx-kernel" fn column_sums(
        x: *const f32,
        out: *mut f32,
        rows: u32,
        cols: u32,
        chunk: u32,
        chunks: u32,
    ) {
        let (c, k, r, i, e): (u32, u32, u32, u32, u32);
        global_x(c);
        global_y(k);
        let past: pred;
        setp.ge.u32(past, c, cols);
        if past {
            ret();
        }
        setp.ge.u32(past, k, chunks);
        if past {
            ret();
        }
        let (sum, v): (f32, f32);
        let at: u64;
        mov.f32(sum, 0.0);
        mul.lo.u32(r, k, chunk);
        mov.u32(i, 0);
        label(top);
        setp.ge.u32(past, i, chunk);
        if past {
            bra(done);
        }
        setp.ge.u32(past, r, rows);
        if past {
            bra(done);
        }
        mad.lo.u32(e, r, cols, c);
        mad.wide.u32(at, e, 4, x);
        ld.global.f32(v, [at]);
        add.rn.f32(sum, sum, v);
        add.u32(r, r, 1);
        add.u32(i, i, 1);
        bra(top);
        label(done);
        mad.lo.u32(e, k, cols, c);
        mad.wide.u32(at, e, 4, out);
        st.global.f32([at], sum);
    }

    /// The attention weight `p[s][h][t][u]` of query `t` on key `u` in head `h` of sequence `s`:
    /// the softmax of `q_t · k_w` over the keys `w ≤ t`, and 0 for `u > t`. `q` carries SSMax's
    /// scale.
    pub extern "ptx-kernel" fn weights(
        q: *const f32,
        k: *const f32,
        p: *mut f32,
        seqs: u32,
        positions: u32,
        heads: u32,
        width: u32,
    ) {
        let (e, n, u, t, rest, h, s, qrow, krow, w, i, ea, eb): (
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
        );
        global_x(e);
        mul.lo.u32(n, seqs, heads);
        mul.lo.u32(n, n, positions);
        mul.lo.u32(n, n, positions);
        let past: pred;
        setp.ge.u32(past, e, n);
        if past {
            ret();
        }
        rem.u32(u, e, positions);
        setp.ge.u32(past, u, positions);
        if past {
            ret();
        }
        div.u32(rest, e, positions);
        rem.u32(t, rest, positions);
        setp.ge.u32(past, t, positions);
        if past {
            ret();
        }
        div.u32(rest, rest, positions);
        rem.u32(h, rest, heads);
        setp.ge.u32(past, h, heads);
        if past {
            ret();
        }
        div.u32(s, rest, heads);
        setp.ge.u32(past, s, seqs);
        if past {
            ret();
        }
        mad.lo.u32(qrow, s, positions, t);
        mad.lo.u32(qrow, qrow, heads, h);
        mul.lo.u32(qrow, qrow, width);
        let (top, sum, z, own, qv, kv): (f32, f32, f32, f32, f32, f32);
        let at: u64;
        let first: pred;
        mov.f32(top, 0.0);
        mov.u32(w, 0);
        label(highest);
        setp.gt.u32(past, w, t);
        if past {
            bra(found);
        }
        mad.lo.u32(krow, s, positions, w);
        mad.lo.u32(krow, krow, heads, h);
        mul.lo.u32(krow, krow, width);
        mov.f32(z, 0.0);
        mov.u32(i, 0);
        label(dot_high);
        setp.ge.u32(past, i, width);
        if past {
            bra(dot_high_done);
        }
        add.u32(ea, qrow, i);
        mad.wide.u32(at, ea, 4, q);
        ld.global.f32(qv, [at]);
        add.u32(eb, krow, i);
        mad.wide.u32(at, eb, 4, k);
        ld.global.f32(kv, [at]);
        fma.rn.f32(z, qv, kv, z);
        add.u32(i, i, 1);
        bra(dot_high);
        label(dot_high_done);
        setp.eq.u32(first, w, 0);
        if first {
            mov.f32(top, z);
        }
        max.f32(top, top, z);
        add.u32(w, w, 1);
        bra(highest);
        label(found);
        mov.f32(sum, 0.0);
        mov.f32(own, 0.0);
        mov.u32(w, 0);
        label(weighing);
        setp.gt.u32(past, w, t);
        if past {
            bra(weighed);
        }
        mad.lo.u32(krow, s, positions, w);
        mad.lo.u32(krow, krow, heads, h);
        mul.lo.u32(krow, krow, width);
        mov.f32(z, 0.0);
        mov.u32(i, 0);
        label(dot_sum);
        setp.ge.u32(past, i, width);
        if past {
            bra(dot_sum_done);
        }
        add.u32(ea, qrow, i);
        mad.wide.u32(at, ea, 4, q);
        ld.global.f32(qv, [at]);
        add.u32(eb, krow, i);
        mad.wide.u32(at, eb, 4, k);
        ld.global.f32(kv, [at]);
        fma.rn.f32(z, qv, kv, z);
        add.u32(i, i, 1);
        bra(dot_sum);
        label(dot_sum_done);
        exp_below(z, top);
        add.rn.f32(sum, sum, z);
        setp.eq.u32(first, w, u);
        if first {
            mov.f32(own, z);
        }
        add.u32(w, w, 1);
        bra(weighing);
        label(weighed);
        div.rn.f32(own, own, sum);
        mad.wide.u32(at, e, 4, p);
        st.global.f32([at], own);
    }

    /// The mix of query `t`: `out = Σ_u p[s][h][t][u] · v_u` on head `h` of row `s · positions + t`.
    /// With the gradient of the scores for `p` and the keys for `v`, the gradient of the queries.
    pub extern "ptx-kernel" fn mix(
        p: *const f32,
        v: *const f32,
        out: *mut f32,
        seqs: u32,
        positions: u32,
        heads: u32,
        width: u32,
    ) {
        let (i, rh, pairs, h, r, t, s, base, u, e): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        global_x(i);
        global_y(rh);
        mul.lo.u32(pairs, seqs, positions);
        mul.lo.u32(pairs, pairs, heads);
        let past: pred;
        setp.ge.u32(past, i, width);
        if past {
            ret();
        }
        setp.ge.u32(past, rh, pairs);
        if past {
            ret();
        }
        rem.u32(h, rh, heads);
        setp.ge.u32(past, h, heads);
        if past {
            ret();
        }
        div.u32(r, rh, heads);
        rem.u32(t, r, positions);
        setp.ge.u32(past, t, positions);
        if past {
            ret();
        }
        div.u32(s, r, positions);
        setp.ge.u32(past, s, seqs);
        if past {
            ret();
        }
        mad.lo.u32(base, s, heads, h);
        mad.lo.u32(base, base, positions, t);
        mul.lo.u32(base, base, positions);
        let (sum, pv, vv): (f32, f32, f32);
        let at: u64;
        mov.f32(sum, 0.0);
        mov.u32(u, 0);
        label(top);
        setp.ge.u32(past, u, positions);
        if past {
            bra(done);
        }
        add.u32(e, base, u);
        mad.wide.u32(at, e, 4, p);
        ld.global.f32(pv, [at]);
        mad.lo.u32(e, s, positions, u);
        mad.lo.u32(e, e, heads, h);
        mad.lo.u32(e, e, width, i);
        mad.wide.u32(at, e, 4, v);
        ld.global.f32(vv, [at]);
        fma.rn.f32(sum, pv, vv, sum);
        add.u32(u, u, 1);
        bra(top);
        label(done);
        mad.lo.u32(e, rh, width, i);
        mad.wide.u32(at, e, 4, out);
        st.global.f32([at], sum);
    }

    /// The transpose of `mix`: at row `s · positions + u`, `out = Σ_t p[s][h][t][u] · g_t` on head
    /// `h`. With the weights and the gradient of the mixes, the gradient of the values; with the
    /// gradient of the scores and the queries, the gradient of the keys.
    pub extern "ptx-kernel" fn mix_t(
        p: *const f32,
        g: *const f32,
        out: *mut f32,
        seqs: u32,
        positions: u32,
        heads: u32,
        width: u32,
    ) {
        let (i, rh, pairs, h, r, u, s, t, e): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        global_x(i);
        global_y(rh);
        mul.lo.u32(pairs, seqs, positions);
        mul.lo.u32(pairs, pairs, heads);
        let past: pred;
        setp.ge.u32(past, i, width);
        if past {
            ret();
        }
        setp.ge.u32(past, rh, pairs);
        if past {
            ret();
        }
        rem.u32(h, rh, heads);
        setp.ge.u32(past, h, heads);
        if past {
            ret();
        }
        div.u32(r, rh, heads);
        rem.u32(u, r, positions);
        setp.ge.u32(past, u, positions);
        if past {
            ret();
        }
        div.u32(s, r, positions);
        setp.ge.u32(past, s, seqs);
        if past {
            ret();
        }
        let (sum, pv, gv): (f32, f32, f32);
        let at: u64;
        mov.f32(sum, 0.0);
        mov.u32(t, 0);
        label(top);
        setp.ge.u32(past, t, positions);
        if past {
            bra(done);
        }
        mad.lo.u32(e, s, heads, h);
        mad.lo.u32(e, e, positions, t);
        mad.lo.u32(e, e, positions, u);
        mad.wide.u32(at, e, 4, p);
        ld.global.f32(pv, [at]);
        mad.lo.u32(e, s, positions, t);
        mad.lo.u32(e, e, heads, h);
        mad.lo.u32(e, e, width, i);
        mad.wide.u32(at, e, 4, g);
        ld.global.f32(gv, [at]);
        fma.rn.f32(sum, pv, gv, sum);
        add.u32(t, t, 1);
        bra(top);
        label(done);
        mad.lo.u32(e, rh, width, i);
        mad.wide.u32(at, e, 4, out);
        st.global.f32([at], sum);
    }

    /// The gradient of the scores from that of the mixes, `dout`, through the softmax:
    /// `ds[t][u] = p[t][u] (dp_u − Σ_w p[t][w] dp_w)` with `dp_w = dout_t · v_w` on the head.
    pub extern "ptx-kernel" fn weights_back(
        p: *const f32,
        dout: *const f32,
        v: *const f32,
        ds: *mut f32,
        seqs: u32,
        positions: u32,
        heads: u32,
        width: u32,
    ) {
        let (e, n, u, t, rest, h, s, orow, vrow, base, w, i, ea, eb): (
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
        );
        global_x(e);
        mul.lo.u32(n, seqs, heads);
        mul.lo.u32(n, n, positions);
        mul.lo.u32(n, n, positions);
        let past: pred;
        setp.ge.u32(past, e, n);
        if past {
            ret();
        }
        rem.u32(u, e, positions);
        setp.ge.u32(past, u, positions);
        if past {
            ret();
        }
        div.u32(rest, e, positions);
        rem.u32(t, rest, positions);
        setp.ge.u32(past, t, positions);
        if past {
            ret();
        }
        div.u32(rest, rest, positions);
        rem.u32(h, rest, heads);
        setp.ge.u32(past, h, heads);
        if past {
            ret();
        }
        div.u32(s, rest, heads);
        setp.ge.u32(past, s, seqs);
        if past {
            ret();
        }
        mad.lo.u32(orow, s, positions, t);
        mad.lo.u32(orow, orow, heads, h);
        mul.lo.u32(orow, orow, width);
        mad.lo.u32(base, s, heads, h);
        mad.lo.u32(base, base, positions, t);
        mul.lo.u32(base, base, positions);
        let (inner, mine, dp, pw, a, b): (f32, f32, f32, f32, f32, f32);
        let at: u64;
        let hit: pred;
        mov.f32(inner, 0.0);
        mov.f32(mine, 0.0);
        mov.u32(w, 0);
        label(keys);
        setp.ge.u32(past, w, positions);
        if past {
            bra(summed);
        }
        mad.lo.u32(vrow, s, positions, w);
        mad.lo.u32(vrow, vrow, heads, h);
        mul.lo.u32(vrow, vrow, width);
        mov.f32(dp, 0.0);
        mov.u32(i, 0);
        label(dot);
        setp.ge.u32(past, i, width);
        if past {
            bra(dot_done);
        }
        add.u32(ea, orow, i);
        mad.wide.u32(at, ea, 4, dout);
        ld.global.f32(a, [at]);
        add.u32(eb, vrow, i);
        mad.wide.u32(at, eb, 4, v);
        ld.global.f32(b, [at]);
        fma.rn.f32(dp, a, b, dp);
        add.u32(i, i, 1);
        bra(dot);
        label(dot_done);
        add.u32(ea, base, w);
        mad.wide.u32(at, ea, 4, p);
        ld.global.f32(pw, [at]);
        fma.rn.f32(inner, pw, dp, inner);
        setp.eq.u32(hit, w, u);
        if hit {
            mov.f32(mine, dp);
        }
        add.u32(w, w, 1);
        bra(keys);
        label(summed);
        add.u32(ea, base, u);
        mad.wide.u32(at, ea, 4, p);
        ld.global.f32(pw, [at]);
        sub.rn.f32(mine, mine, inner);
        mul.rn.f32(mine, mine, pw);
        mad.wide.u32(at, e, 4, ds);
        st.global.f32([at], mine);
    }

    /// `y[s][c] = x[s · positions + positions − 1][c]`: the last row of each of `seqs` sequences.
    pub extern "ptx-kernel" fn last_rows(x: *const f32, y: *mut f32, seqs: u32, positions: u32, cols: u32) {
        let (c, s, r, e): (u32, u32, u32, u32);
        global_x(c);
        global_y(s);
        let past: pred;
        setp.ge.u32(past, c, cols);
        if past {
            ret();
        }
        setp.ge.u32(past, s, seqs);
        if past {
            ret();
        }
        setp.eq.u32(past, positions, 0);
        if past {
            ret();
        }
        mad.lo.u32(r, s, positions, positions);
        sub.u32(r, r, 1);
        let v: f32;
        let at: u64;
        mad.lo.u32(e, r, cols, c);
        mad.wide.u32(at, e, 4, x);
        ld.global.f32(v, [at]);
        mad.lo.u32(e, s, cols, c);
        mad.wide.u32(at, e, 4, y);
        st.global.f32([at], v);
    }

    /// The transpose of `last_rows`: `dx[r][c]` is `dy[s][c]` at the last row `r` of sequence `s`
    /// and 0 at every other row.
    pub extern "ptx-kernel" fn place_last(dy: *const f32, dx: *mut f32, seqs: u32, positions: u32, cols: u32) {
        let (c, r, rows, s, t, e): (u32, u32, u32, u32, u32, u32);
        global_x(c);
        global_y(r);
        mul.lo.u32(rows, seqs, positions);
        let past: pred;
        setp.ge.u32(past, c, cols);
        if past {
            ret();
        }
        setp.ge.u32(past, r, rows);
        if past {
            ret();
        }
        rem.u32(t, r, positions);
        setp.ge.u32(past, t, positions);
        if past {
            ret();
        }
        div.u32(s, r, positions);
        setp.ge.u32(past, s, seqs);
        if past {
            ret();
        }
        add.u32(t, t, 1);
        let v: f32;
        let at: u64;
        mov.f32(v, 0.0);
        mad.lo.u32(e, s, cols, c);
        mad.wide.u32(at, e, 4, dy);
        let last: pred;
        setp.eq.u32(last, t, positions);
        if last {
            ld.global.f32(v, [at]);
        }
        mad.lo.u32(e, r, cols, c);
        mad.wide.u32(at, e, 4, dx);
        st.global.f32([at], v);
    }

    /// `out[i] = g[i] / max(‖g‖, 1)` for each `i < n`: a gradient capped at norm 1.
    pub extern "ptx-kernel" fn cap(g: *const f32, out: *mut f32, n: u32) {
        let (i, k): (u32, u32);
        global_x(i);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let (sum, v): (f32, f32);
        let at: u64;
        mov.f32(sum, 0.0);
        mov.u32(k, 0);
        label(top);
        setp.ge.u32(past, k, n);
        if past {
            bra(done);
        }
        mad.wide.u32(at, k, 4, g);
        ld.global.f32(v, [at]);
        fma.rn.f32(sum, v, v, sum);
        add.u32(k, k, 1);
        bra(top);
        label(done);
        sqrt.rn.f32(sum, sum);
        max.f32(sum, sum, 1.0);
        mad.wide.u32(at, i, 4, g);
        ld.global.f32(v, [at]);
        div.rn.f32(v, v, sum);
        mad.wide.u32(at, i, 4, out);
        st.global.f32([at], v);
    }

    /// `σ(x) = 1 / (1 + 2^(−x log₂ e))`, as the original trainer computes it.
    fn sigmoid(s: f32, x: f32) {
        mul.rn.f32(s, x, -1.4426950408889634);
        ex2.approx.f32(s, s);
        add.rn.f32(s, s, 1.0);
        div.rn.f32(s, 1.0, s);
    }

    /// `z ← e^(z − top)`.
    fn exp_below(z: f32, top: f32) {
        sub.rn.f32(z, z, top);
        mul.rn.f32(z, z, 1.4426950408889634);
        ex2.approx.f32(z, z);
    }

    /// This thread's index along x among all the grid's.
    fn global_x(i: u32) {
        let (block, size, thread): (u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(thread, tid.x);
        mad.lo.u32(i, block, size, thread);
    }

    /// This thread's index along y among all the grid's.
    fn global_y(i: u32) {
        let (block, size, thread): (u32, u32, u32);
        mov.u32(block, ctaid.y);
        mov.u32(size, ntid.y);
        mov.u32(thread, tid.y);
        mad.lo.u32(i, block, size, thread);
    }
}
