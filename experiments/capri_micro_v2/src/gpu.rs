//! The kernels of Capri-Micro v2, each one kernite proves safe: every thread writes only its own
//! element of each output, reads nothing that the kernel writes, and stays inside the memory it is
//! lent. A matrix kernel runs a thread for each element of its output, its column along x and its
//! row along y, and works out the element with a loop of its own; the model is small enough that
//! the repeated reads cost nothing that matters. Every product, sum and division is in FP32.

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

    /// `x[t][c] = rows[a_t][c] + (J rows[b_t])[c]` for each of `n` equations `a_t / b_t`: the
    /// numerator's row plus the denominator's turned a quarter in each pair of channels,
    /// `(u, v) ↦ (−v, u)`. `cols` is even.
    pub extern "ptx-kernel" fn operands(
        a: *const u32,
        b: *const u32,
        table: *const f32,
        x: *mut f32,
        n: u32,
        rows: u32,
        cols: u32,
    ) {
        let (c, t, ea, eb, p, bit, e): (u32, u32, u32, u32, u32, u32, u32);
        global_x(c);
        global_y(t);
        let past: pred;
        setp.ge.u32(past, c, cols);
        if past {
            ret();
        }
        setp.ge.u32(past, t, n);
        if past {
            ret();
        }
        let at: u64;
        mad.wide.u32(at, t, 4, a);
        ld.global.u32(ea, [at]);
        setp.ge.u32(past, ea, rows);
        if past {
            ret();
        }
        mad.wide.u32(at, t, 4, b);
        ld.global.u32(eb, [at]);
        setp.ge.u32(past, eb, rows);
        if past {
            ret();
        }
        xor.b32(p, c, 1);
        setp.ge.u32(past, p, cols);
        if past {
            ret();
        }
        let (va, vb): (f32, f32);
        mad.lo.u32(e, ea, cols, c);
        mad.wide.u32(at, e, 4, table);
        ld.global.f32(va, [at]);
        mad.lo.u32(e, eb, cols, p);
        mad.wide.u32(at, e, 4, table);
        ld.global.f32(vb, [at]);
        and.b32(bit, c, 1);
        let even: pred;
        setp.eq.u32(even, bit, 0);
        if even {
            neg.f32(vb, vb);
        }
        add.rn.f32(va, va, vb);
        mad.lo.u32(e, t, cols, c);
        mad.wide.u32(at, e, 4, x);
        st.global.f32([at], va);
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

    /// `y[i] = c tanh(x[i]/c) σ(x[i])` for each `i < n`: bounded-silu, with `twice = 2/c`.
    pub extern "ptx-kernel" fn bounded_silu(x: *const f32, y: *mut f32, n: u32, bound: f32, twice: f32) {
        let i: u32;
        global_x(i);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let at: u64;
        mad.wide.u32(at, i, 4, x);
        let (value, gate, curve): (f32, f32, f32);
        ld.global.f32(value, [at]);
        sigmoid(gate, value);
        tanh_half(curve, value, twice);
        mul.rn.f32(curve, curve, bound);
        mul.rn.f32(value, curve, gate);
        mad.wide.u32(at, i, 4, y);
        st.global.f32([at], value);
    }

    /// `dx[i] = dy[i] f'(x[i])` for bounded-silu, `f' = (1 − t²) σ + c t σ (1 − σ)`, `t = tanh(x/c)`,
    /// for each `i < n`.
    pub extern "ptx-kernel" fn bounded_silu_back(
        x: *const f32,
        dy: *const f32,
        dx: *mut f32,
        n: u32,
        bound: f32,
        twice: f32,
    ) {
        let i: u32;
        global_x(i);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let at: u64;
        mad.wide.u32(at, i, 4, x);
        let (value, gate, curve, slope, gradient): (f32, f32, f32, f32, f32);
        ld.global.f32(value, [at]);
        sigmoid(gate, value);
        tanh_half(curve, value, twice);
        mul.rn.f32(slope, curve, curve);
        sub.rn.f32(slope, 1.0, slope);
        mul.rn.f32(curve, curve, bound);
        sub.rn.f32(value, 1.0, gate);
        fma.rn.f32(slope, curve, value, slope);
        mul.rn.f32(slope, slope, gate);
        mad.wide.u32(at, i, 4, dy);
        ld.global.f32(gradient, [at]);
        mul.rn.f32(slope, slope, gradient);
        mad.wide.u32(at, i, 4, dx);
        st.global.f32([at], slope);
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

    /// The gradient of the normalized table: `classes[q][c]`, the readout's part, plus each
    /// equation's part where `q` is its numerator, `dx[t][c]`, or its denominator,
    /// `(Jᵀ dx[t])[c]`, which is `dx[t][c + 1]` for an even `c` and `−dx[t][c − 1]` for an odd one.
    pub extern "ptx-kernel" fn operand_grad(
        a: *const u32,
        b: *const u32,
        dx: *const f32,
        classes: *const f32,
        d: *mut f32,
        n: u32,
        rows: u32,
        cols: u32,
    ) {
        let (c, q, p, bit, t, e, ea, eb): (u32, u32, u32, u32, u32, u32, u32, u32);
        global_x(c);
        global_y(q);
        let past: pred;
        setp.ge.u32(past, c, cols);
        if past {
            ret();
        }
        setp.ge.u32(past, q, rows);
        if past {
            ret();
        }
        xor.b32(p, c, 1);
        setp.ge.u32(past, p, cols);
        if past {
            ret();
        }
        and.b32(bit, c, 1);
        let odd: pred;
        setp.ne.u32(odd, bit, 0);
        let (sum, v, sign): (f32, f32, f32);
        mov.f32(sign, 1.0);
        if odd {
            mov.f32(sign, -1.0);
        }
        let at: u64;
        mad.lo.u32(e, q, cols, c);
        mad.wide.u32(at, e, 4, classes);
        ld.global.f32(sum, [at]);
        let hit: pred;
        mov.u32(t, 0);
        label(top);
        setp.ge.u32(past, t, n);
        if past {
            bra(done);
        }
        let (at_own, at_partner): (u64, u64);
        mad.wide.u32(at, t, 4, a);
        ld.global.u32(ea, [at]);
        mad.lo.u32(e, t, cols, c);
        mad.wide.u32(at_own, e, 4, dx);
        setp.eq.u32(hit, ea, q);
        if hit {
            ld.global.f32(v, [at_own]);
            add.rn.f32(sum, sum, v);
        }
        mad.wide.u32(at, t, 4, b);
        ld.global.u32(eb, [at]);
        mad.lo.u32(e, t, cols, p);
        mad.wide.u32(at_partner, e, 4, dx);
        setp.eq.u32(hit, eb, q);
        if hit {
            ld.global.f32(v, [at_partner]);
            fma.rn.f32(sum, v, sign, sum);
        }
        add.u32(t, t, 1);
        bra(top);
        label(done);
        mad.lo.u32(e, q, cols, c);
        mad.wide.u32(at, e, 4, d);
        st.global.f32([at], sum);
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

    /// One AMSGrad update with decoupled decay of each of `count` weights (Reddi, Kale and Kumar,
    /// “On the convergence of Adam and beyond”): `adamw`, but its `v` under the root is `maxima`,
    /// the largest `v` so far, before the bias correction, as PyTorch's `amsgrad` keeps it.
    pub extern "ptx-kernel" fn amsgradw(
        weights: *mut f32,
        moments: *mut f32,
        variances: *mut f32,
        maxima: *mut f32,
        gradient: *const f32,
        count: u32,
        speed: f32,
        shrink: f32,
        root: f32,
        first_mix: f32,
        second_keep: f32,
        second_mix: f32,
        epsilon: f32,
    ) {
        let index: u32;
        global_x(index);
        let past: pred;
        setp.ge.u32(past, index, count);
        if past {
            ret();
        }
        let (at_weight, at_moment, at_variance, at_maximum, at_slope): (u64, u64, u64, u64, u64);
        mad.wide.u32(at_weight, index, 4, weights);
        mad.wide.u32(at_moment, index, 4, moments);
        mad.wide.u32(at_variance, index, 4, variances);
        mad.wide.u32(at_maximum, index, 4, maxima);
        mad.wide.u32(at_slope, index, 4, gradient);
        let (weight, moment, variance, maximum, slope, part): (f32, f32, f32, f32, f32, f32);
        ld.global.f32(weight, [at_weight]);
        ld.global.f32(moment, [at_moment]);
        ld.global.f32(variance, [at_variance]);
        ld.global.f32(maximum, [at_maximum]);
        ld.global.f32(slope, [at_slope]);
        sub.rn.f32(part, slope, moment);
        fma.rn.f32(moment, first_mix, part, moment);
        mul.rn.f32(part, slope, slope);
        mul.rn.f32(variance, variance, second_keep);
        fma.rn.f32(variance, second_mix, part, variance);
        max.f32(maximum, maximum, variance);
        st.global.f32([at_moment], moment);
        st.global.f32([at_variance], variance);
        st.global.f32([at_maximum], maximum);
        sqrt.rn.f32(part, maximum);
        div.rn.f32(part, part, root);
        add.rn.f32(part, part, epsilon);
        mul.rn.f32(moment, moment, speed);
        div.rn.f32(moment, moment, part);
        mul.rn.f32(weight, weight, shrink);
        sub.rn.f32(weight, weight, moment);
        st.global.f32([at_weight], weight);
    }

    /// `σ(x) = 1 / (1 + 2^(−x log₂ e))`, as the original trainer computes it.
    fn sigmoid(s: f32, x: f32) {
        mul.rn.f32(s, x, -1.4426950408889634);
        ex2.approx.f32(s, s);
        add.rn.f32(s, s, 1.0);
        div.rn.f32(s, 1.0, s);
    }

    /// `tanh(twice · x / 2) = 2 σ(twice · x) − 1`.
    fn tanh_half(curve: f32, x: f32, twice: f32) {
        mul.rn.f32(curve, x, twice);
        mul.rn.f32(curve, curve, -1.4426950408889634);
        ex2.approx.f32(curve, curve);
        add.rn.f32(curve, curve, 1.0);
        div.rn.f32(curve, 2.0, curve);
        sub.rn.f32(curve, curve, 1.0);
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
