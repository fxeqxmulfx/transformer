"""Tests of two_bases.py: the split, the model against a loop reference, the recipe, the readings,
the report, and the whole hardest run (`-m "not slow"` leaves it out)."""

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import two_bases as tb

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
RUST = Path(__file__).parent.parent / "runs/hidden-pairs/l4-w128-f128-b2048-lr1e-2-wd1e-2-hide500/s0"  # the note's run of this setting


def test_split_holds_out_whole_pairs_and_keeps_the_halves():
    seen, held, hidden = tb.split(0, 500)
    assert len(seen) == len(held) + len(hidden) == tb.HALF and len(hidden) == 500 * 96
    pair = lambda r: (((r[:, 3] - r[:, 2]) % tb.MODULUS) * tb.MODULUS + r[:, 2]).tolist()  # x · 97 + c, x = q − c
    assert len(set(pair(hidden))) == 500 and not set(pair(hidden)) & set(pair(seen))
    every = torch.cat([seen, held, hidden])
    assert len(torch.unique(every[:, 0] * 10**4 + every[:, 1] * 100 + every[:, 2])) == 903_264
    assert torch.all((every[:, 3] - every[:, 2]) * every[:, 1] % tb.MODULUS == every[:, 0])  # (q − c) · b = a


def test_the_model_has_the_weights_of_capri_milli_v2():
    assert sum(p.numel() for p in tb.Milli(tb.Configuration()).parameters()) == 405_664


def reference(model, window):
    """The logits of one window by the loops of `trace` in ../src/model.rs, in float64."""
    w = {k: v.double() for k, v in model.state_dict().items()}
    rows, (L, H) = tb.root_mean_square_normalize(w["table"], 1e-5), w["gain"].shape
    d = rows.shape[1]
    hd, g = d // H, (2 * L) ** -0.5
    freq = 10000.0 ** (-2 * torch.arange(hd // 2, dtype=torch.float64) / hd) * w["offset"].exp()
    x = [rows[t] for t in window]
    for l in range(L):
        Wq, Wk, Wv = w["query_key_value"][l].split(d)
        q, k = [], []
        for t, xt in enumerate(x):
            c, s = (t * freq).cos(), (t * freq).sin()
            rot = lambda u: torch.cat([u[: hd // 2] * c - u[hd // 2 :] * s, u[hd // 2 :] * c + u[: hd // 2] * s])
            ssmax = math.log(t + math.e) / math.sqrt(hd)
            q.append(torch.cat([rot(tb.root_mean_square_normalize(u, 2**-23)) * w["gain"][l, h] * ssmax for h, u in enumerate((Wq @ xt).split(hd))]))
            k.append(torch.cat([rot(tb.root_mean_square_normalize(u, 2**-23)) for u in (Wk @ xt).split(hd)]))
        v = [Wv @ xt for xt in x]
        mixed = []
        for t in range(len(x)):
            heads = []
            for h in range(H):
                part = slice(h * hd, (h + 1) * hd)
                p = torch.stack([q[t][part] @ k[u][part] for u in range(t + 1)]).softmax(0)
                heads.append(sum(p[u] * v[u][part] for u in range(t + 1)))
            mixed.append(torch.cat(heads))
        x = [xt + g * tb.root_mean_square_normalize(w["output"][l] @ m, 1e-5) for xt, m in zip(x, mixed)]
        x = [xt + g * tb.root_mean_square_normalize(w["down"][l] @ F.silu(w["up"][l] @ xt), 1e-5) for xt in x]
    return rows @ x[-1]


def test_the_model_matches_a_loop_reference():
    torch.manual_seed(1)
    model = tb.Milli(tb.Configuration()).double()
    with torch.no_grad():  # gains and offsets away from their start, so that SSMax and LeRoPE count
        model.gain.uniform_(0.5, 2.0)
        model.offset.normal_(0, 0.5)
    rows = torch.tensor([[68, 52, 1, 62], [0, 5, 7, 7], [96, 96, 96, 0]])
    got = model.logits(rows)
    for row, z in zip(rows, got):  # the model keeps its band frequencies and ln(t + e)/√head in float32
        torch.testing.assert_close(z, reference(model, row[:3].tolist()), rtol=1e-6, atol=1e-6)


def test_the_schedule_warms_up_holds_and_cools_to_zero():
    rate = lambda step: tb.warmup_stable_decay(torch.tensor(float(step)), 441_047).item()
    assert rate(1) == pytest.approx(1 / 4410) and rate(4410) == 1 and rate(396_942) == 1
    assert rate(419_000) == pytest.approx(0.5, abs=1e-3) and rate(441_047) == pytest.approx(0, abs=1e-12)


@cuda
def test_decay_shrinks_the_table_and_matrices_alone():
    cfg = tb.Configuration(decay=0.5)
    model = tb.Milli(cfg).cuda()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = tb.optimizer(model, cfg, torch.tensor(0.1, device="cuda"))
    for p in model.parameters():
        p.grad = torch.zeros_like(p)  # no gradient: AdamW's step is 0, only the shrink 1 − 0.1 · 0.5 is left
    opt.step()
    for n, p in model.named_parameters():
        torch.testing.assert_close(p, before[n] * (0.95 if n in ("table", "query_key_value", "output", "up", "down") else 1.0))


def test_gauss_sums_have_size_root_97():
    log = torch.empty(tb.MODULUS, dtype=torch.float64)  # log v, the notch of v
    log[tb.POWERS_OF_5] = torch.arange(tb.NONZERO, dtype=torch.float64)
    v, k, m = torch.arange(1, tb.MODULUS), torch.arange(1.0, tb.NONZERO, dtype=torch.float64), torch.arange(1.0, tb.MODULUS, dtype=torch.float64)
    chi = torch.exp(2j * math.pi * k[:, None] * log[v] / tb.NONZERO)  # χₖ(v), k from 1 to 95
    psi = torch.exp(2j * math.pi * m[:, None] * v / tb.MODULUS)  # ψₘ(v), m from 1 to 96
    torch.testing.assert_close((chi @ psi.T).abs(), torch.full((95, 96), math.sqrt(97), dtype=torch.float64))


def test_spectra_read_a_wave_and_a_character():
    x = torch.arange(tb.MODULUS, dtype=torch.float64)
    wave = torch.stack([torch.cos(2 * math.pi * 5 * x / tb.MODULUS), torch.sin(2 * math.pi * 5 * x / tb.MODULUS)], -1)
    assert tb.spectrum(wave, tb.MODULUS)[4].item() == pytest.approx(1)
    n = torch.arange(tb.NONZERO, dtype=torch.float64)  # the character χ₇, by notch: its value at x = 5ⁿ
    character = torch.stack([torch.cos(2 * math.pi * 7 * n / tb.NONZERO), torch.sin(2 * math.pi * 7 * n / tb.NONZERO)], -1)
    assert tb.spectrum(character, tb.NONZERO)[6].item() == pytest.approx(1)


def test_an_additive_clock_reads_as_one():
    rows = tb.table()[0]
    f = torch.randn(tb.MODULUS)  # any clock F(t)
    z = f[(torch.arange(tb.MODULUS) - rows[:, 3:4]) % tb.MODULUS]  # the score of q is F(q − x − c)
    r = tb.through(z)
    assert r["clock"] == pytest.approx(1, abs=1e-5) and sum(r["waves"]) == pytest.approx(1, abs=1e-5)


@cuda
@pytest.mark.skipif(not (RUST / "analysis-441047.json").exists(), reason="needs the Rust run of the note")
def test_the_readings_match_the_rust_analysis_of_the_same_weights():
    """The note's seed 0 of this setting, trained by Kernite: Python reads its last weights as `analyze` does."""
    a = json.loads((RUST / "analysis-441047.json").read_text())
    model = tb.load(RUST / "weights-441047.f32", tb.Configuration()).cuda()
    r = tb.read(model)
    close = lambda x, y: torch.testing.assert_close(torch.tensor(x).double(), torch.tensor(y).double(), atol=2e-4, rtol=0)
    close(r["waves"], a["through"]["waves"])
    close(r["characters"], a["through"]["characters"])
    close(r["clock"], a["clock"]["share"])
    for key, position, v in [("quotient_at_b", "first", "x"), ("quotient_at_c", "second", "x"), ("answer_at_c", "second", "s")]:
        for i, state in enumerate(a[position]):  # the positions of b and c after the table and each write
            close(r[key]["explained"][i], state["explained"][v])
            if v in state["spectra"]:
                close(r[key]["waves"][i], state["spectra"][v]["additive"])
                close(r[key]["characters"][i], state["spectra"][v]["multiplicative"])
    right = a["seen"]["right"] + a["held"]["right"]
    assert tb.score(model, tb.table("cuda")[0])[0] == right / 903_264


@pytest.fixture(scope="module")
def short():
    """A short run still on the plateau, as the full one is for its first ~20,000 updates."""
    return tb.train(tb.Configuration(epochs=20, report_every=1000, read_every=2000), log=lambda _: None)


@cuda
def test_a_short_run_goes_through_the_whole_pipeline(short):
    h = short
    assert len(h["scores"]) == 5 and h["scores"][-1][0] == math.ceil(20 * tb.HALF / 2048)
    assert h["scores"][-1][2] < h["scores"][0][2] < math.log(97) + 0.1  # the training loss falls
    r = h["readings"][-1]
    assert len(r["answer_at_c"]["explained"]) == 9 and len(r["answer_at_c"]["waves"][0]) == len(r["waves"]) == 48 and 0 <= r["clock"] <= 1


@cuda
@pytest.mark.skipif(not all(map(shutil.which, ["pandoc", "xelatex", "pdfinfo", "pdftotext"])), reason="needs pandoc, XeLaTeX and poppler")
def test_the_report_runs_and_prints(short, tmp_path):
    """report.sh on a run's history: each executed notebook has its three figures, the code and no error, and
    each PDF is A4, in its language, with its author."""
    (tmp_path / "history.json").write_text(json.dumps(short))
    who = {"REPORT_AUTHOR": "Ada Lovelace", "REPORT_NICK": "ada", "REPORT_EMAIL": "ada@example.org"}
    subprocess.run(["./report.sh"], cwd=Path(__file__).parent, env=os.environ | who | {"TWO_BASES_RUN": str(tmp_path)}, check=True)
    for lang, heading in [("en", "The question"), ("ru", "Вопрос"), ("fr", "La question")]:
        outputs = [o for c in json.loads((tmp_path / f"report.{lang}.ipynb").read_text())["cells"] for o in c.get("outputs", [])]
        assert not [o for o in outputs if o["output_type"] == "error"]
        assert sum("application/pdf" in o.get("data", {}) for o in outputs) == 3  # vector figures for the print
        assert any("def train" in "".join(o.get("data", {}).get("text/latex", "")) for o in outputs)  # the appendix; ipynb keeps lines as a list
        pdf = tmp_path / f"report.{lang}.pdf"
        assert "(A4)" in subprocess.run(["pdfinfo", pdf], capture_output=True, text=True, check=True).stdout
        first = subprocess.run(["pdftotext", "-l", "1", pdf, "-"], capture_output=True, text=True, check=True).stdout
        assert all(v in first for v in who.values()) and heading in first


def test_the_three_reports_share_their_code():
    """The notebooks differ only in their text and in their first code cell, the words of their language."""
    here = Path(__file__).parent
    books = {lang: json.loads((here / f"report.{lang}.ipynb").read_text()) for lang in ["en", "ru", "fr"]}
    kinds = {lang: [c["cell_type"] for c in nb["cells"]] for lang, nb in books.items()}
    code = {lang: ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"] for lang, nb in books.items()}
    assert kinds["en"] == kinds["ru"] == kinds["fr"] and code["en"][1:] == code["ru"][1:] == code["fr"][1:]
    words = {lang: {} for lang in code}
    for lang, cells in code.items():
        exec(cells[0], words[lang])
    shape = lambda w: {k: len(v) if isinstance(v, list) else 1 for k, v in w["W"].items()}
    assert shape(words["en"]) == shape(words["ru"]) == shape(words["fr"])


@cuda
@pytest.mark.slow
def test_the_hardest_setting_converges_on_an_additive_clock():
    """500 pairs (x, c) hidden whole, decay 0.01 at the rate 10⁻²: the run answers the other
    held-out triples and the hidden pairs, through an additive clock in waves of x."""
    h = tb.train(tb.Configuration(), log=print)
    end, last = h["end"], h["readings"][-1]
    assert end["train"][0] > 0.999 and end["held"][0] > 0.99 and end["hidden"][0] > 0.99
    assert last["clock"] > 0.5 and sum(sorted(last["waves"])[-12:]) > 0.75 > sum(sorted(last["characters"])[-6:])
