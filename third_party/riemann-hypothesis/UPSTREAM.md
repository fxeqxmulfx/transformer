# Riemann hypothesis and Dirichlet GRH

The Lean sources in `src/` are those of [leanprover-community/riemann-hypothesis](https://github.com/leanprover-community/riemann-hypothesis/tree/e4c51f63647fd340b15d335fee469aa5e59cf9f3) at commit `e4c51f63647fd340b15d335fee469aa5e59cf9f3`, the last commit of its main branch on Lean `v4.37.0`. They are copied without change, so an update replaces the folder. See `LICENSE`, `NOTICE`, and `ATTRIBUTION.md` for licensing and credit.

The vendored Lake configuration retains the upstream Lean libraries, build options and Tau Ceti pin (tag `v4.37.0`, commit `8da081f38942c3b2b4930ac863f772106d6ef9d8`). Two things differ: the workspace uses Lean `v4.37.1` with Mathlib `58f6e1abecd1dd1ec62c854c5c1d0aa266502bcf` (tag `v4.37.1`), where upstream has Lean `v4.37.0` with Mathlib `b19a33db3379b26e9dd8e640ee93c4f0548fca0a`; and the Challenge library, the cache tool and the `literature-links` requirement are left out.

To use the results in a Transformer module, add `import Transformer.GRH`. The module exposes the five theorems from `src/Main.lean` in the `Transformer.GRH` namespace.

From the workspace root, run `LAKE_ARTIFACT_CACHE=false lake build Transformer.GRH` to build the import, or `LAKE_ARTIFACT_CACHE=false lake build @GRH Transformer.GRH` to build all the vendored Lean libraries as well.
