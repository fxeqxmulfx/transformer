# Riemann hypothesis and Dirichlet GRH

The Lean sources in `src/` come from [leanprover-community/riemann-hypothesis](https://github.com/leanprover-community/riemann-hypothesis/tree/7b58af854b35ebd534b3f51397ec2fe9de42d544) at commit `7b58af854b35ebd534b3f51397ec2fe9de42d544`. See `LICENSE`, `NOTICE`, and `ATTRIBUTION.md` for licensing and credit.

The vendored Lake configuration retains the upstream Lean libraries, build options and dependency pins. The workspace and Tau Ceti use Mathlib `31ce06eaadf4a200c0e1407c5f10953cf606b8f8` on Lean `v4.37.0-rc1`.

To use the results in a Transformer module, add `import Transformer.GRH`. The module exposes the five theorems from `src/Main.lean` in the `Transformer.GRH` namespace.

From the workspace root, run `LAKE_ARTIFACT_CACHE=false lake build Transformer.GRH` to build the import, or `LAKE_ARTIFACT_CACHE=false lake build @GRH Transformer.GRH` to build all the vendored Lean libraries as well.
