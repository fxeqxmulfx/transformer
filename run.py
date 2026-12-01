#!/usr/bin/env python3
"""Project tasks: one entry point for the Lean tree.

    ./run.py <task> [arguments]

    lean                          build the tree (lake build)
    kernel                        replay the project through Lean's kernel
    lint                          optional strict built-in linters and code-quality checks
    audit                         axioms of every Transformer.* declaration; `rests` must be 0
    index                         regenerate INDEX.md from src/ and the build
    forbidden                     search src/ for native_decide, axioms and disabled linters
    backend-certificates          export captured binary outputs to checked Lean proof sources
    model-trace-certificates      check all trace premises and export ordinary Lean proofs
    model-trace-refined           check separate local allowances and export refined proofs
    optimizer-parity              check optimizer recurrence examples with Lean's kernel
    verify                        build, audit, index, forbidden and optimizer-parity
    papers [--dry-run]            fetch every cited arXiv paper missing from papers/
    clean                         remove Python bytecode caches

Only the standard library is used, so this runs before any setup.
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def execute(command, cwd=ROOT):
    print("+", " ".join(command), flush=True)
    environment = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    # The artifact cache of lakefile.toml is this package's own; unset, Lake would
    # extend it to Mathlib and turn Mathlib's build read-only.
    environment["LAKE_ARTIFACT_CACHE"] = "false"
    subprocess.run(command, cwd=cwd, env=environment, check=True)


def lean(_):
    execute(["lake", "build"])


def kernel(_):
    execute(["lake", "check"])


def lint(_):
    execute(["lake", "--wfail", "lint", "--builtin-lint", "--linters=linter.all", "--code-quality"])


def audit(_):
    execute(["lake", "env", "lean", "scripts/Axioms.lean"])


def index(_):
    execute([sys.executable, "scripts/index.py"])


def forbidden(_):
    pattern = r"native_decide\|^axiom \|linter\..* false"
    found = subprocess.run(["grep", "-rn", pattern, "src"], cwd=ROOT, capture_output=True, text=True)
    if found.stdout:
        sys.exit("Forbidden constructs in src/:\n" + found.stdout)
    print("src/ has no native_decide, axiom or disabled linter")


def backend_certificates(_):
    execute([sys.executable, "review/backend_contract_lean.py"])


def model_trace_certificates(_):
    execute([sys.executable, "review/model_trace_arithmetic.py"])
    execute([sys.executable, "review/model_trace_lean.py"])


def model_trace_refined(_):
    execute([sys.executable, "review/model_trace_refined.py"])


def optimizer_parity(_):
    execute(["lake", "build", "Transformer.ScheduleFree.SectionD_Optimistic",
             "Transformer.ScheduleFree.Section4_AdamW", "Transformer.ScheduleFree.AdamW",
             "Transformer.ScheduleFree.Section2_Muon",
             "Transformer.Grokking.AdamW.ScalarRecurrence",
             "Transformer.MagnitudeDirection.SectionA_AMSGradCallbacks", "Transformer.AdamBeyond.Section5_AdamNC",
             "Transformer.AMSGrad.Section5_AdamX", "Transformer.DASH.Section2_Models",
             "Transformer.Magma.Section3_Algorithm", "Transformer.AdaFisher.Section3_Algorithm",
             "Transformer.Optimization.Basic", "Transformer.ScheduleFree.AMSGrad",
             "Transformer.MagnitudeDirection.SectionA_TrainingQuadratic", "Transformer.MDW"])
    execute(["lake", "env", "lean", "scripts/OptimizerParity.lean"])
    execute(["lake", "env", "lean", "scripts/ScheduleFreeAdamWParity.lean"])
    execute(["lake", "env", "lean", "scripts/ScheduleFreeAMSGradParity.lean"])
    execute(["lake", "env", "lean", "scripts/MDWParity.lean"])
    execute(["lake", "env", "lean", "scripts/ScheduleFreeMuonParity.lean"])


def verify(arguments):
    for task in (lean, audit, index, forbidden, optimizer_parity):
        task(arguments)


def papers(arguments):
    execute([sys.executable, "scripts/papers.py", *(["--dry-run"] if arguments.dry_run else [])])


def clean(_):
    for directory in (ROOT / "experiments", ROOT / "scripts"):
        for cache in directory.rglob("__pycache__"):
            if ".venv" not in cache.parts:
                shutil.rmtree(cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tasks = parser.add_subparsers(required=True, metavar="task")
    for task in (lean, kernel, lint, audit, index, forbidden, verify, clean):
        tasks.add_parser(task.__name__).set_defaults(handler=task)
    tasks.add_parser("optimizer-parity").set_defaults(handler=optimizer_parity)
    tasks.add_parser("backend-certificates").set_defaults(handler=backend_certificates)
    tasks.add_parser("model-trace-certificates").set_defaults(handler=model_trace_certificates)
    tasks.add_parser("model-trace-refined").set_defaults(handler=model_trace_refined)
    command = tasks.add_parser("papers")
    command.add_argument("--dry-run", action="store_true")
    command.set_defaults(handler=papers)
    arguments = parser.parse_args()
    try:
        arguments.handler(arguments)
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)


if __name__ == "__main__":
    main()
