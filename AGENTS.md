# AGENTS.md

Lean in `src/` formalizes the manuscripts in `papers/` (gitignored; `./run.py papers`
fetches missing ones; read them there, not on the web). Experiments are in
`experiments/`. `./run.py` runs the Lean tasks.

## Current user override (2026-11-07)

- Do not use Python for future work, including experiments, scripts, wrappers or
  regression suites. Use Rust/Kernite for experiments and native tooling.
- Invoke Lean directly with `LAKE_ARTIFACT_CACHE=false`: `lake build`,
  `lake env lean scripts/Axioms.lean`, and the applicable Lean checks.
- This instruction supersedes the `./run.py` requirements below. The Python lab,
  the optimizer package, the root plans and the Python sources that need them were
  deleted on 2026-12-02 and remain in Git history up to `fb8d3dc51`. Keep `INDEX.md`
  generated; use or port a native generator when regeneration is next needed.

## Always

- Work solo: no subagents, no parallel agents of your own; the user's other agents
  share the work only through the board.
- English in code, docstrings, comments, filenames, commits.
- Write every name in full: variables, parameters, functions, classes, fields, constants,
  dictionary keys, labels, command-line flags and file names are whole words (`width`,
  `quotient`, `vector_sum`), never single letters or shortened words (`d`, `x`, `dev`, `cfg`,
  `attn`). A name a library defines keeps the library's spelling; letters in mathematical
  formulas are notation, not names. The rule holds everywhere, Lean included, for new code;
  existing code is renamed only when the user asks.
- One commit per logical change, as soon as its checks pass.
- Never stage `.discrtree/`, `discrtree.toml`, `.claude/skills/discrtree/`,
  `.kanban/`.

## Generated files (2026-11-08 user override)

- Do not commit reproducible generated outputs: reports, rendered summaries,
  plots, logs, caches, or build artifacts. Keep them ignored and local.
- **Exception: `INDEX.md` must still be generated and committed with every
  `src/` change.** Never edit it by hand.
- Commit the source, generators, configuration, required reproducibility inputs,
  and documented commands needed to regenerate outputs. Keep authored findings
  and interpretation in the experiment README.
- Preserve generated evidence needed for review outside a temporary worktree
  before removing it. This rule supersedes older instructions to commit other
  generated files; it does not supersede the `INDEX.md` requirement.

## Local compute

- The current training GPU is a GeForce RTX 5070 Ti (16,303 MiB reported by
  `nvidia-smi` on 2026-12-05). Use it for suitable experiments.
- A sandboxed `nvidia-smi` can fail to communicate with the driver. Check
  with an authorized elevated query before concluding that CUDA is unavailable;
  GPU training may need the same execution context.

## Board

- `agent-kanban` keeps the work in `.kanban/board.db` at the root, untracked: one
  task per `sorry` of `INDEX.md`. Run `agent-kanban guide` first.
- Register with `agent-kanban agent register <name> --role developer|reviewer`;
  pass `--agent <name>` to the claim, release, submit and review commands.
- The roles are the board's, not a fixed split of agents: an agent need not be
  only a developer or only a reviewer. Do whichever the board needs, developing
  and reviewing in one session when both are open, with a registered name per
  role if the board requires it. An agent may review its own submission.
- Take a `sorry` only by claiming its task: `claim-next`, or `claim ID`. After an
  hour another agent may take it over: claim again to renew, `release ID` to give up.
- Each agent works in its own worktree, made when it starts and removed with its
  branch when it stops: `git worktree add -b <name> .claude/worktrees/<name> main`.
  One that trains nothing may leave out the large archived outputs: add
  `--no-checkout`, then run
  `git sparse-checkout set --no-cone '/*' '!/experiments/archive/'` and
  `git checkout` in it. Keep active experiment sources local. Do not replace
  `experiments/` with a link to another checkout.
  `agent-kanban` and `dt` find their files from there.
- A worktree's ignored files die with it: link its `papers`, the `packagesDir`
  in its `lake-manifest.json`, and the `runs` of every experiment it trains to the
  corresponding directories in the root. Its first `lake build`
  links into `.lake/build`, read-only, every module that Lake's artifact cache
  (`lakefile.toml`) holds: all of `main`, in seconds. `lake` runs with
  `LAKE_ARTIFACT_CACHE=false` (`~/.profile`, `run.py`), which keeps Mathlib out of
  the cache. `lake update`, `lake clean`, `lake exe cache` and a build with a
  `lake-manifest.json` other than the root's change the shared packages: never in a
  worktree. A Mathlib bump is made in the root while none exists, after
  `lake cache clean` and `chmod -R u+w` on the active `packagesDir`.
- The cache keeps every module version ever built, a removed worktree's too. When
  the disk runs short and no `lake` runs: `lake cache clean`, then `lake build` in
  the root to refill it.
- Land each commit on `main` at once: `git rebase main` (regenerate a conflicting
  `INDEX.md`), rerun the checks if `main` had moved, and fast-forward the root:
  `git -C <root> merge --ff-only <name>`. The root holds no uncommitted work.
- Done: once landed, `submit-review ID` with `--pass` or `--fail IDX EVIDENCE` for
  every test; evidence cites the commit and the command output. Fix a reviewer's
  `changes` in a new commit and submit again.
- Review: rerun every test at the submitted commit; `approve ID` if all hold, else
  `request-changes ID --notes`.
- A `sorry` entering `INDEX.md` gets its task when committed: tags `sorry`, arXiv id,
  namespace (`open-problem` and priority `low` if the source leaves it open); tests:
  module build, `#print axioms`, statement beside the source, pre-commit checks;
  `--after` every task whose result the source's proof uses.

## Lean

- Every paper claim, open ones included, is a `theorem`; unproved = `sorry` in proof
  position. Never a claim as `def _ : Prop`, `axiom` or structure field; a
  `def _ : Prop` is only a predicate of its arguments.
- Before each commit, reread every touched statement beside its source: hypotheses,
  quantifiers, constants, indices, conclusion. Docstring cites paper and § or equation.
- Source fixable (missing hypothesis, wrong constant, index): prove the corrected
  statement; docstring gives the source's wording and the change. Source false: prove
  a counterexample; docstring names the claim. Never weaken a statement under the
  paper's name.
- Every theorem with hypotheses gets an `example` satisfying them.
- Stuck: compare the statement and its definitions with the paper before stronger
  tactics. Never move a difficulty into a definition.
- Forbidden: `axiom`, `native_decide`, `set_option linter.* false`, `autoImplicit`, a
  conclusion `True`, a definition ignoring an argument, an unused binder renamed `_h`
  (delete it). `rfl`/`trivial`/one-line `simp` closing a substantive theorem: suspect
  the definitions. A file without `sorry` has no warnings.
- `sorry` in `INDEX.md` only falls, except for a new paper's statements entering
  `src/Transformer.lean` in that commit. `vacuous` and `placeholder` stay 0.
- `./run.py audit`: 0 `rests`, 0 extra axioms (only `propext`, `Classical.choice`,
  `Quot.sound`). A result needing an unproved input takes it as a hypothesis.
- Read the statement, hypotheses and instances of every library lemma used. Find
  lemmas with `dt find '<pattern>'`, `dt find --name <part>`, `dt show <name>`, not
  grep or memory. A Reservoir package only if compatible; prefer copying the needed
  proofs, attributed.
- A paper: `Section<§>_<Topic>.lean` files mirroring the manuscript. Otherwise by
  import depth, never by declaration kind: `Foo/Defs.lean` → `Foo/Basic.lean` →
  `Foo/<Topic>.lean` → `Foo.lean` (imports and docstring only).
- Namespace `Transformer.` + directory: `Transformer/Metastability/Staircase.lean` →
  `Transformer.Metastability`; `Transformer/XSA.lean` → `Transformer.XSA`;
  `Transformer/Basic.lean` → `Transformer`.
- Files of 150–200 lines. Every module reachable from `src/Transformer.lean`.
- `INDEX.md` locates declarations. Never edit it; regenerate it in the commit of
  every `src/` change.
- Iterate with `lake build Transformer.<Module>`. Before committing: `lake build`,
  `./run.py audit`, `./run.py index`, `./run.py forbidden`.
  `./run.py verify` runs these mandatory checks and the optimizer parity checks.
- Strict lint is optional by the user's later instruction on 2026-10-19 and
  does not run in `verify`. `./run.py lint` retains the manual command
  `lake --wfail lint --builtin-lint --linters=linter.all --code-quality`.
  Its previous failures remain recorded in `review/dependency_update.md`.
- `./run.py kernel` (`lake check`) is optional while the existing 39 unfinished
  statements remain. The user explicitly retained them on 2026-10-19; do not
  remove them or present them as proved to obtain a green kernel check.
- A Mathlib bump fixes its deprecations in the same commit.

## Experiments

- `experiments/<name>/` has a `README.md` and a row in `experiments/README.md`. Runs
  go to `runs/<label>/` beside the sources (gitignored).
- README: the question, a table of how the runs differ, what they found.

## Field Notes articles

Every article must include a short, clearly labeled **TL;DR** with its main takeaway.

## Field Notes site architecture

- Keep navigation and interactive article state in the shared Zustand store
  under `experiments/rotate90_analytic/blog`. Put state transitions in the
  pure `src/core.ts` reducer.
- Views subscribe to the slices they display. A button or input only sends a
  typed message to the core. Keep state in the store and perform browser,
  timing, and loading effects outside the reducer.

## Writing style for the book: like 3Blue1Brown

All text in the book — chapters, sidebars, figure captions, explanations of code — is written in the manner of 3Blue1Brown, Grant Sanderson's channel. The rules below are derived from the advice Grant gives to explainers and from the text versions of 3Blue1Brown lessons; links at the end.

In one sentence: the reader should feel they could have come up with the idea themselves. We don't announce the result; we lead the reader to it so that every next step feels natural. Going from concrete to abstract, as Grant notes, is backwards to how we think about a subject once we understand it — so instinct keeps pulling us to start with the definition. Catch that pull in yourself.

### Order of presentation

- **Question before answer.** A section opens with a problem, a puzzle, a demo or a surprising fact — something that makes the reader want the answer. Open with the key exercise rather than saving it for the end. You can also open with the goal: what the reader will understand by the end and why it matters (that's how the Bayes' theorem lesson opens). But never with a table of contents like "in this chapter we will cover A, B and C".
- **Concrete before abstract.** First a small example with real numbers that the reader can run in their head: the Bayes lesson uses 200 farmers and 10 librarians instead of probabilities. Then the pattern, then the general case. Climb the ladder of abstraction one rung at a time, and always know which rung you're on.
- **A definition is the finish line, not the starting point.** Naming the subject in the first sentence is fine; defining it formally is not. The definition arrives once the reader already sees what problem it solves; then it doesn't feel arbitrary.
- **Assemble the mechanics piece by piece:** one new piece per paragraph, each tied to the running example.
- **Show each idea from at least two sides:** numbers and picture, geometry and algebra, formula and code. When a representation stops working, switch to another and say why: in the Bayes lesson, counting people gives way to areas, because probability is continuous.
- **A section is a story:** question, tension, resolution. The resolution is the insight the whole thing was for; naive attempts and dead ends along the way are part of the plot.
- **The ending is not a recap.** End with a thought or an image worth taking away, or with a bridge to the next question. Summarize only to set up the next step ("if X and Y already feel natural, what follows will be easy"), never as the ritual "so, in this chapter we learned…".

### Terms and formulas

- **The phenomenon first, then its name:** "this number inside the neuron is called the *activation* of that neuron". Flag jargon as jargon ("here's another bit of jargon") and, where possible, explain where the name comes from.
- **Nothing superfluous.** Grant asks that every movement on the screen be deliberate, with an identifiable purpose. The same rule applies here to terms, notation and figures: if it won't be needed later, don't introduce it.
- **Read a formula out in words the first time it appears**, symbol by symbol: "this vertical bar means 'given that'". When the formula comes back a few pages later, remind the reader how to read it.
- **Build a big formula piece by piece**, one sentence per piece. At the end, show that the whole thing is a compact record of what the reader already understands: "That's it. That's all it's saying."
- **Explain a parameter through its effect:** "when T is larger, more weight is given to lower values".
- **Don't ask the reader to memorize.** Give a picture from which the formula can be rebuilt.
- **Call heavy notation heavy** ("tracking all these indices takes a lot of effort") and offer relief right away — matrix notation, for example.

### Voice

- Conversational but precise: a smart friend at the whiteboard, not a textbook and not a lecturer. "We" when we build together, "you" when the reader should do or notice something, "I" for personal opinions and admissions.
- **Pauses to think.** Every major section has a point where the reader tries it first: "Before reading on, try to answer: …". The answer comes right below, not at the end of the book.
- **Voice the objection before the reader does:** "on the surface, this may not seem particularly impressive", "you might reasonably ask…".
- **Admit difficulty out loud:** "that's a lot to handle", "this seems overly complicated… and, yeah, it is!". Someone who is struggling needs to hear that this is normal.
- **Tie awe to a concrete fact** rather than handing out epithets like "powerful" and "elegant" out of nowhere. Exclamation marks are rare — only when the moment has earned one.
- **Rhythm:** alternate long explanatory sentences with short punchy ones. One thought per paragraph; next to a figure, a paragraph can be a single sentence. Write reasoning as connected prose; keep lists for enumerations like the steps of an algorithm.
- If the text is in Russian, write natural Russian rather than calques of the English videos: no «давайте» in every paragraph. The phrases in this file are examples of moves, not templates to copy.

### Honesty

- **Scientific rigor.** The finished text must meet the standard of mathematical and scientific correctness expected of an article in a Q1 journal. Verify claims, derivations, citations, and reported results, and state the assumptions and limits that affect each conclusion.
- **Write out every step.** A step obvious to the writer is often invisible to the reader. Every claim on the page comes with what makes it checkable there: the derivation, each intermediate step, or the count or computation behind a number. A claim stated without its steps ("the denominator is the numerator plus the spread within the groups") is a gap, even when it is true. Shortening removes a claim together with its steps, never the steps alone. Before handing over a text, reread each claim and ask what the reader would need to check it.
- **Call every simplification a simplification:** "for the sake of simplicity, we will pretend that…", "which is admittedly kind of an arbitrary choice", "we won't go into the details here".
- **Name the limits of an analogy:** "sort of analogous to neurons in the brain — though by no means identical; it's a lot like the difference between a bird and an airplane".
- **Present a design idea as a hope to be checked later:** "the hope is that each neuron in the second layer picks up on a little edge". If the check shows something else, say so plainly: often that's the most interesting place in the chapter.
- **Move details the main line can do without** into footnotes, sidebars or an appendix. The line stays unbroken, and the curious reader still gets everything needed to work it out on their own.
- **Say where to focus:** which details matter and which can be skipped without loss.

### A book is not a video

Grant warns against pattern-matching from creators outside your genre. Carry over principles, not techniques:

- animation → a figure or a sequence of figures; for each key idea, ask what picture would make it clear;
- on-screen highlighting → the text says explicitly where to look in the figure;
- "pause the video" → a question in the text with the answer below;
- a concrete example → in code, a small run on concrete numbers, with its output, before the general function.

### The reader

Write for one specific reader and keep in mind at all times what they already know and what they don't. Who that reader is hasn't been decided yet: before the first chapter, ask the author and record it here.

### Section checklist

Before calling a section done, check:

1. What question does the section ask — and was it asked before it was answered?
2. Is there a concrete example with numbers before the general case?
3. Is every term introduced after the thing it names? Is every formula read out in words?
4. Where does the reader stop to think on their own?
5. Are all simplifications and the limits of all analogies named?
6. No "obviously", "trivially", "it is easy to see", "it is not hard to show"? "Simply" and "just" are allowed only after an explanation, to cut it down to size ("a neuron is just a thing that holds a number"), never in place of one.
7. How does the section end — with a thought, an image or a question rather than a recap?
8. Is the reader left feeling they could have figured this out themselves?
9. Is every detail written out: every claim with its derivation or computation, no intermediate step left for the reader to supply?

### Sources

- Grant's advice to explainers: [3blue1brown.com/contact](https://www.3blue1brown.com/contact) (key points of the 2021 video) and the transcripts of the Summer of Math Exposition 2021 [announcement](https://rosetta.to/u/3blue1brown/make-math-videos-summer-of-math-exposition-announcement) and [results](https://rosetta.to/u/3blue1brown/2021-summer-of-math-exposition-results) videos.
- Lessons the style was checked against: [neural networks](https://www.3blue1brown.com/lessons/neural-networks), [GPT](https://www.3blue1brown.com/lessons/gpt), [Bayes' theorem](https://www.3blue1brown.com/lessons/bayes-theorem).
