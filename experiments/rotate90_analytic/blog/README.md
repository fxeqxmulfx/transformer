# Field Notes

Field Notes uses Marko 6 and Marko Run’s static adapter. Each article and topic has its own HTML file, including the text, tables, default figures and navigation links. The journal and articles can be read with JavaScript disabled.

From the repository root, use Node.js 24 and run:

```sh
cd experiments/rotate90_analytic/blog
npm ci
npm test
npm run build
npm run preview
```

Open `/transformer/` on the preview server. The Pages workflow uploads `dist/public/`. For example, `notes/capri-four-bit-training/index.html` serves `/transformer/notes/capri-four-bit-training/`. The old `#/notes/capri-nvfp4` and `#/notes/capri-four-bit-training` bookmarks redirect there when JavaScript is enabled. To host at a different prefix, set `BASE_URL` when building and pass that same base to the preview server. Set `VITE_SITE_URL` to the public site URL, including its prefix and trailing slash, to change the canonical links.

Run `npm run dev` for live development at the domain root. The production build crawls the journal links, checks the TypeScript and Marko templates, verifies that each indexed page contains HTML, and resolves all local links against the deployment prefix.

## Article content and interactions

Edit the typed article data in `src/` and register new notes in `src/articles.ts`. Routes under `src/routes/` render the journal, topic lists and reader with native links. The article figures under `src/figures/` render at build time. Marko loads their interactive code on the pages that use them.

Each interactive page initializes a shared vanilla Zustand store from its static route. Controls send typed messages to the pure transition in `src/core.ts`. The `store-slice` tag subscribes to the part of the state a figure displays and releases that subscription on disposal. Browser effects, including fetching the optional division snapshot, live in `src/browser.ts`.

Vite bundles the linked Lean, Rust and Markdown sources. When a new article imports a repository file outside the blog, include its path in both the sparse checkout and push filters in the [Pages workflow](../../../.github/workflows/field-notes.yml).

The mask graph and scale comparison read the versioned
`src/embedding-grid.csv` snapshot. It contains all 36,864 mask summaries
from the completed width-32 ReLU sweep, with a 1,000-update cap. The
production build is a static frontend and can be hosted on GitHub Pages.

To refresh the snapshot explicitly, run `./snapshot-embedding-grid.sh`
with SQLite installed and the exported database in `../runs/`. The
script also accepts a database path as its first argument. Commit the
updated CSV with the frontend so both the build and the deployed page
have their data in a fresh checkout.

The Capri-Milli attention model graph reads a local snapshot of the
20,736 completed division runs. Generate it from the repository root
with the Rust summary tool.

```sh
mkdir -p experiments/rotate90_analytic/blog/public
cargo run --manifest-path experiments/capri/Cargo.toml --release --locked --offline \
  --example milli_division_summary -- experiments/capri/runs/milli-division-1k --field-notes \
  > experiments/rotate90_analytic/blog/public/milli-division-results.json
```

The snapshot is keyed by depth, seed, and mask. Each value gives the
peak number of correct answers, the first perfect step when reached,
and whether the run used CPU.

The Dirichlet-clocks article reads the versioned `src/dirichlet-runs.json`
snapshot of the Capri-Micro v2 hold cohort (W128/D1/H128, ten seeds). The
cohort's checkpoints and curves are in `experiments/capri_micro_v2/runs/hold`,
which is not versioned. Regenerate the snapshot from that experiment's
directory with its Rust tool and commit it with the article.

```sh
cd experiments/capri_micro_v2
cargo build --release
target/release/capri-micro-v2 figures 128 1 128 runs/hold ../rotate90_analytic/blog/src/dirichlet-runs.json
```

## Translations

An article can have translations. English stays at `/notes/<id>/`; a translation is served at `/notes/<id>/<lang>/` and has the hash route `#/notes/<id>/<lang>`. The supported languages, the reader's own words (byline, navigation, language switch) and the number formats of each language are in `src/i18n.ts`. A translation is a separate article object with the same id, sections, figures, sources and tables as the original; register it under the original's id in `translations` in `src/articles.ts`. The reader then shows a language switch, and every version links the others with `hreflang`.

The Dirichlet-clocks article is translated. Its measured numbers are computed once in `src/dirichlet-facts.ts` and formatted per language. Its figure texts are in `src/figures/dirichlet-text.ts`, one `DirichletText` per language. `src/translations.test.ts` checks that each translation keeps the original's structure, has no untranslated paragraphs and fills every figure readout. French text is written with plain spaces; `frenchSpacing` in `src/i18n.ts` puts in the no-break spaces before : ; ? ! % and inside « », and the tests check that none is missing.

To add a language, add its code to `languages` in `src/i18n.ts` with its name, reader words and decimal separator; write the article object and the figure texts for it; and add its number formats to `src/translations.test.ts`.
