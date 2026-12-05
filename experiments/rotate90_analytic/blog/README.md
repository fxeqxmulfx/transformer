# Field Notes

Field Notes is built with React, TypeScript and Vite. To reproduce the GitHub Pages build, use Node.js 24 and run these commands from the repository root.

```sh
cd experiments/rotate90_analytic/blog
npm ci
npm test
npm run build
```

`npm test` checks the core transitions and store subscriptions with Vitest.
`npm run build` type-checks the app and writes the static site to `dist/`.
From the same directory, run `npm run preview` to serve the build or `npm run dev` to work on the site with live updates.

Vite bundles the Lean, Rust and Markdown files linked by the articles. When an article imports a repository file outside the blog, include its path in both the sparse checkout and the push filters in the [Pages workflow](../../../.github/workflows/field-notes.yml).

## State and effects

```text
button or browser history
                │ typed Message
                ▼
             store.send
                │ transition(state, message)
                ▼
           next snapshot
          ┌─────┴─────┐
          ▼           ▼
        React      history
```

- `src/core.ts` contains the navigation state, messages and pure transition.
- `src/store.ts` applies transitions through a vanilla Zustand store. A consumer can subscribe without importing React or a browser API.
- `src/browser.ts` adapts the address bar. Browser navigation enters through the same message path as button clicks.
- React views and article figures subscribe to their own slices of the same Zustand store. Each control sends a typed message to the core.
- Edit `src/articles.ts` to add or revise a note. Article links use hash routes, which work on a static server without rewrite rules.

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
