# Public development register

`roadmap.json` is an evidence-linked snapshot. Change it only when a milestone's scope, prerequisites or evidence changes. Verified means integrated and tested for the stated scope. Validation means implemented with verification outstanding. Development means active implementation. Planned means no accepted implementation. Blocked means an explicit prerequisite outside the current work. Counts are derived from entries; they do not estimate project completion.

## Regenerating

Both artefacts are drawn by NEX programs and read only `roadmap.json`. From the repository root:

```sh
nex run art/sketch/atlas_web.nex                           # writes docs/index.html
nex run art/sketch/atlas.nex && mv atlas.png assets/atlas.png   # redraws the README sheet
python3 tests/atlas_check.py --browser                     # independent checks, real Chrome (set CHROME)
```

The generators reject duplicate ids, missing prerequisites, dependency cycles, invalid states, missing criteria or evidence, and verified gates with unfinished prerequisites. CI (`.github/workflows/roadmap.yml`) rebuilds the page and fails if the committed `docs/index.html` differs; `tests/sketch_art.py` fails if `assets/atlas.png` is stale. Go is used only to build the hosted `nex` on that job; the same programs run on the native `nexvm` and draw identical pixels.

## What the page and the sheet show

R-02 is a dependency structure matrix rather than an assigned progress bar. Rows are dependent gates, columns are prerequisites. The diagonal records state by shape; each tick or diamond off the diagonal is one declared direct dependency. Tone encodes depth in the graph, the longest chain is drawn in red chalk and listed, and the bars under the web matrix count direct dependents per gate; all of it is computed from `roadmap.json`. The longest chain is the maximum number of links in the DAG, not a predicted duration.

The page selects any gate to trace its transitive prerequisites and dependents, filters by state, searches, and works without JavaScript except search, filters and tracing. It uses no network API, analytics, remote fonts or package dependencies. The plate and display headings are typeset with the NEX stroke font (`art/sketch/font.nex`), so the SVG has no text elements; headings keep a real text alternative for screen readers and body copy uses the system font.

## Publishing

In repository Settings → Pages, choose Deploy from a branch, `main`, `/docs`. The page is `docs/index.html` with `docs/atlas.css` and `docs/atlas.js`. GitHub Pages is a repository setting; committing these files does not activate it. Once a deployment succeeds, add its public URL to both READMEs; do not claim publication before checking it. CI checks freshness and refuses inconsistent generated files; it does not infer evidence from a passing test or update status on its own.
