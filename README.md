# compression-debt

Code and records behind the paper's measurement of compression debt in machine-written and human-written formal
mathematics (Lean 4, Mathlib) and, as a supplementary application, in research code (PyTorch). Everything that can be
downloaded is only recorded here by address and version; everything that can be computed is rebuilt by the code.

## Layout

```
README.md
LICENSE
data/
  records/                 what cannot be downloaded or computed
    sources.toml             where each original comes from, with version
    census.tsv               every repository of the census: the step of Table 1 where it stops, and why
    annotations/
      research_level/        prompt.md, result.tsv: is the repository's goal a research result
      field/                 prompt.md, result.tsv: field of the main result of each census project
      main_results/          prompt.md, result.tsv: goals and declarations of each project's main results
  downloads/               the originals named in sources.toml (not tracked)
    lean/{mathlib, openai, projects}
    pytorch/{repos, libraries}
  tables/                  tables measured from the originals (not tracked)
  results/                 numbers and tables computed from the tables (not tracked)
ctd/
  fetch/                   downloads the originals
  measure/{lean, pytorch}/ reads Lean code and PyTorch code and writes the tables
  analysis/{shape, use}/   computes the results of the paper from the tables
```

## Records

- `sources.toml` lists the original data: the Lean version, Mathlib at commit `d13f23b` with its build cache and full
  git history, the OpenAI release at commit `1581d4c`, the Mathlib pull requests with the AI label, the census search
  and its seven public lists, the computer-vision conferences and the PyTorch libraries. Each entry names its folder
  under `data/downloads/`.
- `census.tsv` is the full sample list. It has one row per repository of the census frame, the row of Table 1 where the
  repository stops (`step`) and the reason (`reason`), in the wording of Table 1. The 255 census projects also carry the
  measured commit, the Lean toolchain, the directory of the Lake project inside the repository (`project_directory`), the version date and the sample they belong to (`primary`, `extended` or
  `full`; each sample contains the previous ones).
- `annotations/` holds the results of the three steps that a language model performed: research level, field, and
  main results. We ran DeepSeek V4.1 Flash zero-shot with the prompt in `prompt.md` and then checked the output by hand.
  `result.tsv` is the final, checked version used in the paper.

## Reproduce

`uv sync` installs the pinned environment. Each stage is one command; `--work <dir>` sets the directory that holds
`downloads/`, `tables/` and `results/` (default: `data/` of this repository). `data/records/` is always read from the
repository. Write large outputs to a disk with room for the Mathlib build cache, the exported constants and the project
checkouts (hundreds of GB for the whole census).

```
uv run python -m ctd.fetch                      # 1. download the originals named in sources.toml and census.tsv
uv run python -m ctd.measure --build <release>  # 2. measure them and write the hand-off tables
uv run python -m ctd.analysis                   # 3. compute every number of the paper into results/
```

### 1. Download (`ctd.fetch`, network)

Everything that is downloaded is pinned in `data/records` to an identifier that does not change; a download follows the record
and does not look anything up by version name, branch or rule. Needs `git`, `lake` with the Lean toolchain of the Mathlib commit on the
path (see `sources.toml`) and, for the pull requests, a GitHub token in `GITHUB_TOKEN`. Steps can be named (`toolchains`, `mathlib`,
`openai`, `projects`, `pull_requests`, `computer_vision`); `projects --repo <owner/name>` takes single projects. A download that fails is
logged and skipped.

| Step | What is fetched | Pinned by |
| --- | --- | --- |
| `toolchains` | the Lean release of every toolchain in use | `lean_toolchains.tsv`: the lean4 commit, checked against `lean --version` |
| `mathlib` | Mathlib with its whole history, its official build cache | commit in `sources.toml` |
| `openai` | the OpenAI release, read with `git archive` | commit in `sources.toml` |
| `projects` | each census project | measured commit in `census.tsv`; its Lake dependencies are in `lake_dependencies.tsv` and are checked after the build |
| `pull_requests` | Mathlib's pull requests from the GitHub API | the numbers in `mathlib_pull_requests.tsv` |
| `computer_vision` | the papers' repositories and the public libraries | `cv_repos.tsv` (repository and commit); `sources.toml` and `pytorch_library_files.tsv` (version, SHA-256 or commit) |

### 2. Measure (`ctd.measure`)

`python -m ctd.measure <step>` with the steps `mathlib`, `mathlib_history`, `openai`, `projects`, `computer_vision`
(default: all). Each Lean step builds the exporter `ctd/measure/lean/ShapeExport.lean` once per toolchain (a native program;
interpreting it is far too slow), exports every constant of the compiled library, reads the `.ilean` files and the sources
and writes the tables `results`, `declarations`, `written_names`, `module_imports` to `tables/`.

- **Mathlib** (`mathlib`) uses the checkout and the build cache of `downloads/lean/mathlib/`; nothing is compiled.
  `mathlib_history` reads the git history up to the commit `history_commit` of `sources.toml` and writes
  `mathlib_entries`, `mathlib_prs` and `pull_request_results`; the declarations that moved between files are listed in
  `data/records/moved_declarations.tsv` and the per-pull-request counts of declarations in `pull_request_results.tsv`.
- **OpenAI release** (`openai --build <dir>`) reads a compiled release: build it once against Mathlib at the paper's commit
  and pass its `lib/lean` parent. It is exported in batches of main results of one area (closure of at most 2,500
  modules), one batch at a time. `--reuse-export` skips an export already on disk.
- **Human projects** (`projects`, `projects --repo <owner/name>`) compiles every census project with a proved main result (the full sample) itself, in a
  temporary copy of its checkout:
  1. the Lean toolchain the project pins (`lean-toolchain`, a release or a nightly), as `ctd.fetch toolchains` downloaded it, is put
     first on the path;
  2. the official build cache of the project's Mathlib version is fetched into `downloads/lean/mathlib/cache` (shared between
     projects); then `lake build` compiles the project's default targets;
  3. the files the default target leaves out are compiled in import order into the same build directory; the modules
     of other packages they import that have no compiled file yet are built by Lake (this is what happens for an old Mathlib
     version whose cache is no longer online: only the imported modules are built, never the whole library);
  4. the constants are exported; modules that define the same name cannot be imported together, so a conflict moves the
     named module out of its group and exports it alone;
  5. the tables of the project are written at once, so a long run keeps what it has measured. The temporary copy is removed.

  A few projects depend on packages that build C code: they need the system's development headers, for example
  `libncurses-dev` (the `ncurses.h` that the `lcurses` package of `busybeaver` includes).

  `--index <dir>` instead reads projects that were compiled elsewhere (one folder per `<owner>__<repo>` with `manifest.json`,
  `ilean/`, `export.jsonl`, `decls.parquet`, `edges.parquet`).

### 3. Analyse (`ctd.analysis`, offline)

Needs nothing but `tables/` and `data/records/`: `results/results.json` holds every number of the paper, `table_samples.tsv`
and `table_robustness.tsv` its Tables 2 and S1. `--graphs N` sets the random graphs per null model (default 1000, `0` skips
the null models). The bootstrap intervals and random graphs depend on the pinned versions of numpy, pandas and scipy in
`uv.lock`; the random graphs take about an hour on 7 cores.

### Resources

| Step | Memory | Time | Network |
| --- | --- | --- | --- |
| Mathlib export and measurement | about 12 GB peak | about 1 hour | none (after download) |
| OpenAI release, per batch | about 5 GB, 26 batches | about 3 hours | none |
| One human project | 3 to 8 GB for `lake build` and the export | 10 minutes to 1 hour | GitHub releases (toolchain), Mathlib cache, the project's own dependencies |
| Analysis without random graphs | about 4 GB | minutes | none |

A machine with 24 GB runs one step at a time. Compiling every project of the census takes many hours; the Mathlib cache
of one Mathlib version is several GB, and versions share the files that did not change.
