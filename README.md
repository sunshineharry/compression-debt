# compression-debt

Code and records behind *Knowledge compression and reuse in AI and human contributions to mathematics*: the written and
unfolded lengths of the theorems of Mathlib, of OpenAI's release and of human-led Lean projects, the coordinates of
compression and the compression debt, which theorems each group of authors calls, and how far the main theorems they write
lie from them. Every input is frozen in one state: what can be downloaded is recorded here by address and pinned commit,
what cannot be downloaded again in the same state is recorded here as it was, and everything else is computed by the code.
Whoever runs it, whenever, gets the same numbers.

## Layout

```
data/
  records/                 what can be neither downloaded nor computed
    sources/                 where each original comes from, pinned
    annotations/             the language model's zero-shot judgments, with their prompts
    census.tsv               the census: every repository, where it stops and why, the judgments made at the census
  downloads/               the originals named in sources/ (not tracked)
  tables/                  what the code measures in the originals (not tracked)
  results/                 what the analysis computes from the tables: our run (tracked)
ctd/
  fetch/                   downloads the originals
  measure/                 reads the Lean code and writes the tables
  analysis/                computes the paper's numbers from the tables, in the paper's four parts:
    samples/                 the samples (Methods, Supplementary Tables S3 and S6)
    coordinates/             lengths and coordinates (Table 1, Fig. 1, Appendices A and B)
    called/                  the theorems called (Figs. 2 and 3, Table S2, Appendices C to F)
    written/                 the main theorems written (Figs. 4 and 5, Tables S4 and S5, Appendices G to I)
  statistics.py            weighted quantiles and block bootstrap intervals, shared by the four parts
  tables.py                the measured tables: one schema per table, the only place their columns are named
```

## Records

`sources/` pins every original:

| File | What it pins |
| --- | --- |
| `sources.toml` | Mathlib (measured commit); OpenAI's release (measured commit, and its latest commit at the time of analysis, to which its revisions are read); the day the pull requests were retrieved and the AI label; the census lists and searches |
| `lean_toolchains.tsv` | every Lean toolchain in use, with the lean4 commit its release was built from |
| `mathlib_pull_requests.tsv` | Mathlib's pull requests as GitHub reported them on the day of retrieval: author, creation, closing and merge times, whether bors merged it, the AI label |

`census.tsv` has one row per repository of the census frame (26,602): where it was found, the round, the step of
Supplementary Table S6 at which it stops and the reason. It also records the judgments made at the census: the first-round
hand label of the 1,524 repositories read then (`first_round_label`), the date of the first commit attributed to AI in the
repository's history (`first_ai_commit`) and whether reading the history showed that attribution to be false
(`false_ai_attribution`), and for the 255 census projects the measured commit, the directory of the Lake project, the date of
the first commit (`first_commit`) and whether the lead is a verified professional mathematician or an author with documented
research experience whose position cannot be verified (`lead`). The samples follow from these columns
(`ctd/analysis/samples/census.py`).

`annotations/` holds the results of the steps a language model performed, DeepSeek V4.1 Flash, zero-shot, with the prompt in
each folder's `prompt.md`: research level (`research_level/result.tsv` for the frame after hand checking,
`research_level/first_round.tsv` for the model's labels on the repositories read by hand in the first round, from which its
recall is computed), field (`field/`) and main theorems (`main_results/`).

## Reproduce

`uv sync` installs the pinned environment: Python 3.13 and the packages of `uv.lock`. Each stage is one command; `--work <dir>` sets the directory that holds
`downloads/`, `tables/` and `results/` (default: `data/` of this repository). `data/records/` is always read from the
repository.

```
uv run python -m ctd.fetch                      # 1. download the originals
uv run python -m ctd.measure                    # 2. build and measure them, write the tables
uv run python -m ctd.analysis                   # 3. compute every number of the paper into results/
```

### 1. Download (`ctd.fetch`, network)

A download follows the records and looks nothing up by version name, branch or rule. Needs `git` and `lake` of the Lean
toolchain of the measured Mathlib on the path. Steps:

| Step | What is fetched | Pinned by |
| --- | --- | --- |
| `toolchains` | the Lean releases in use (`--toolchain` or, after `projects`, `--repo` to take some) | `lean_toolchains.tsv`, checked against `lean --version` |
| `mathlib` | Mathlib with its whole history and the official build cache of the measured commit | `sources.toml` |
| `openai` | OpenAI's release with its whole history | `sources.toml` (measured and latest commits) |
| `projects` | each census project with a proved main theorem (`--repo <owner/name>` for single ones) | `census.tsv` |

### 2. Measure (`ctd.measure`)

`python -m ctd.measure <step>`; default: every step. The tables are described in `ctd/tables.py`.

| Step | Reads | Writes |
| --- | --- | --- |
| `mathlib` | the measured Mathlib and its build cache: export of every constant, `.ilean` files, sources | `results`, `declarations`, `written_names`, `module_imports` |
| `mathlib_history` | Mathlib's history up to the measured commit; the pull requests of the record | `mathlib_entries` (introducing commit, time, pull request, authors), `mathlib_prs` |
| `mathlib_headers` | the measured Mathlib's sources and `.ilean` files; `git blame` | `declaration_headers` (keyword, `simp`, names in the statement), `mathlib_blame` |
| `mathlib_revisions` | Mathlib's history at each theorem's entry, 23, 182, 365, 730 days later and the measured commit | `mathlib_revisions` |
| `openai_build` | the release's own Lake project at the pinned commit, its main results' import closures compiled against the Mathlib cache (`--batches` compiles some batches, to share the work out over machines) | the build under `downloads/` |
| `openai` | the compiled release, in batches of one area; the import lines of its modules, read from the source | `results`, `declarations`, `written_names`, `module_imports` |
| `openai_headers` | the compiled release's `.ilean` files and sources | `declaration_headers` |
| `openai_revisions` | the release's history: each theorem of the measured commit in the commit that added it and at the latest commit | `openai_revisions` |
| `projects` | the census projects with a main theorem, each compiled in a temporary copy with the toolchain it pins, the Lake dependencies its own `lake-manifest.json` names (at their commits) and the Mathlib cache of its version | `results`, `declarations`, `written_names` |
| `project_versions` | each measured project's checkout: the toolchain it pins and the date of its measured commit | `projects` |

A project is compiled in five steps: its pinned toolchain is put first on the path; the official cache of its Mathlib
version is fetched into `downloads/lean/mathlib/cache` (shared) and `lake build` compiles its default targets; the files the
default target leaves out are compiled in import order (an imported module of another package without a compiled file is
built by Lake); the constants are exported (modules that declare the same name are exported apart); the project's tables are
written at once. A few projects build C code and need the system's development headers (for example `libncurses-dev`).

### 3. Analyse (`ctd.analysis`, offline)

Reads `tables/` and `data/records/` and writes `results/`: the tables of the paper as TSV (Table 1 and Supplementary Tables
S1 to S6), `results.json` with every other number that the paper reports, grouped as the paper is, at the precision the paper
prints, and the points of Fig. 3 and Fig. 5(a). `--graphs N` sets the random graphs per null model (default 1,000; 0 skips
them). One seed fixes every bootstrap (2,000 replicates), subsample and random graph; with the pinned environment of
`uv.lock` the results are the same at every run.

| Part of the paper | Module |
| --- | --- |
| Methods, samples; Tables S3 and S6 | `samples/` |
| Table 1, Fig. 1, Table S1, Appendices A and B | `coordinates/examples.py`, `coordinates/correlations.py` |
| Fig. 2, Fig. S3 | `called/association.py` |
| Table S2, Appendix D | `called/robustness.py` |
| Fig. 3 | `called/positions.py` |
| The release at the size of the human projects (Fig. 3, Appendices E and F) | `called/equal_size.py` |
| Appendices E and F, Fig. S4 | `called/overlap.py`, `called/nulls/overlap.py` |
| Appendix C, Fig. 2(b) gray | `called/nulls/calls.py`, `called/nulls/acyclic.py` |
| Fig. 4(d), Table S4, Appendix G | `written/comparison/displacement.py` |
| Table S5, matching | `written/comparison/ratio.py` |
| Fig. 4(c), (e); lengths in the text | `written/comparison/lengths.py` |
| Appendix H | `written/comparison/support.py` |
| Fig. 5 | `written/shortening/` |
| Appendix I, Fig. S6 | `written/capacity.py` |

## Lengths

Every length is a count of the tokens written in the source, with one tokenizer. The lengths of the analysis are |S|w,
|P|w (the whole development, Eq. written), |S|u and |P|u of the measured versions, and the bare proof |P|b. Fig. 5(a)
compares the bare proof together with the helper lemmas of its file that only it calls, in a project and in Mathlib.
Fig. 5(b), (c) and the release's revisions compare bare proofs at several moments of the history: earlier versions cannot
all be compiled, so at every moment, the measured one included, the theorem is read from the source text.

## Results

`data/results/` is our run of this code on our measured tables. Running the analysis again writes over it; `git diff
data/results` then shows where a run differs from ours.

## Resources

Our run used Colab CPU machines (8 cores and 50 GB, or 2 cores and 12 GB) and a machine with 12 cores and 27 GB. Only the
download step and the compilation of a project (its toolchain, Mathlib cache and Lake dependencies) use the network.

| Step | Machine | Time |
| --- | --- | --- |
| Mathlib: export and measurement; headers | 8 cores, 50 GB | 7 minutes; 12 minutes |
| Mathlib: history; revisions | 8 cores, 50 GB | 6 minutes together |
| Release: build of the 26 batches | four machines of 8 cores and 50 GB (five Lean processes of about 7 GB) | 3.5 to 5.6 hours each, 19 machine-hours in all |
| Release: measurement; headers; revisions | 8 cores, 50 GB | 2.9 hours; 4 minutes; 10 minutes |
| Human projects (110) | 2 cores and 12 GB, or 8 cores and 50 GB | 2 minutes to 1.6 hours each (median 12 minutes on 2 cores), 28 machine-hours in all |
| Analysis with 1,000 random graphs per null model | 12 cores, 27 GB; 8 cores, 50 GB | 40 minutes; 2.1 hours |
