<div align="center">

# Knowledge compression and reuse in AI and human contributions to mathematics

**Yunkun He**<sup>1\*</sup>, **Hankun Jiang**<sup>2\*</sup>, **Junliu Jiang**<sup>1</sup>, **Xiaoyang Zhang**<sup>3</sup>, **Alec Kirkley**<sup>4†</sup>

<sup>1</sup>School of Governance and Policy Science, CUHK &nbsp;·&nbsp;
<sup>2</sup>Department of Information Engineering, CUHK<br>
<sup>3</sup>Hong Kong Institute for Humanities and Social Sciences, HKU &nbsp;·&nbsp;
<sup>4</sup>School of Computing and Data Science, HKU<br>
<sub>\*Co-first authors &nbsp;·&nbsp; †Corresponding author (`akirkley@hku.hk`)</sub>

<p>
  <a href="https://sunshineharry.github.io/compression-debt/"><img src="https://img.shields.io/badge/Project-Page-1B4F72?style=flat-square" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.04372"><img src="https://img.shields.io/badge/arXiv-2612.04372-B31B1B?style=flat-square" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2E7D32?style=flat-square" alt="License: MIT"></a>
</p>

</div>

## Overview

Science advances cumulatively only when new results are compressed into definitions and lemmas that later work can reuse. Using Lean's **Mathlib** library—where every dependency between declarations is enforced by the compiler—we measure three coordinates of knowledge compression from written and unfolded token lengths: **conceptual compression** $`C = \ln(|S|_{\mathrm{u}} / |S|_{\mathrm{w}})`$, **technical compression** $`T = \ln(|P|_{\mathrm{u}} / |P|_{\mathrm{w}})`$, and **deductive compression** $`D = \ln(|P|_{\mathrm{w}} / |S|_{\mathrm{w}})`$, together with the **compression debt** $`\delta = D - T`$.

Comparing all **156,126** theorems in Mathlib, **192** main theorems in OpenAI's AI-authored release, and the main theorems of **51** human-led Lean projects (**110** in the full sample), we find a sharp gap between how AI uses and contributes to cumulative mathematical knowledge:

- **Higher compression debt lowers reuse:** Holding statement length and unfolded proof length fixed, each doubling of written proof length lowers the odds of being called in later work by **7%** for Mathlib contributors, **6%** for AI authors, and **12%** for human authors.
- **Similar reuse when taking from the library:** Conditioning on theorem length, AI authors call Mathlib theorems with the same compression debt as human authors (residual difference $+0.14$, 95% CI $[-0.10, 0.51]$).
- **Far higher compression debt when giving back:** AI main theorems carry a displacement of $\Delta\delta = +4.15$ $[2.75, 5.83]$ relative to human main theorems, with written proofs roughly **20×** longer for statements of similar length in the same field (and **7×** longer at equal unfolded statement and proof length). **93%** of supporting declarations in AI developments serve only a single main theorem.
- **Review and maintenance do not close the gap:** Historical maintenance shortens Mathlib proofs by roughly **3% per year** ($\delta$ lowered by $0.13$ over a median of 2.6 years; entry review lowers $\delta$ by $0.68$), far too slow to bridge the gap between AI and human contributions (~**100 years** for the 20× ratio; at least **55 years** even for the 7× ratio).

<p align="center">
  <img src="assets/fig4_results.png" alt="Compression debt of main theorems written by AI and human authors" width="100%">
</p>
<p align="center">
  <em><strong>Figure 4 from the paper.</strong> Main theorems of AI authors (orange), human authors (blue), and Mathlib (gray) in compression space (A, B); written proof length of single AI main theorems vs. entire human projects (C); AI-to-human written proof length ratios across controls (D); and median written proof lengths showing that the gap lies in supporting lemmas rather than bare proofs (E).</em>
</p>

---

## Reproducibility

This repository contains the complete code and frozen records behind the paper. Every input is frozen in one state: what can be downloaded is recorded here by address and pinned commit, what cannot be downloaded again in the same state is recorded here as it was, and everything else is computed deterministically by the code.

## Requirements

- Linux on x86_64 (the Lean releases downloaded are the Linux x86_64 builds; the analysis runs its workers in processes).
- [uv](https://docs.astral.sh/uv/): `uv sync` installs Python 3.13 and the exact packages of `uv.lock`. The bootstrap
  intervals and random graphs are reproduced exactly only with these versions.
- `git` 2.31 or later, and `tar` with `zstd` support.
- No Lean installation: `ctd.fetch toolchains` downloads every pinned Lean release into `downloads/lean/toolchains/`, and
  each build puts the toolchain it pins first on the path (elan is not needed).

## Layout

```
data/
  records/                 frozen inputs that can be neither downloaded nor computed
    sources/                 upstream platform snapshots and pinned versions
      sources.toml             pinned repository URLs, commits and search queries
      lean_toolchains.tsv      every Lean 4 toolchain in use and its lean4 build commit
      mathlib_pull_requests.tsv  Mathlib pull requests as frozen on the retrieval date
    census/                  human-led project census, measured samples and zero-shot prompts
      census.tsv               PRISMA census frame (26,602 repositories: source, round, step, reason, census judgments)
      first_round.tsv          first-pass language-model labels on the 1,524 first-round repositories read by hand
      human_projects.tsv       the 110 measured human projects (commit, directory, sample tier, MSC class)
      human_main_theorems.tsv  proved main theorem declarations of the 110 projects (321 goals -> 317 theorems)
      prompts/                 four modular zero-shot I/O specifications (01..04)
  downloads/               the originals named in records/ (not tracked)
  tables/                  what the code measures in the originals (not tracked)
  results/                 what the analysis computes from the tables: our run (tracked)
ctd/
  workdir.py               the directory layout above
  records.py               the only reader of data/records/: census, samples, main theorems and their weights
  tables.py                the hand-off tables: one schema per table, checked on every read and write
  fields.py                field groups of Mathlib directories, release areas and MSC classes
  statistics.py            weighted quantiles, block bootstrap, named random streams, p values
  fetch/                   stage 1: download the originals
  measure/                 stage 2: compile and measure them, write the tables
  analysis/                stage 3: every number of the paper from the tables
    metrics.py               coordinates and the written proof length of a development (Eqs. written, coordinates)
    data.py                  everything the analysis reads, loaded once: samples, development graphs, calls
    describe.py              census (Table S6), samples (Table S3), worked examples (Table 1, Table S1), correlations
    called/                  the theorems called: association (Fig. 2, Table S2), comparison (Fig. 3), null models
    written/                 the main theorems written: comparison (Fig. 4, Tables S4, S5), revisions (Fig. 5)
    capacity.py              review capacity of Mathlib (Appendix I, Fig. S5)
    results.py               rounds and writes results/
```

The analysis is layered: `results` uses the four parts (`describe`, `called`, `written`, `capacity`), which never import
one another and read only `data`; `data` alone reads `records` and `tables`. `.importlinter` enforces these contracts.

## Records

`data/records/` is split into two orthogonal directories (`sources/` and `census/`, read only through `ctd/records.py`):

| Path | Contents |
| --- | --- |
| `sources/sources.toml` | Mathlib (measured commit); OpenAI's release (measured commit, and its latest commit at the time of analysis, to which its revisions are read); the day the pull requests were retrieved and the AI label; the census lists and GitHub search queries |
| `sources/lean_toolchains.tsv` | the 60 Lean 4 toolchains in use, each with the `lean4` commit its official release was built from |
| `sources/mathlib_pull_requests.tsv` | Mathlib's pull requests (24,945) as GitHub reported them on the retrieval date: author, creation, closing and merge times, whether bors merged it, and the AI label |
| `census/census.tsv` | one row per repository of the PRISMA search frame (26,602): where it was found (`source`), the round (`round`), the step of Supplementary Table S6 at which it stops (`step`), why (`reason`: `26,602 -> 13,232 -> 255 -> 237 -> 110 -> 51`), and the census judgments (first-round hand label, first commit attributed to AI and false-positive flag, first commit date and verified lead of the 255 census projects) |
| `census/first_round.tsv` | the language model's zero-shot first-pass research-level labels (`repo`, `label`) on the 1,524 first-round repositories read by hand, from which first-pass recall is computed |
| `census/human_projects.tsv` | the 110 projects with a proved main theorem: pinned `commit`, Lake `project_directory`, nested `sample` tier (`primary` 51, `full` +59 = 110), and two-digit `msc` class |
| `census/human_main_theorems.tsv` | the 321 proved main-theorem goal rows (`repo`, `goal`, `declaration`) of the 110 projects; a declaration proving multiple goals counts once with their summed weight (317 unique main theorems: 110 primary, 317 full) |
| `census/prompts/` | four outcome-blind zero-shot I/O specifications (`DeepSeek V4.1 Flash`: exact input schema, prompt, output routing, and target column): `01_research_level.md`, `02_readme_authorship.md`, `03_main_theorems.md`, and `04_field_msc.md` |

## Reproduce

Each stage is one command; `--work <dir>` sets the directory that holds `downloads/`, `tables/` and `results/` (default:
`data/` of this repository); `data/records/` is always read from the repository.

```
uv sync
uv run python -m ctd.fetch                      # 1. download the originals
uv run python -m ctd.measure                    # 2. build and measure them, write the tables
uv run python -m ctd.analysis                   # 3. compute every number of the paper into results/
uv run python -m ctd.analysis --graphs 0        #    the same without the null models (a quicker check)
```

### 1. Download (`ctd.fetch`, network)

A download follows the records and looks nothing up by version name, branch or rule. A failed target does not stop the
others; the command fails at the end, listing them.

| Step | What is fetched | Pinned by |
| --- | --- | --- |
| `projects` | each census project with a proved main theorem (`--repo <owner/name>` for single ones) | `census/human_projects.tsv` |
| `toolchains` | the Lean releases in use (`--toolchain`, or `--repo` for the ones those projects pin) | `sources/lean_toolchains.tsv`, checked against `lean --version` |
| `mathlib` | Mathlib with its whole history and the official build cache of the measured commit | `sources/sources.toml` |
| `openai` | OpenAI's release with its whole history | `sources/sources.toml` (measured and latest commits) |

### 2. Measure (`ctd.measure`)

`python -m ctd.measure <step>`; default: every step. The tables are described in `ctd/tables.py`.

| Step | Reads | Writes |
| --- | --- | --- |
| `mathlib` | the measured Mathlib and its build cache: export of every constant, `.ilean` files, sources | `results`, `declarations`, `written_names`, `module_imports` |
| `mathlib_history` | Mathlib's history up to the measured commit; the pull requests of the record | `mathlib_entries` (introducing commit, time, pull request, authors), `mathlib_prs` |
| `mathlib_headers` | the measured Mathlib's sources and `.ilean` files; `git blame` | `declaration_headers` (keyword, `simp`, names in the statement), `mathlib_blame` |
| `mathlib_revisions` | Mathlib's history at each theorem's entry, 23, 182, 365, 730 days later and the measured commit | `mathlib_revisions` |
| `openai_build` | the release's Lake project at the pinned commit, its main theorems' import closures compiled against the Mathlib cache (`--batches` compiles some batches, to share the work out over machines) | the build under `downloads/` |
| `openai` | the compiled release, in batches of one area; the import lines of its modules | `results`, `declarations`, `written_names`, `module_imports` |
| `openai_revisions` | the release's history: each theorem of the measured commit in the commit that added it and at the latest commit | `openai_revisions` |
| `projects` | the census projects with a main theorem, each compiled in a temporary copy with the toolchain it pins, the Lake dependencies of its own `lake-manifest.json` and the Mathlib cache of its version | `results`, `declarations`, `written_names` |
| `project_versions` | each measured project's checkout: the toolchain it pins and the UTC date of its measured commit | `projects` |

A few projects build C code and need the system's development headers (for example `libncurses-dev`).

### 3. Analyse (`ctd.analysis`, offline)

Reads `tables/` and `data/records/` once and writes `results/`: the tables of the paper as TSV (Table 1 and Supplementary
Tables S1 to S6), `results.json` with every other number the paper reports, grouped as the paper is and rounded to the
digits it prints, and the points of Fig. 3 and Fig. 5(a). `--graphs N` sets the random graphs per null model (default
1,000; 0 skips them). One seed fixes every bootstrap (2,000 replicates), subsample and random graph, each statistic drawing
from its own named stream, so two runs in the environment of `uv.lock` write identical files.

| Part of the paper | Module |
| --- | --- |
| Samples; Tables S3 and S6; Table 1, Fig. 1, Table S1; Appendices A and B | `describe.py` |
| Fig. 2, Fig. S3, Table S2, Appendix D | `called/association.py` |
| Fig. 3; Appendices E and F | `called/comparison.py` |
| Appendix C, Fig. 2(b) (gray), Fig. S4 | `called/nulls.py` |
| Fig. 4, Tables S4 and S5, Appendices G and H | `written/comparison.py` |
| Fig. 5 | `written/revisions.py` |
| Appendix I, Fig. S5 | `capacity.py` |

## Lengths

Every length is a count of the tokens written in the source, with one tokenizer. The lengths of the analysis are |S|w,
|P|w (the whole development, Eq. written: the bare proof and the declarations of the same release, project or Mathlib
commit that the proof reaches through names its author wrote), |S|u and |P|u of the measured versions, and the bare proof
|P|b. Fig. 5(a) compares the bare proof together with the helper lemmas of its file that only it calls, in a project and in
Mathlib. Fig. 5(b), (c) and the release's revisions compare bare proofs at several moments of the history: earlier
versions cannot all be compiled, so at every moment, the measured one included, the theorem is read from the source text.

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
| Release: measurement; revisions | 8 cores, 50 GB | 2.9 hours; 10 minutes |
| Human projects (110) | 2 cores and 12 GB, or 8 cores and 50 GB | 2 minutes to 1.6 hours each (median 12 minutes on 2 cores), 28 machine-hours in all |

The analysis reads 13 million of the 22 million rows of `written_names` (1.8 GB in Arrow: all of Mathlib's, and the
names written by the authors elsewhere) once, and keeps only the graphs and call tables it reduces them to.

## Citation

If you use this framework, data, or code in your work, please cite:

```bibtex
@misc{he2026compression,
  title         = {Knowledge compression and reuse in AI and human contributions to mathematics},
  author        = {He, Yunkun and Jiang, Hankun and Jiang, Junliu and Zhang, Xiaoyang and Kirkley, Alec},
  year          = {2026},
  eprint        = {2612.04372},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.04372}
}
```
