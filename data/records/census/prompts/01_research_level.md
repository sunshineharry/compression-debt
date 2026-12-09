# Zero-Shot Block 1: Research-Level Goal Screening

Decides from repository text and file names alone—before any compilation or length measurement—whether a Lean 4 + Mathlib repository aims to formalize a result from the mathematical research literature.

- **Stage in PRISMA funnel:** `Screening` $\to$ `Eligibility` (`13,232` Lean 4 + Mathlib repositories enter).
- **Model & execution:** DeepSeek V4.1 Flash (`deepseek-flash`, thinking `high`), zero-shot, 20 repositories per request.
- **Outcome-blindness:** Only repository metadata and `.lean` file paths are provided; proof text, token lengths, and compression coordinates are never seen.

## 1. Input Schema

Each request consists of the prompt below, `Repositories:`, and up to 20 repository blocks (images and HTML tags stripped, whitespace collapsed):

| Field | Source | Truncation |
| --- | --- | --- |
| `<owner>/<repo>` | GitHub repository slug | Exact |
| `DESCRIPTION` | GitHub repository description | First `300` characters |
| `README` | Root `README` at census snapshot (or `"(none)"`) | First `1,600` characters |
| `LEAN FILES` | Space-separated `.lean` paths (first 15 files) | First `400` characters |

```text
### <owner>/<repo>
DESCRIPTION: <GitHub description, first 300 characters>
README: <README at the census date, first 1,600 characters, or "(none)">
LEAN FILES: <paths of the first 15 .lean files, space-separated, first 400 characters>
```

## 2. Output Schema & Screening Routing

- **Raw output:** One tab-separated line per repository: `<repo>\t<label>\t<short note>`.

| Output condition | Decision | Target file & column | Count |
| --- | --- | --- | ---: |
| `label` is `Y` or `?Y` | **Pass** (research-level goal; advances to human-led authorship checks) | Continues to deterministic Git checks & [Block 2](02_readme_authorship.md) | `5,372` |
| `label` is `N-*` or `?N-*` | **Exclude** (textbook/course, CS verification, general library, competition, unaccepted claim, non-math, AI tool, duplicate, template, misc) | [`data/records/census/census.tsv`](../census.tsv): `step = "Research-level and human-led"`, `reason = "not research level"` | `7,860` |

## 3. Prompt

```text
You are screening GitHub repositories (Lean 4 projects that depend on Mathlib) for a census of
RESEARCH-LEVEL formalizations. Decide for each repository, from its README / description / file names only,
whether the project's goal is to formalize a result FROM THE MATHEMATICAL RESEARCH LITERATURE.
Authorship (human or AI) does NOT matter at this step: an AI-written formalization of a research paper is still Y.
Completion and size do NOT matter: an unfinished project whose target is a research result is Y.

Labels (exactly one per repo):
Y            goal is a specific result / theorem / paper from research mathematics (a named paper, arXiv preprint,
             recent or deep theorem: FLT, Carleson, PFR, sphere eversion, Erdos problem solutions, a thesis result,
             a counterexample to a published conjecture, a theory development aimed at a research-level main theorem
             such as condensed mathematics or infinity-cosmoi). Also a solved Erdos problem / OEIS-style open question.
N-edu        textbook / course / lecture notes / exercises / tutorials / games / learning; or a classical textbook
             theorem (Whitehead theorem, Kepler's laws, Sylow, basic Markov chains, standard undergrad/grad material)
N-cs         computer science, program / protocol / compiler / smart-contract / cryptography / hardware verification,
             programming-language semantics, tools, tactics, metaprogramming, ML code, solvers, software
N-infra      infrastructure or theory library with no single research main theorem (e.g. "Groebner basis theory",
             "elliptic curves over schemes", a general library meant for Mathlib), physics library foundations
N-comp       competition problems (IMO, Putnam, AMC), benchmarks / evaluation sets of problems, miniF2F-like data
N-crank      claimed proofs of famous open problems (Riemann hypothesis, Navier-Stokes, P vs NP, Collatz, Goldbach,
             Yang-Mills ...) or "unified theories" that the community has not accepted; numerology; private frameworks
N-nonmath    not mathematics: economics, law, accounting, linguistics, philosophy/theology, biology, physics ontology
N-ai         AI system / agent / prover / tooling repository or dataset of machine outputs (the repo is about the AI)
N-dup        copy / mirror / template port / evaluation copy of another project (README says it is a copy/port)
N-unverified README empty, only a template (e.g. "Lean 4 Project Template", default `lake new` text, "# project name"),
             so the goal cannot be determined
N-other      anything else non-research or purpose unclear (personal sandbox, misc proofs, scratch, experiments)

Borderline: prefix the label with '?' (e.g. '?Y', '?N-edu') when it is a judgment call between research result and
classical theorem / library. Be inclusive: when a README names a research paper, arXiv id, a named recent theorem or
an open conjecture that was actually resolved in the literature, prefer Y or ?Y.

Output: exactly one line per repository, in input order, tab-separated:  <repo>\t<label>\t<short note (<=15 words,
name the main theorem / paper if any)>.  No other text.
```
