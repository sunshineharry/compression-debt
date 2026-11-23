# Research-level screening of Lean repositories

**What it decides.** Whether a GitHub repository that is a Lean 4 project built on Mathlib aims to formalize a result
from the mathematical research literature (Methods, "Samples of AI and human main theorems"; Supplementary Table S6, row
"Research level, first pass by language model"). The final label of every repository of the second round that is a Lean 4
project built on Mathlib, after hand checking, is in `result.tsv` next to this file (an empty label: the model returned
none); the step at which each repository leaves the census is in `data/records/census.tsv`.

`first_round.tsv` holds the model's own labels, as returned, on the 1,524 repositories that were read by hand in the
first round (their hand labels are the `first_round_label` column of `census.tsv`). A repository goes on to be read by hand
when the model labels it research level or uncertain (`Y`, `?Y`, `?N`), a library aimed at a research goal (`N-infra`) or a
repository whose README is only a template (`N-unverified`); the share of the first round's research-level repositories that
this rule sends on is the recall reported in Methods.

**Model.** DeepSeek V4.1 Flash (API model id `deepseek-flash`, `https://api.deepseek.com`), thinking level `high`.

**Batching.** 20 repositories per request. The request is the prompt below, followed by a blank line, the line
`Repositories:`, a blank line, and one block per repository.

**Input block per repository.** README and description are cleaned by removing images and HTML tags and collapsing
whitespace.

```
### <owner>/<repo>
DESCRIPTION: <GitHub description, first 300 characters>
README: <README at the census date, first 1,600 characters, or "(none)">
LEAN FILES: <paths of the first 15 .lean files, space-separated, first 400 characters>
```

**Output.** One line per repository, tab-separated: `<owner>/<repo>`, label, short note.
Labels `Y` and `?Y` count as research level.

## Prompt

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
