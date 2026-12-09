# Zero-Shot Block 4: Mathematical Field Classification (MSC 2020)

Assigns the primary two-digit MSC 2020 subject class to each of the 110 full-sample projects with a proved main theorem.

- **Stage in pipeline:** Sample metadata assignment (`110` included projects in `human_projects.tsv`).
- **Model & execution:** DeepSeek V4.1 Flash (`deepseek-flash`, thinking `high`), zero-shot, 20 projects per request.
- **Outcome-blindness:** Classified solely from the cleaned `README` at the measured commit, without proof lengths or compression coordinates.

## 1. Input Schema

| Field | Source | Truncation |
| --- | --- | --- |
| `<owner>/<repo>` | Included project slug (`110` projects) | Exact |
| `README` | Cleaned `README` at the pinned `commit` (images/HTML stripped, whitespace collapsed) | First `1,600` characters |

```text
### <owner>/<repo>
README: <cleaned README at the measured commit, first 1,600 characters, or "(none)">
```

## 2. Output Schema & Routing

- **Raw output:** One tab-separated line per project: `<repo>\t<2-digit MSC>\t<main theorem in <=12 words>`.

| Output field | Target file & column | Downstream deterministic mapping (`ctd/fields.py`) |
| --- | --- | --- |
| `<2-digit MSC>` | [`data/records/census/human_projects.tsv`](../human_projects.tsv): `msc` (`110` rows) | `fields.msc_group(int(msc))` $\to$ `Analysis and probability` / `Algebra and number theory` / `Combinatorics and geometry` / `Logic and computability` |

## 3. Prompt

```text
For each GitHub repository below (a Lean 4 formalization of a research-level mathematical result), give the
primary 2-digit MSC 2020 top-level class of its MAIN result, judged from the README / description / main-theorem note,
and name the main theorem in a few words. Use the class of the mathematics being formalized, not of Lean or of
formal verification. Examples: Erdos problem on sumsets -> 11 (additive number theory) or 05 (combinatorics) by
content; graph theory -> 05; modular forms -> 11; category theory -> 18; model theory / set theory / proof theory -> 03;
complexity of algorithms -> 68; probability -> 60; PDE -> 35; dynamical systems / ergodic -> 37; information theory -> 94.
Output: exactly one line per repository, in input order, tab-separated:  <repo>\t<MSC two digits>\t<main theorem, <=12 words>.
No other text.
```
