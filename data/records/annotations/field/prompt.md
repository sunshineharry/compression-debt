# Field of each human-led project

**What it decides.** The MSC 2020 top-level class of each human-led project's main result. The class is mapped to one
of four field groups; the field groups define the bins of the comparison of main theorems (Methods, "Displacement between AI and human
main theorems").
The final class and field group of every project, after hand checking, are in `result.tsv` next to this file.

**Model.** DeepSeek V4.1 Flash (API model id `deepseek-flash`, `https://api.deepseek.com`), thinking level `high`.

**Batching.** 20 projects per request. The request is the prompt below, followed by a blank line, the line
`Repositories:`, a blank line, and one block per project.

**Input block per project.** The README is taken at the measured commit and cleaned by removing images and HTML tags
and collapsing whitespace.

```
### <owner>/<repo>
README: <README, first 1,600 characters, or "(none)">
```

**Output.** One line per project, tab-separated: `<owner>/<repo>`, two-digit MSC class, main theorem in a few words.

## Prompt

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
