# Main results of each human-led project

**What it decides.** The goals that a project's authors state, and the declarations that formalize them (Methods, "Samples
of AI and human main theorems": the main theorems of a project are the goals that the authors state in the README, blueprint
or project description). The model sees the authors' documents and the list of declaration names only, never a measurement
of compression. The final main results of every project are in
`result.tsv` next to this file, after hand checking.

**Model.** DeepSeek V4.1 Flash (API model id `deepseek-flash`, `https://api.deepseek.com`), thinking level `high`.

**Batching.** One project per request: the prompt below with the four fields filled in.

**Inputs.**
- `{repo}`: `<owner>/<repo>`.
- `{desc}`: the GitHub description of the repository.
- `{docs}`: the README, the blueprint and the project description at the measured commit, each headed by
  `--- <file> ---` and cut at 12,000 characters.
- `{decls}`: one line per declaration of the project at the measured commit, `name | kind | sorry`, constructors
  omitted; `sorry` is `true` when the declaration or its dependency cone uses `sorry`.

**Output.** One JSON object, as specified at the end of the prompt.

## Prompt

```text
You are identifying the main theorems of a Lean 4 formalization project. Base your answer only on what the authors
state publicly (README, blueprint, project description). Do not guess from the length of declaration names or from
how deep a declaration looks.

Tasks:
1. Find the main goals that the authors state for this project (there may be several in parallel). Auxiliary lemmas,
   infrastructure and examples are not main goals.
2. For each goal, find in the declaration list below the declaration that formalizes it; list every parallel main
   result. When one goal is split across several declarations, list them all under the same goal number. When the
   goal is not in the list, set decl to null (unfinished or not written).
3. Give each goal a status: proved (in the list with sorry = false), sorry (in the list but depends on sorry),
   missing (not in the list).
4. In basis, quote verbatim one sentence of the authors' documents that supports the judgment; set basis to null
   when the documents give no support.

Output JSON only, with no other text:
{"has_stated_goal": true/false, "goals": [{"goal": 1, "statement": "short description of the goal", "decl": "full declaration name or null", "status": "proved|sorry|missing", "basis": "quoted sentence or null"}], "note": "anything you are unsure about"}

Project: {repo}
GitHub description: {desc}

Author documents:
{docs}

Declarations (name | kind | sorry):
{decls}
```
