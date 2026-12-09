# Zero-Shot Block 3: Author-Stated Main Theorem Identification

Matches the main mathematical goals explicitly stated in a compiled project's documentation to the project's compiled declarations without `sorry`.

- **Stage in PRISMA funnel:** `Inclusion` (`237` compiled eligible projects enter after `18` fail compilation/export at `Measured at the chosen version`).
- **Model & execution:** DeepSeek V4.1 Flash (`deepseek-flash`, thinking `high`), zero-shot, 1 project per request.
- **Outcome-blindness:** The model receives only author documentation and `(name | kind | sorry)` from the compiled environment—never proof text, token lengths, dependency counts, or compression coordinates.

## 1. Input Schema

| Placeholder | Source at pinned commit | Truncation / Filter |
| --- | --- | --- |
| `{repo}` | `<owner>/<repo>` | Exact |
| `{desc}` | GitHub repository description | Exact |
| `{docs}` | `README`, blueprint, and project description, each headed `--- <file> ---` | Up to `12,000` characters per document |
| `{decls}` | One line per compiled declaration: `name \| kind \| sorry` (`sorry = true` iff `sorryAx` is in kernel closure) | Constructors omitted; **no lengths** |

## 2. Output Schema & Screening Routing

- **Raw output:** One JSON object:
  ```json
  {
    "has_stated_goal": true,
    "goals": [
      {
        "goal": 1,
        "statement": "short description of the goal",
        "decl": "full declaration name or null",
        "status": "proved|sorry|missing",
        "basis": "verbatim sentence from author documents or null"
      }
    ],
    "note": "optional note"
  }
  ```

| Project-level outcome | Decision | Target file & schema | Count |
| --- | --- | --- | ---: |
| $\ge 1$ goal with `status == "proved"` and `kind == "thm"` | **Include in Full Sample** (every proved theorem goal row is recorded; project weight `1` is split equally across goals and declarations in `ctd/records.py`) | [`data/records/census/human_main_theorems.tsv`](../human_main_theorems.tsv) (`repo \| goal \| declaration`: `321` goal rows $\to$ `317` unique theorems) & [`data/records/census/human_projects.tsv`](../human_projects.tsv) | `110` projects |
| `has_stated_goal == false` | **Exclude** (`no stated goal`) | [`data/records/census/census.tsv`](../census.tsv): `step = "Full sample, with a proved main theorem"`, `reason = "no stated goal"` | `55` projects |
| Stated goals exist, none is a proved theorem (`sorry`, `missing`, or `definition` only) | **Exclude** (`unfinished goals or definitions`) | [`data/records/census/census.tsv`](../census.tsv): `step = "Full sample, with a proved main theorem"`, `reason = "unfinished goals or definitions"` | `72` projects |

## 3. Prompt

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
