# Artificial-Intelligence-Courses

The source repository for all **KAUST Academy** Artificial Intelligence courses — LaTeX/Beamer
lecture deck sources (compiled to PDFs and published via GitHub Releases) and the accompanying
Jupyter lab notebooks, homeworks and exams.

| | |
|---|---|
| **Courses** | 7 |
| **Lecture decks** | 118 (`.tex` sources; compiled PDFs on [GitHub Releases](../../releases)) |
| **Slides** | ~8,000 pages |
| **Notebooks** | 345 (labs, homeworks, exams) |
| **License** | GPL-3.0 |

---

# For students and instructors

## Courses

Compiled slide PDFs are published automatically on [GitHub Releases](../../releases)
rather than committed into the repository. The links below download the latest rolling build from
`main` ([`rolling`](../../releases/tag/rolling)
pre-release); immutable versioned snapshots (`vX.Y.Z`) are also available on the
[Releases](../../releases) page.
You can also grab every course at once via
[`All_Lectures.zip`](../../releases/download/rolling/All_Lectures.zip)

LaTeX sources live in `LaTeX/<Course>/` and notebooks live in `Labs/<Course>/`.

| Course | Decks | Pages | Slides (ZIP) | Notebooks |
|---|---:|---:|---|---|
| Computer Vision | 33 | 2,518 | [`Computer_Vision.zip`](../../releases/download/rolling/Computer_Vision.zip) | [62](Labs/Computer_Vision) |
| Natural Language Processing | 32 | 2,420 | [`Natural_Language_Processing.zip`](../../releases/download/rolling/Natural_Language_Processing.zip) | [58](Labs/Natural_Language_Processing) |
| Reinforcement Learning | 10 | 710 | [`Reinforcement_Learning.zip`](../../releases/download/rolling/Reinforcement_Learning.zip) | [36](Labs/Reinforcement_Learning) |
| Introduction to AI | 24 | 1,299 | [`Introduction_To_AI.zip`](../../releases/download/rolling/Introduction_To_AI.zip) | [24](Labs/Introduction_To_AI) |
| Deep Learning | 12 | 609 | [`Deep_Learning.zip`](../../releases/download/rolling/Deep_Learning.zip) | [27](Labs/Deep_Learning) |
| Generative AI | 1 | 92 | [`Generative_AI.zip`](../../releases/download/rolling/Generative_AI.zip) | — |
| Agentic AI | 6 | 380 | [`Agentic_AI.zip`](../../releases/download/rolling/Agentic_AI.zip) | [7](Labs/Agentic_AI) |

<details>
<summary><b>Computer Vision</b> — 33 decks</summary>

| # | Deck | Pages |
|---|---|---:|
| 01 | Introduction to Computer Vision & CNNs | 100 |
| 02 | Classic Deep CNN Architectures | 71 |
| 03 | Object Detection | 141 |
| 04 | Image Segmentation | 93 |
| 05 | Vision Transformers | 40 |
| 06 | Deep Unsupervised Learning | 117 |
| 07 | Autoencoders & Variational Autoencoders | 147 |
| 08 | Autoregressive Models | 90 |
| 09 | Normalizing Flow Models | 81 |
| 10 | Generative Adversarial Networks (GANs) | 125 |
| 11 | Diffusion Models | 93 |
| 12 | Advanced Image Generation Models | 66 |
| 13 | Stable Diffusion | 81 |
| 14 | Learning from Videos | 112 |
| 15 | Video Generation & World Models | 51 |
| 16 | Self-Supervised Learning | 51 |
| 17 | Contrastive Learning Methods | 71 |
| 18 | Vision and Text Integration | 91 |
| 19 | Advanced Self-Supervised Learning and JEPA Models | 53 |
| 20 | Foundation Models: Modern Advances and Applications | 67 |
| 21 | Image Classification and Recognition | 69 |
| 22 | Vision-Language Models | 66 |
| 23 | Geometric and 3D Vision | 78 |
| 24 | Image Restoration and Real-World Applications | 74 |
| 25 | World Models | 59 |
| 26 | Image Formation and Colour | 55 |
| 27 | Linear Filtering, Edges and Corners | 55 |
| 28 | Local Features, Matching and Robust Fitting | 51 |
| 29 | Efficient Convolutional Architectures and Calibration | 54 |
| 30 | Data Augmentation Policies and Vision Transfer Learning | 55 |
| 31 | One-Stage Detectors, Focal Loss and Set Prediction | 55 |
| 32 | Optical Flow and Multi-Object Tracking | 55 |
| 33 | Robustness, Domain Shift and Edge Deployment | 51 |

</details>

<details>
<summary><b>Natural Language Processing</b> — 32 decks</summary>

| # | Deck | Pages |
|---|---|---:|
| 01 | Introduction to Natural Language Processing | 94 |
| 02 | Vector Space Models & Word Embeddings | 81 |
| 03 | Recurrent Neural Networks (RNNs) | 89 |
| 04 | Sequence-to-Sequence Models: Intro to Attention | 77 |
| 05 | Attention Mechanism Deep Dive | 50 |
| 06 | Introduction to Transformers | 101 |
| 07 | Large Language Models | 66 |
| 08 | Fine-Tuning LLMs and RLHF | 87 |
| 09 | Prompting & Retrieval-Augmented Generation (RAG) | 103 |
| 10 | Multimodal NLP | 51 |
| 11 | Mixture of Experts Models | 73 |
| 12 | Large Reasoning Models | 80 |
| 13 | RL Post-Training for Reasoning (GRPO & GSPO) | 45 |
| 14 | Transformers: 2017 vs 2026 | 57 |
| 15 | Inference Optimisation for Large Models | 56 |
| 16 | Recent Advancements in NLP | 73 |
| 17 | Long-Context Modeling | 70 |
| 18 | Audio Processing in NLP | 161 |
| 19 | Speech-to-Text (STT / ASR) | 79 |
| 20 | Text-to-Speech (TTS) | 50 |
| 21 | Evaluating Large Language Models | 88 |
| 22 | Distributed Training and Serving | 81 |
| 23 | Security and Enterprise NLP | 82 |
| 24 | Next-Generation Foundation Model Architectures | 70 |
| 25 | Advanced Reasoning and Test-Time Compute | 92 |
| 26 | Advanced Alignment, Post-Training, and Synthetic Data | 87 |
| 27 | Emerging Research Frontiers in NLP | 89 |
| 28 | Vision-Language Model Architectures and Efficiency | 43 |
| 29 | Training Vision-Language Models: Data, Instruction Tuning, and Alignment | 69 |
| 30 | Visual Reasoning, Grounding, and Document Understanding | 63 |
| 31 | Multimodal Retrieval, GUI Agents, and Embodied AI | 48 |
| 32 | Enterprise Vision-Language Systems: Evaluation, Safety, and Privacy | 65 |

</details>

<details>
<summary><b>Reinforcement Learning</b> — 10 decks</summary>

| # | Deck | Pages |
|---|---|---:|
| 01 | RL Foundations: MDPs & Bellman Equations | 76 |
| 02 | Value-Based Methods: Q-Learning to DQN | 40 |
| 03 | Vanilla Policy Gradient & REINFORCE | 79 |
| 04 | Policy Optimization: Actor-Critic to PPO | 89 |
| 05 | Continuous Control I: Deterministic Policy Gradients & DDPG | 58 |
| 06 | Continuous Control II: Max Entropy RL, SAC | 62 |
| 07 | The Reward Problem: Exploration vs. Exploitation, Bandits, Inverse RL | 74 |
| 08 | Data & Planning: Model-Based & Offline RL | 114 |
| 09 | RL in the Real World: RLHF, Multi-Agent RL & Robotics | 54 |
| 10 | RL Frontiers: Meta-RL, Multi-task RL, Hierarchical RL, Open Problems | 64 |

</details>

<details>
<summary><b>Introduction to AI</b> — 24 decks</summary>

| # | Deck | Pages |
|---|---|---:|
| 00 | Introduction to Artificial Intelligence | 59 |
| 01 | Data Science Foundations | 70 |
| 02 | Machine Learning Algorithms | 89 |
| 03 | Fundamentals of Deep Learning | 59 |
| 04 | Unsupervised Learning | 37 |
| 05 | Data Preprocessing and Data Augmentation | 104 |
| 06 | Decision Trees and their Variants | 60 |
| 07 | Linear Regression | 83 |
| 08 | Support Vector Machines (SVMs) | 50 |
| 09 | Probabilistic Learning and Naive Bayes | 51 |
| 10 | k-Nearest Neighbours | 26 |
| 11 | The Perceptron | 23 |
| 12 | ROC and Precision-Recall Curves | 21 |
| 13 | Model Selection and Model Comparison | 50 |
| 14 | Hyperparameter Search and Diagnostic Curves | 26 |
| 15 | Cluster Validity | 25 |
| 16 | Gaussian Mixture Models and Anomaly Detection | 57 |
| 17 | Gradient Boosting and Stacked Ensembles | 47 |
| 18 | Gaussian Discriminant Analysis and Bayesian Learning | 55 |
| 19 | Splines, Additive Models and Generalised Linear Models | 54 |
| 20 | Spectral Clustering, Matrix Factorisation and an Unsupervised Study | 55 |
| 21 | Probability Calibration and Prediction Uncertainty | 54 |
| 22 | Responsible AI and Model Interpretability | 75 |
| 23 | MLOps Foundations: From Notebook to Production | 69 |

</details>

<details>
<summary><b>Deep Learning</b> — 12 decks</summary>

| # | Deck | Pages |
|---|---|---:|
| 01 | From Linear Models to Deep Networks | 52 |
| 02 | Loss Functions and Training in PyTorch | 47 |
| 03 | Backpropagation | 50 |
| 04 | Automatic Differentiation and Initialisation | 55 |
| 05 | Optimisation for Deep Networks | 49 |
| 06 | Practical Deep Learning | 82 |
| 07 | Normalisation and Regularisation | 46 |
| 08 | Generalisation and Diagnosing Deep Networks | 44 |
| 09 | Recurrent Neural Networks | 53 |
| 10 | Transformers | 42 |
| 11 | Training at Scale on a Single GPU | 39 |
| 12 | Responsible Deep Learning Practice and Experiment Reporting | 50 |

</details>

<details>
<summary><b>Generative AI</b> — 1 deck</summary>

| # | Deck | Pages |
|---|---|---:|
| 01 | Generative AI for Science — Applications and Techniques | 92 |

</details>

<details>
<summary><b>Agentic AI</b> — 6 decks</summary>

Teach these decks after the core language model decks (Natural Language Processing 01 to 10; deck 06
here also uses the reasoning decks) and before Natural Language Processing 23, 31 and 32, which build on
agents, tool use and prompt injection.

| # | Deck | Pages |
|---|---|---:|
| 01 | Agentic AI | 65 |
| 02 | Building a Tool-Using Agent | 56 |
| 03 | Retrieval for Agents | 55 |
| 04 | Orchestration, Human Oversight and Reliability | 55 |
| 05 | AI Safety for Agents | 59 |
| 06 | Agentic Foundation Models and Memory Systems | 90 |

</details>

## Labs

345 Jupyter notebooks. Course folders mirror the lecture tracks; the rest are cross-cutting.

| Folder | Notebooks | What it is |
|---|---:|---|
| [`Labs/Computer_Vision`](Labs/Computer_Vision) | 62 | CNNs through generative and foundation models |
| [`Labs/Incomplete_Labs`](Labs/Incomplete_Labs) | 51 | Mixed — see the note below |
| [`Labs/Homeworks`](Labs/Homeworks) | 54 | 27 assignment/solution pairs — CV 14, NLP 6, ML 5, RL 2 |
| [`Labs/Reinforcement_Learning`](Labs/Reinforcement_Learning) | 36 | 15 exercise/solution pairs, in course order |
| [`Labs/Natural_Language_Processing`](Labs/Natural_Language_Processing) | 58 | Classical text through transformers and RAG, Arabic prompting measured on tweets, then research-level LLM labs (delta-rule attention, MoE routing, test-time search, GRPO, Medusa, sparse autoencoders) |
| [`Labs/Introduction_To_AI`](Labs/Introduction_To_AI) | 24 | Classical ML and DL foundations |
| [`Labs/Deep_Learning`](Labs/Deep_Learning) | 27 | PyTorch basics, losses, autograd, optimisers, regularisation, debugging, recurrent networks, attention, mixed precision |
| [`Labs/Agentic_AI`](Labs/Agentic_AI) | 7 | The agent loop and its tools, approval gates and prompt injection, retrieval with refusals, a team against one agent, a research agent on a fixed library, tool use with MCP and its evaluation, agentic RAG |
| [`Labs/Exams`](Labs/Exams) | 20 | 10 question/solution pairs across 2025 and 2026 cohorts |
| [`Labs/Archive`](Labs/Archive) | 6 | Superseded material |

> **`Incomplete_Labs/` is a staging area, not an archive.** It holds labs that still need
> testing or changes before they're finalised.

**Notebook naming.** A student version is `<Name>_Exercise.ipynb` and the worked version is
`<Name>_Solution.ipynb` — the same rule in every folder, including `Exams/` and `Homeworks/`.
A solution is always its counterpart's name plus the suffix, so pairs match by stem and can
be found mechanically. Notebooks carry no numeric prefix; ordering comes from the course.

---

# For contributors

## Requirements

- A LaTeX distribution — TeX Live or MiKTeX
- `latexmk` (drives the build)
- `pdfinfo` (from poppler; used for the page-count report)
- Bash

Shared packages are declared in `LaTeX/preamble/packages.tex`. Builds pass `-shell-escape`
because `preamble/commands.tex` defines figure-fetching macros (`\fetchimage`,
`\convertimage`, …) that shell out to `curl` and ImageMagick's `convert`. Each is wrapped in
`\IfFileExists`, so with the figures committed a normal build never invokes them — you only
need `curl` and ImageMagick if you add a macro-fetched figure.

## Building

Run from the repository root.

```bash
./build.sh                                              # all 118 decks
./build.sh --file Computer_Vision/03_Object_Detection.tex   # one deck
./build.sh --prefix 01                                  # deck 01 of every course
./build.sh --output some/dir                            # choose the destination
./build.sh --keep-logs                                  # keep .aux/.log instead of cleaning up
```

`--file` takes a path **relative to `LaTeX/`**, i.e. `<Course>/<deck>.tex`. Those four flags,
plus `-h`/`--help`, are the complete set; anything else exits with an error.

Per deck you get either

```
ok  pages=141  overfull_vbox=0  missing_images=0
```

or a `FAILED` line, with the full log copied to `build/logs/<deck>.log`. The script exits
non-zero if any deck failed.

> **`Lectures/` is gitignored local build output** — published PDFs are compiled by CI and
> attached to GitHub Releases. A plain `./build.sh` writes PDFs flat into `Lectures/`; pass
> `--output Lectures/<Course>` if you want per-course folders locally:
> ```bash
> ./build.sh --file Computer_Vision/03_Object_Detection.tex --output Lectures/Computer_Vision
> ```

## Repository layout

```
.
├── .github/
│   ├── workflows/            # lectures.yml (PDF CI & releases), deploy.yml (versioning)
│   └── scripts/              # CI dependency planner, parallel compiler, ZIP packager, summaries
├── build.sh                  # local build entry point
├── update_version.sh         # semver bump, called by CI
├── VERSION  CHANGELOG.md     # both maintained by CI, not by hand
├── CONFIGURE.md              # environment setup notes
├── Labs/                     # 345 notebooks
└── LaTeX/
    ├── Computer_Vision/            # 33 deck main files
    ├── Natural_Language_Processing/#  32
    ├── Reinforcement_Learning/     #  10
    ├── Introduction_To_AI/         #  24
    ├── Deep_Learning/              #  12
    ├── Generative_AI/              #   1
    ├── Agentic_AI/                 #   6
    ├── preamble/             # packages, commands, beamer_settings (4 files)
    ├── sections/             # 121 topic dirs, ~1,570 .tex — all slide content
    ├── images/               # 151 dirs, ~3,060 figures
    ├── style_files/          # logos and .sty helpers
    ├── beamerthemeStanford.sty + 2 more, antbrief.cls
    └── references.bib
```

**Naming conventions.** Decks are `NN_Title.tex`, zero-padded, in every course, and each compiled
PDF keeps the same stem inside `<Course>.zip` (`<Course>/NN_Title.pdf`). Notebooks carry no
numeric prefix and use `<Name>_Exercise.ipynb` / `<Name>_Solution.ipynb`. No path anywhere in the
repo contains a space.

## How a deck is assembled

A deck main file is a thin shell — all content lives in `sections/`. Every one of the 118
decks follows the same shape:

```latex
\documentclass[10pt, aspectratio=169]{beamer}
\input{preamble/packages}          % all 118 decks
\input{preamble/commands}          % all 118 decks
\input{preamble/beamer_settings}   % all 118 decks
\begin{document}
\input{sections/cover}             % all 118 decks
\input{sections/toc}               % 38 of 90
\input{sections/<topic>/<file>}    % ~13 of these per deck
\end{document}
```

So:

- **New slide** → add or edit a file under `LaTeX/sections/<topic>/`, then `\input` it from
  the deck. Don't put slide content in the deck main file.
- **New figure** → `LaTeX/images/<topic>/`, referenced as
  `\includegraphics[width=\linewidth]{images/<topic>/<file>.png}`. Image directory names
  mostly mirror section names, but that's a convention, not a rule.
- **New package** → `LaTeX/preamble/packages.tex`, so every deck picks it up. 12 decks
  currently re-declare a package locally (mostly `tikz`); treat that as legacy rather than a
  pattern to copy.

Width note: use `\linewidth`, not `\textwidth` or `\paperwidth`. Inside a list `\linewidth`
accounts for the indent; the others overflow the frame by exactly that amount.

## Releases and versioning

Two workflows under `.github/workflows/` manage PDF compilation, releases, and versioning:

### 1. Lecture PDF compilation & releases (`.github/workflows/lectures.yml`)

Compiles LaTeX decks in parallel (per-course matrix with multi-core workers) inside a pinned
TeX Live 2025 container (`ghcr.io/xu-cheng/texlive-historic-debian:2025`), using `-no-shell-escape`
and `SOURCE_DATE_EPOCH` set to the commit timestamp for reproducible PDFs and ZIP checksums. Every
job uses shallow checkouts (`fetch-depth: 1`) and resolves diffs via the GitHub Compare / PR APIs.

- **Pull Requests targeting `main`** (when touching `LaTeX/**`, `.github/scripts/**`, or
  `lectures.yml`): compiles only the decks affected by the PR (tracing recursive `\input` includes,
  extensionless `\includegraphics`, and `\foreach` image patterns; falls back to all 118 decks if
  shared preamble/style/script/workflow files changed). Uploads compiled PDFs and any failing logs
  as workflow artifacts, writes a Job Summary, and posts/updates a sticky PR comment (falling back
  gracefully to Job Summary on fork PRs).
- **Rolling pre-release (`rolling`)** on pushes to `main` touching `LaTeX/**`, `.github/scripts/**`,
  or `lectures.yml`: incrementally rebuilds only affected courses (comparing `rolling...HEAD`),
  repackages `All_Lectures.zip` and `SHA256SUMS.txt` using Python `zipfile` (carrying unchanged
  course ZIPs forward), and advances the mutable `rolling` tag only after all uploads succeed.
- **Versioned stable releases (`vX.Y.Z`)**: triggered via `workflow_call` from `deploy.yml`
  (`tag-release`), manual `workflow_dispatch` (`mode=tag`), or pushing a `v*` tag. Always runs a
  full rebuild of all 7 courses, fails atomically if any deck errors (uploading `build/logs/*.log`),
  creates and pushes the annotated `vX.Y.Z` tag **only after compilation succeeds** (for
  `deploy.yml` and `workflow_dispatch`), and publishes a stable GitHub Release with all 7
  `<Course>.zip` archives, `All_Lectures.zip`, and `SHA256SUMS.txt`.
- **Manual dispatch (`workflow_dispatch`)**: supports `rolling`, `tag`, or `build_only` modes,
  optional comma-separated course filtering, and `force_full`.

### 2. Versioning and changelog (`.github/workflows/deploy.yml`)

Bumps `VERSION` and regenerates `CHANGELOG.md` on non-merge pushes:

- Triggers on push to any branch **without a `/` in its name**, plus manual dispatch
  (`workflow_dispatch` ignores the branch filter). There is no `pull_request` trigger. So a
  flat branch like `nlp_review2` fires it on every push, while `user/topic` never does.
- Keywords in the commit message drive it:

| Keyword | Effect |
|---|---|
| `[major]` / `[minor]` / `[patch]` | Selects the semver bump. **Omitting it defaults to `patch`.** |
| `[skip ci]` | Skips the workflow entirely |
| `tag-release` | On `main` (non-merge): compiles all 7 courses via `lectures.yml`, then tags `vX.Y.Z` and cuts a GitHub Release with all ZIP archives |
| `tag-repo` | On `main` (non-merge): pushes annotated tag `vX.Y.Z` without building a GitHub Release |

- **Merge commits are exempt from all of it.** The bump, the changelog, the tagging and the
  release are each gated on the head commit having fewer than two parents, so a PR merge
  landing on `main` produces nothing at all. The bump happens *earlier*, on the push to the
  topic branch — which is why the bot commit appears as the branch-side parent of the merge.
- The workflow commits `VERSION` and `CHANGELOG.md` back as
  `chore: update changelog and version [skip ci]`. **Expect a bot commit on your branch and
  to need a `git pull` before your next push.**
- `CHANGELOG.md` is generated by `conventional-changelog` — commits whose subject doesn't
  parse never appear in it.

## Commit convention

Follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):
`<type>(<scope>): <description>`, imperative mood.

```
feat(slides): add GRPO derivation to RL post-training deck
fix(cv): correct dead ATIS dataset link
docs(readme): document the CI version keywords
```

Types in use here: `feat`, `fix`, `docs`, `refactor`, `style`, `chore`. Add `[minor]` or
`[major]` when the change warrants more than a patch bump.

There is no commit linter, and a malformed prefix fails silently — `feat(slides):: …` and
`feat(slides)L …` are both in the history and neither reached the changelog.

## Things that will catch you out

- **CI compiles without `-shell-escape`.** Local `./build.sh` still passes `-shell-escape` so
  `\fetchconvertimage` can download images on your machine, but CI runs `pdflatex` with
  `-no-shell-escape`. Always run a local build and commit the fetched figure under `LaTeX/images/`
  before pushing; otherwise CI will fail with a missing-image LaTeX error.
- **Historical git objects make a full clone large** (older commits tracked built PDFs). Use a
  shallow clone (`git clone --depth 1`) unless you specifically need git history.
- **`build.sh` skips a `SHARED_DIRS` list that names `assets`, which doesn't exist**, and does
  *not* skip `LaTeX/build/`. That's harmless today (no `.tex` there), but a stray `.tex`
  dropped in `LaTeX/build/` would be compiled as if it were a deck. (CI's `.github/scripts/plan_build.py`
  explicitly skips `build/`.)

## License

GPL-3.0 — see [LICENSE](LICENSE).
