# ADRQA: Decision-Aware Knowledge Management for Software Development Teams

**MSML610 | Fall 2026 | Research project | University of Maryland**

**Team:** Gowtham S, Surendra Kumar Chandrasekaran, Saurabh Gujar

**Course issue:** [#745](https://github.com/gpsaggese/gpsaggese.github.io/issues/745)

ADRQA helps developers understand *why* software was designed a certain way. It
uses architecture decision records (ADRs), source code and version history to
answer repository-specific questions with citations. It also identifies decisions
that have been superseded, highlights possibly stale documentation, and reports
when retrieved evidence does not support an answer.

We study the open-source [Eclipse EDC Connector](https://github.com/eclipse-edc/Connector)
at commit `a66db8963acfecec5a7f3316115f42eaf54c0374`. The repository
contains 113 ADRs; the final prototype indexes 30 (10 originally selected and
20 randomly drawn for a held-out experiment), plus repository code. Its
decision graph contains all 30 ADR nodes and 1,040 file nodes, with 1,163
typed edges. See the [archived corpus summary](eval/corpus_summary.json).

## Research Questions

- **Extraction:** Can we reliably extract structured decision information from ADRs?
- **Linking:** Can we associate ADRs with relevant implementation files?
- **Question answering:** Does decision-aware retrieval improve answers compared
  with ordinary document retrieval?
- **Grounding:** Can the assistant abstain when evidence is insufficient, and
  does citation screening help without removing correct information?

## Quick Start With Docker (Recommended)

Docker is the recommended way to reproduce the recorded demonstration. The
team tested the image on Windows 11, Docker Desktop, x86-64. A build requires
internet access to obtain dependencies, the pinned repository and the local
verifier model. Recorded questions run without an API key or network access at
runtime; previously unrecorded questions may require your own API key.

1. Install Docker.
2. Download `adrqa-seed.tar.gz` (about 37 MB) from the
   [project seed archive](https://drive.google.com/file/d/1FLYigRFFZXZv8elXx2ipQQ0Ne2rsD9XL/view?usp=sharing).
   Save it as `docker/adrqa-seed.tar.gz` without unpacking. Verify the
   checksum using [the Docker guide](docker/README.md).
3. From this directory, build and start the image:

   ```bash
   docker build -f Dockerfile.adrqa -t adrqa .
   docker run -d --name adrqa-run -p 127.0.0.1:8610:8610 adrqa
   docker ps --filter name=adrqa-run
   ```

4. Wait until the container status is **healthy**, then open
   [http://localhost:8610](http://localhost:8610).

To stop, restart, or remove the container:

```bash
docker stop adrqa-run
docker start adrqa-run
docker rm adrqa-run
```

The original course-template `Dockerfile`, `requirements.txt`, Docker helpers,
API/example notebooks and paired Python scripts are retained for the course
notebook workflow. `Dockerfile.adrqa` is the dedicated, self-contained web
demonstration image: it pins compatible dependencies, installs CPU-only PyTorch,
and reconstructs the repository index and cached answers at build time. Use the
`-f Dockerfile.adrqa` command above to run the application shown in the video.
See the [course-template Docker guide](docker_scripts.README.md) for the original
notebook workflow and [architecture notes](docs/architecture.md) for the pipeline.

See [docker/README.md](docker/README.md) for seed verification, live-mode
configuration, build requirements and troubleshooting. Do not commit the seed,
private API keys or generated caches.

## Explore the Interface

| View | What you can inspect |
| :--- | :--- |
| Decisions | Select one of the 30 records and inspect parsing, code links, graph relationships, staleness and indexing. |
| Ask | Ask a question and inspect routing, retrieval, context expansion, cited answer, optional screening and final outcome. |
| Evaluation | Compare development results, final 30-ADR corpus size, and the held-out experiment; inspect human agreement and both annotators' archived grades for all 40 answers. |
| Documentation gaps | Review modules with high code complexity and low detected ADR coverage. |

A useful recorded question is **"Why was the Atomikos transaction extension
removed?"**. Follow the citations to inspect the source, and compare different
configurations if desired. The UI also offers a support-threshold simulation
and optional plain-language descriptions.

## How ADRQA Works

### Offline: Prepare repository evidence

1. Parse decision records into structured fields and extract references and
   replacement relationships.
2. Link records to code using identifiers, paths, modules and creation history.
3. Build a typed decision graph, hybrid lexical/embedding search index and
   review signals for staleness and documentation gaps.

### Online: Answer a question

1. Route the question to decision documentation, code or graph lookup.
2. Retrieve relevant passages and expand related evidence through the graph.
3. Generate a cited answer or decline when the evidence is insufficient.
4. Optionally screen claims against cited passages and attach relevant warnings.

The system provides evidence for developer review. A detected link, warning or
support score is not a guarantee of correctness.

## Experimental Results

### Development set

The first experiment used 10 selected ADRs, 16 questions and 5 configurations
(80 answers). Its draft labels were model-authored and the set informed
implementation changes; treat the results as a development diagnostic.
We intentionally limited architecture design and tuning to those 10 records
to reduce repository-specific tailoring and reserve unseen decisions for
evaluation. The extra 20 records were then indexed for a held-out test of
the existing architecture. Cross-repository generalization is a goal, not
a result established by this single-repository study.

| Configuration | Mean answer grade (0–2) | Retrieval recall@8 |
| :--- | ---: | ---: |
| Code and README only | 0.56 | 0.00 |
| Plain document search | 1.44 | 0.74 |
| Linked documents | 1.88 | 0.85 |
| Decision-aware search | 2.00 | 0.95 |
| With citation screening | 1.69 | 0.95 |

Field extraction matched all seven scored categories on the selected ADRs. File
linking obtained precision **0.56**, recall **0.96** and F1 **0.71**. Citation
screening removed correct content in the development audit; the current
threshold is 0.30, while the reported screened score was measured at 0.50.

### Held-out experiment

The second experiment used 20 additional records drawn with seed 745, 20
questions written from record titles before answer generation and two
configurations (40 answer outputs). Two human annotators independently
graded all 40 answers. The archived blind human-graded results:

| Configuration | Mean grade (0–2) |
| :--- | ---: |
| Plain document search | 1.75 |
| Decision-aware search | 1.90 |

The paired sign test found five wins, two losses and thirteen ties for
decision-aware retrieval (p = 0.45). The observed improvement is inconclusive.
The two human annotators agreed on 34 answers (85%), expected chance
agreement is 73.75%, and unweighted Cohen's kappa is 0.4286.
The team confirmed the human attribution of the scores in the previously
mislabeled grade files; both human grade files and the consolidated sheet
are now archived. See the [annotation evidence and rubric](eval/heldout/ANNOTATION.md).

## Reproduce or Inspect the Evaluation

- [Development results](eval/results.md) and [diagnostic notes](eval/notes.md).
- [Held-out results](eval/heldout/RESULTS.md) and [preregistered questions](heldout_questions.json).
- [Saved held-out answers](eval/heldout/answers.json).
- [Final 30-ADR corpus and graph measurements](eval/corpus_summary.json).
- [Blind grading sheet](eval/heldout/grading_sheet.csv), [grading key](eval/heldout/grading_key.csv),
  [consolidated graded sheet](eval/heldout/graded_sheet.csv),
  [human grader 1](eval/heldout/grades_human_annotator1.csv),
  [human grader 2](eval/heldout/grades_human_annotator2.csv) and
  [annotation protocol](eval/heldout/ANNOTATION.md).

To calculate agreement from the two archived grade files without any model
calls:

```bash
python eval/heldout/annotation_agreement.py eval/heldout/grades_human_annotator1.csv eval/heldout/grades_human_annotator2.csv
```

To generate a **new** held-out run in a local environment with the offline
artifacts available (see Local Development below):

```bash
python heldout_eval.py
```

The evaluator reads the included `heldout_questions.json` and writes fresh
answers, a blind sheet and key under `eval/heldout/reproduction/` by default.
It refuses to overwrite the archived held-out directory. A new run may call
the configured model if caches do not contain the needed responses; do not
treat its answer IDs as interchangeable with the archived grading key.

## Local Development (Alternative to Docker)

Python 3.11+ and Git are required. Create a virtual environment and install the
dependencies:

```bash
python -m venv .venv
```

Activate it using `.venv\Scripts\Activate.ps1` on Windows or
`source .venv/bin/activate` on Linux/macOS, then:

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Copy `.env.example` to `.env` and configure your own API key and model
settings for live execution. Do not commit `.env`. The local NLI model
downloads on first use if it is not cached; see `.env.example` for the
model-cache location and adjust it to your machine.

```bash
python -m adrqa doctor
python -m adrqa build
python -m adrqa ui
```

Other commands:

```bash
python -m adrqa ask "Why was the Atomikos transaction extension removed?"
python -m adrqa retrieve "Why was the Atomikos transaction extension removed?"
python -m adrqa eval
python -m pytest
```

The evaluation command runs the development comparison and may rewrite generated
development files. The tests use a fake LLM; tests marked `corpus` need the
pinned repository and artifacts created by `build`. The pipeline reads Git
objects directly; never check out the cloned EDC working tree on Windows
because many paths exceed the Windows path limit.

## Repository Map

| Location | Purpose |
| :--- | :--- |
| [src/adrqa/](src/adrqa/) | Python pipeline, command-line interface and web UI |
| [specs/](specs/) | Original design specifications, corpus selection and draft reference labels |
| [test/](test/) | Unit, corpus and interface tests |
| [eval/](eval/) | Saved evaluation evidence |
| [heldout_eval.py](heldout_eval.py) | Independent held-out question runner |
| [heldout_questions.json](heldout_questions.json) | Preregistered draw, questions and grading rubric |
| [Dockerfile.adrqa](Dockerfile.adrqa) and [docker/](docker/) | Reproducible demonstration image and setup guide |
| [paper/](paper/) | Research paper, LaTeX source and compilation instructions |
| [draft.decision_aware_knowledge_management.md](draft.decision_aware_knowledge_management.md) | Accessible research summary |

Generated files live under `data/` and `.cache/`; they are ignored by Git.
The Docker seed is distributed separately rather than committed.

## Project Documentation

- **Research paper:** [Read the compiled PDF](paper/paper.pdf).
  [LaTeX source](paper/paper.tex) and [compilation instructions](paper/README.md).
- **Blog:** [Beyond Code Search](draft.decision_aware_knowledge_management.md).
- **Reproducibility:** [Docker guide](docker/README.md) and
  [held-out results](eval/heldout/RESULTS.md).

The study is limited to one repository and a small held-out sample. The
staleness and gap rankings are review aids, and neither the verifier benefit
nor developer productivity improvement has been established.
