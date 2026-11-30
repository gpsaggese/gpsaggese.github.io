# Gensim Tutorial

- This folder teaches Gensim in 60 minutes: it classifies financial news sentences
  from the Financial PhraseBank as negative, neutral, or positive with Word2Vec
  sentence vectors, and compares them with a TF-IDF baseline
- Gensim turns raw text into vectors and topics without labels: one small API
  covers TF-IDF, LDA topics, and Word2Vec and FastText word vectors

## Project Structure
- `gensim.API.ipynb` and `gensim.API.py`: the Gensim API, with small examples of
  each class, on a slice of 2,000 train and 500 test sentences
- `gensim.example.ipynb` and `gensim.example.py`: the full sentiment classifier
- `gensim_utils.py`: the helper functions that the cells of both notebooks call
- `test/test_gensim_utils.py`: 23 unit tests of the helper functions, on tiny
  hand-made inputs, with no network
- `test/test_docker_gensim.py`: runs both notebooks inside Docker, marked slow
- `Dockerfile`, `requirements.txt`, and the `docker_*.sh` scripts: copied unchanged
  from `class_project/project_template`
  - Except `docker_name.sh`, which sets the image name `umd_project_gensim_project1`
- `notebook_skills.md`: how the `notebook.*` skills were used
- Each notebook is paired with a `.py` file by jupytext: edit one and sync the other

## Quick Start
- From the root of the repository, build the image and launch Jupyter:
  ```bash
  > cd class_project/msml610/Fall2026/projects/UmdTask782_MSML610_Fall2026_Gensim_Project1
  > ./docker_build.sh
  > ./docker_jupyter.sh
  ```
- Open http://localhost:8888, the default port of `docker_jupyter.sh`, and work
  through the notebooks in order:
  - `gensim.API.ipynb`
  - `gensim.example.ipynb`
- For more information on the Docker build system refer to the
  [Project template readme](/class_project/project_template/docker_scripts.README.md)
- The `docker_*.sh` scripts fail if the path of the repo contains a space
  - They source `utils.sh` through an unquoted path
  - In that case, run `docker run` directly, as in the section `## Tests`
- The first run downloads into `data/`, which is not committed:
  - The dataset
  - The GloVe vectors (128.1 MB)
- Loading the GloVe vectors took 39 s in the saved run, and up to 90 s in others

## Dataset
- Financial PhraseBank (Malo et al., 2014), file `Sentences_50Agree.txt`: 4,846
  sentences from company news, labeled negative, neutral, or positive
- The dataset is licensed CC BY-NC-SA 3.0, so `data/` is not committed
  - The notebooks download it from the Hugging Face dataset repo
    `takala/financial_phrasebank` on the first run
- Dropping the duplicates removes 10 rows, and 4,836 sentences remain:
  - 6 extra copies of sentences repeated with the same label
  - 4 copies of 2 sentences repeated with different labels
- The split is 80/20, stratified by label: 3,868 train and 968 test sentences
- Neutral is 59.4% of both sets, so always predicting neutral scores 0.594
  accuracy on the test set: this is the baseline to beat

## Gensim API Covered
| Object | What it does |
|--------|--------------|
| `Dictionary`, `doc2bow()` | Maps tokens to ids and builds bag-of-words vectors |
| `TfidfModel` | Reweights the counts by how rare each token is |
| `MatrixSimilarity` | Cosine similarity search over documents |
| `LdaModel`, `CoherenceModel` | Topic model, and a score of how interpretable the topics are |
| `Word2Vec`, `FastText` | Dense word vectors learned from the corpus |
| `KeyedVectors` | The vectors alone: query, save, load, and use pretrained GloVe |

## Notebooks
- `gensim.API.ipynb` has 10 parts:
  - Load a slice of the data, then `Dictionary`, `TfidfModel`, and
    `MatrixSimilarity`
  - `LdaModel` with `CoherenceModel`, `Word2Vec`, `FastText`, and `KeyedVectors`
  - Sentence features from word vectors, and a comparison with NLTK and SBert
- `gensim.example.ipynb` has 10 parts:
  - Load and prepare the data, then fit the majority-class and TF-IDF baselines
  - Train `Word2Vec`, build mean-vector features, and evaluate on the test set
  - A PCA word map, a check of the removed stop words, and pretrained GloVe vectors
  - A `vector_size` / `window` sweep, and one table with all the models

## Design Decisions
- Exact duplicates are dropped before the split, so no sentence is in both sets
- Every dictionary, model, and scaler is fit on the train set only
  - The GloVe vectors are pretrained: nothing is fit on them
- Skip-gram (`sg=1`) is used, since the default CBOW collapses on a corpus this small
- The mean-vector features go through a `StandardScaler` before the logistic
  regression
- The `Word2Vec` setting of the sweep is chosen on a validation split of the train
  set: the test set is scored once

## Results
| model | accuracy | macro-F1 |
|-------|----------|----------|
| majority class | 0.594 | 0.248 |
| TF-IDF + logistic regression | 0.737 | 0.638 |
| Word2Vec (mean vector) | 0.665 | 0.530 |
| GloVe (mean vector) | 0.680 | 0.596 |
| Word2Vec, tuned (200 dims, window 3) | 0.682 | 0.584 |

- TF-IDF is the best model: no mean-vector model beats it
- Opposite words such as "profit" and "loss" get close vectors, and the mean may
  blur them further
- Both models of Part 5 miss most of the small negative class:
  - TF-IDF finds 41% of it
  - `Word2Vec` finds 28%
- Keeping the direction and negation words ("up", "down", "not") helps TF-IDF a
  little: 0.749 accuracy and 0.667 macro-F1

## Tests
- Run the 23 unit tests in the project image, from the project folder
  - `pytest`, `gensim`, and `scikit-learn` are not in the image, so the command
    installs them first, in the throwaway container
  - The 2 `:ro` mounts replace the root `pyproject.toml` and `conftest.py`, which
    are symlinks to `helpers_root/` and check out as plain text files on Windows
  - `MSYS_NO_PATHCONV=1` is needed only in Git Bash on Windows
  ```bash
  > export MSYS_NO_PATHCONV=1
  > R="$(git rev-parse --show-toplevel)"
  > docker run --rm \
      -v "$R:/git_root" \
      -v "$R/helpers_root/pyproject.toml:/git_root/pyproject.toml:ro" \
      -v "$R/helpers_root/conftest.py:/git_root/conftest.py:ro" \
      -e PYTHONPATH=/git_root:/git_root/helpers_root \
      -w "/git_root/$(git rev-parse --show-prefix)" \
      gpsaggese/umd_project_gensim_project1:latest \
      bash -c "pip install -q gensim==4.4.0 scikit-learn==1.7.2 pytest && \
        python -m pytest test/test_gensim_utils.py"
  ```
- `test/test_docker_gensim.py` runs both notebooks inside Docker and is marked slow

## Limitations
- Every score comes from 1 split of 968 test sentences, so small gaps may not hold
- The sweep chose 200 dimensions, the largest size tried, so a larger one may help
- Loading the GloVe vectors takes 39 to 90 s on each run
