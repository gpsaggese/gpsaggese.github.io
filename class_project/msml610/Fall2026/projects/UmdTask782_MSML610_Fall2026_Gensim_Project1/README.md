# Gensim Tutorial

- This folder teaches Gensim in 60 minutes: it classifies financial news sentences
  from the Financial PhraseBank as negative, neutral, or positive with Word2Vec
  sentence vectors, and compares them with a TF-IDF baseline

## Quick Start
- From the root of the repository, change your directory to the project folder:
  ```bash
  > cd class_project/msml610/Fall2026/projects/UmdTask782_MSML610_Fall2026_Gensim_Project1
  ```
- Build the Docker image:
  ```bash
  > ./docker_build.sh
  ```
- Run the container and launch Jupyter:
  ```bash
  > ./docker_jupyter.sh
  ```
- For more information on the Docker build system refer to the
  [Project template readme](/class_project/project_template/docker_scripts.README.md)

## Tutorial Notebooks
- Work through the notebooks in order:
  1. [`gensim.API.ipynb`](gensim.API.ipynb): the Gensim API with `Dictionary`,
     `TfidfModel`, `MatrixSimilarity`, `LdaModel`, `CoherenceModel`, `Word2Vec`,
     `FastText`, and `KeyedVectors`
  2. [`gensim.example.ipynb`](gensim.example.ipynb): the sentiment classifier
     end to end, with the baselines, the evaluation, the PCA word map, the
     pretrained GloVe vectors, and a `vector_size` / `window` sweep of `Word2Vec`
  - [`gensim_utils.py`](gensim_utils.py): helper functions called by both notebooks
- The first run downloads the dataset and the GloVe vectors (128.1 MB) into
  `data/`, which is not committed; loading the GloVe vectors takes 40 to 90 s
- How the `notebook.*` skills were used: [`notebook_skills.md`](notebook_skills.md)
