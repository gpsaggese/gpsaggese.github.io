# NetworkX Tutorial

- NetworkX on a stock correlation network: does the structure of the 2024 graph
  predict which pairs of stocks become linked in 2025?

## Quick Start

- Type the commands without the leading `>`
- Clone the repository with `--recursive` into `~/src/umd_classes1`, or change the
  path below, then in a terminal (on Windows, a WSL terminal):
  ```bash
  > cd ~/src/umd_classes1/class_project/data605/Fall2026/projects/UmdTask959_DATA605_Fall2026_NetworkX_Link_Prediction_in_a_Stock_Correlation_Network
  > ./docker_build.sh
  > ./docker_jupyter.sh
  ```
- Open `http://localhost:8888` and run the notebooks in order:
  1. `networkx.API.ipynb`: the NetworkX API, and a comparison with igraph and
     NetworKit
  2. `networkx.example.ipynb`: link prediction on 100 S&P 500 stocks
- If JupyterLab opens at the top level, use <http://localhost:8888/lab/tree/git_root/class_project/data605/Fall2026/projects/UmdTask959_DATA605_Fall2026_NetworkX_Link_Prediction_in_a_Stock_Correlation_Network>
- JupyterLab autosaves runs; keep them or undo with `git restore networkx.*`
- The first code cell of each notebook installs pinned packages (needs network)
- To run a `.py` pair as a script, run the `pip` line of that cell first
- Run the unit tests:
  ```bash
  > PKGS="networkx==3.7 scipy==1.18.1 scikit-learn==1.9.1 igraph==1.0.0 networkit==11.3"
  > ./docker_cmd.sh "pip install -q $PKGS pytest==9.2.0 && cd /git_root/class_project/data605/Fall2026/projects/$(basename $PWD) && pytest test/test_networkx_utils.py"
  ```
- [`docs/EXPLAINER.md`](docs/EXPLAINER.md): method, results, and decisions
- [Docker setup](../../../../project_template/docker_scripts.README.md)

## Video

- [Video walkthrough](https://drive.google.com/file/d/1gQDfC7aNSsI6r5OHtwuBHbmwtTsNuAVg/view?usp=drive_link)
