# How to run your docker container

### Step 1: Default

- All commands should be run from inside the project directory
  ```bash
  > cd tutorials/$UmdTask822_DATA605_Fall2026_igraph_Project_Description
  ```

- To build the container for a project
  ```bash
  > cd $UmdTask822_DATA605_Fall2026_igraph_Project_Description
  # Build the container.
  > docker_build.sh
  # Build without cache (pass extra args after -v).
  > docker_build.sh --no-cache
  # Test the container.
  > docker_bash.sh ls
  ```

- Enable verbose (trace) output with `-v`
  ```bash
  > docker_build.sh -v
  > docker_bash.sh -v
  ```

- Get help for any docker script
  ```bash
  > docker_build.sh -h
  > docker_jupyter.sh -h
  ```

- Start Jupyter
  ```bash
  > docker_jupyter.sh
  # Go to localhost:8888
  ```

- Start Jupyter on a specific port with vim support
  ```bash
  > docker_jupyter.sh -p 8890 -u
  # Go to localhost:8890
  ```

### Step 1: Alternatively, if you have Windows
- Install/Open Docker Desktop
- In Powershell, navigate to project folder. Make sure you are in the folder with Dockerfile.
- Create container
  ```bash
  > docker run -it --rm -p 8888:8888 -v "${PWD}:/workspace" my-project:latest bash
  ```
- Move pointer to workspace. There should be a # to the left of your cursor.
  ```bash
  >  cd /workspace
  >  jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root
  ```
- Among the output, there should be a link that starts with "http://46c7efcfc840:8888/lab?token=". Copy what is left of that equals sign.
- Go to http://localhost:8888 in your browser.
- Paste your token id into the browser.


Get coding!


---
Older Code
----


# Summary
This directory contains a Docker-based development environment template with:

- Utility scripts for Docker operations (build, run, clean, push)
- Configuration files for Dockerfile and environment setup
- Jupyter notebook templates for standardized project development
- Shell utilities and Python helpers for container-based workflows

A guide to set up Docker-based projects using the template, customize it for
your needs, and maintain it over time.

## Description of Files
- `bashrc`
  - Bash configuration file enabling `vi` mode for command-line editing

- `copy_docker_files.py`
  - Python script for copying Docker configuration files to destination
    directories

- `docker_build.version.log`
  - Log file containing Python, `pip`, Jupyter, and package version information
    from Docker build

- `docker_cmd.sh`
  - Shell script for executing arbitrary commands inside Docker containers with
    volume mounting

- `docker_jupyter.sh`
  - Shell script for launching Jupyter Lab server inside Docker containers

- `docker_name.sh`
  - Configuration file defining Docker repository and image naming variables

- `Dockerfile`
  - Docker image build configuration with Ubuntu, Python, Jupyter, and project
    dependencies

- `etc_sudoers`
  - Sudoers configuration file granting passwordless sudo access for postgres
    user

- `docker_scripts.README.md`
  - Documentation file describing directory contents, files, and executable
    scripts

- `template_utils.py`
  - Python utility functions supporting tutorial notebooks with data processing
    and modeling helpers

- `template.API.ipynb`
  - Jupyter notebook template for API exploration and library usage examples

- `template.example.ipynb`
  - Jupyter notebook template for project examples and demonstrations

- `utils.sh`
  - Bash utility library with reusable functions for Docker operations
  - Provides centralized argument parsing (`parse_default_args`) for `-h` and
    `-v` flags used by all `docker_*.sh` scripts
  - Provides Jupyter configuration logic: vim keybindings, notification
    settings, and Docker run option builders
  - All `docker_*.sh`, `docker_jupyter.sh`, and `run_jupyter.sh` scripts across
    the repo source this file from `class_project/project_template/utils.sh`

## Container Engine

- The scripts support two container engines, controlled by the `DOCKER_ENGINE`
  environment variable:

| Value | CLI used | When |
|-------|----------|------|
| `docker` | `docker` | Linux default; set explicitly to force Docker on macOS |
| `apple` | `container` | macOS default (Apple's native container tool) |

- On macOS the engine defaults to `"apple"` if `DOCKER_ENGINE` is not set.
- On Linux the engine defaults to `"docker"`

- Override the engine explicitly:
  ```bash
  # Force Docker Desktop on macOS.
  > DOCKER_ENGINE=docker ./docker_build.sh

  # Force Apple containers on macOS (the default, but explicit).
  > DOCKER_ENGINE=apple ./docker_build.sh
  ```

- Note: multi-architecture builds (`DOCKER_BUILD_MULTI_ARCH=1`) always require
  the `docker` CLI (`docker buildx`) regardless of `DOCKER_ENGINE`

## Workflows
- All commands should be run from inside the project directory
  ```bash
  > cd tutorials/${PROJ}
  ```

- To build the container for a project
  ```bash
  > cd $PROJECT
  # Build the container.
  > docker_build.sh
  # Build without cache (pass extra args after -v).
  > docker_build.sh --no-cache
  # Test the container.
  > docker_bash.sh ls
  ```

- Enable verbose (trace) output with `-v`
  ```bash
  > docker_build.sh -v
  > docker_bash.sh -v
  ```

- Get help for any docker script
  ```bash
  > docker_build.sh -h
  > docker_jupyter.sh -h
  ```

- Start Jupyter
  ```bash
  > docker_jupyter.sh
  # Go to localhost:8888
  ```

- Start Jupyter on a specific port with vim support
  ```bash
  > docker_jupyter.sh -p 8890 -u
  # Go to localhost:8890
  ```

## How to Customize a Project Template
- Copy the template
  ```bash
  > cp -r class_project/project_template $TARGET
  ```

## Description of Executables

### `copy_docker_files.py`
- **What It Does**
  - Copies Docker configuration and utility files from project_template to a
    destination directory
  - Preserves all file permissions and attributes during copying
  - Creates destination directory if it doesn't exist

- Copy all Docker files to a target directory:
  ```bash
  > ./copy_docker_files.py --dst_dir /path/to/destination
  ```

- Copy with verbose logging:
  ```bash
  > ./copy_docker_files.py --dst_dir /path/to/destination -v DEBUG
  ```

### `docker_bash.sh`
- **What It Does**
  - Launches an interactive bash shell inside a Docker container
  - Mounts the current working directory as `/data` inside the container
  - Exposes port 8888 for potential services running in the container
  - Accepts `-h` (help) and `-v` (verbose/trace) flags via `parse_default_args`

- Launch bash shell in the container:
  ```bash
  > ./docker_bash.sh
  ```

- Launch with verbose output (prints each command):
  ```bash
  > ./docker_bash.sh -v
  ```

### `docker_build.sh`
- **What It Does**
  - Builds Docker container images using Docker BuildKit
  - Supports single-architecture builds (default) or multi-architecture builds
    (`linux/arm64`, `linux/amd64`)
  - Copies project files to temporary build directory and generates build logs
  - Accepts `-h` (help) and `-v` (verbose/trace) flags; any extra arguments
    after flags are forwarded to `docker build`

- Build container image for current architecture:
  ```bash
  > ./docker_build.sh
  ```

- Build without Docker layer cache:
  ```bash
  > ./docker_build.sh --no-cache
  ```

- Build multi-architecture image (requires setting `DOCKER_BUILD_MULTI_ARCH=1`
  in the script):
  ```bash
  > # Edit docker_build.sh to set DOCKER_BUILD_MULTI_ARCH=1
  > ./docker_build.sh
  ```

### `docker_clean.sh`
- **What It Does**

- Removes all Docker images matching the project's full image name
- Lists images before and after removal for verification
- Uses force removal to ensure cleanup completes

- Remove project's Docker images:
  ```bash
  > ./docker_clean.sh
  ```

### `docker_cmd.sh`
- **What It Does**
  - Executes arbitrary commands inside a Docker container
  - Mounts current directory as `/data` for accessing project files
  - Automatically removes container after command execution completes
  - Accepts `-h` (help) and `-v` (verbose/trace) flags; remaining arguments
    form the command to execute

- Run Python script inside container:
  ```bash
  > ./docker_cmd.sh python script.py --arg value
  ```

- List files in the container:
  ```bash
  > ./docker_cmd.sh ls -la /data
  ```

- Run tests inside container:
  ```bash
  > ./docker_cmd.sh pytest tests/
  ```

### `docker_exec.sh`
- **What It Does**
  - Attaches to an already running Docker container with an interactive bash
    shell
  - Finds the container ID automatically based on the image name
  - Useful for debugging or inspecting running containers
  - Accepts `-h` (help) and `-v` (verbose/trace) flags via `parse_default_args`

- Attach to running container:
  ```bash
  > ./docker_exec.sh
  ```

### `docker_jupyter.sh`
- **What It Does**
  - Launches Jupyter Lab server inside a Docker container
  - Supports custom port configuration (default 8888), vim keybindings, and
    custom directory mounting
  - Runs `run_jupyter.sh` script inside the container with specified options

- Start Jupyter on default port 8888:
  ```bash
  > ./docker_jupyter.sh
  ```

- Start Jupyter on custom port with vim bindings:
  ```bash
  > ./docker_jupyter.sh -p 8889 -u
  ```

- Start Jupyter with external directory mounted:
  ```bash
  > ./docker_jupyter.sh -d /path/to/notebooks -p 8889
  ```

- Start Jupyter in verbose mode:
  ```bash
  > ./docker_jupyter.sh -v -p 8890
  ```

### `docker_push.sh`
- **What It Does**
  - Authenticates to Docker registry using credentials from
    `~/.docker/passwd.$REPO_NAME.txt`
  - Pushes the project's Docker image to the remote repository
  - Lists images before pushing for verification

- Push container image to registry:
  ```bash
  > ./docker_push.sh
  ```

### `run_jupyter.sh`
- **What It Does**
  - Launches Jupyter Lab server with no authentication (token and password
    disabled)
  - Binds to all network interfaces (0.0.0.0) on port 8888
  - Allows root access for container environments
  - When `JUPYTER_USE_VIM=1`, verifies that `jupyterlab_vim` is installed
    before enabling vim keybindings; exits with an error if not found

- Start Jupyter Lab server (typically called from docker_jupyter.sh):
  ```bash
  > ./run_jupyter.sh
  ```

- Start with vim keybindings (requires `jupyterlab_vim` installed in the
  container):
  ```bash
  > JUPYTER_USE_VIM=1 ./run_jupyter.sh
  ```

### `utils.sh`
- **What It Does**
  - Central Bash library sourced by all `docker_*.sh` and `run_jupyter.sh`
    scripts across the repository
  - Provides `get_docker_engine` and `get_docker_cmd` for engine detection:
    reads `DOCKER_ENGINE` env var, auto-detects `"apple"` on macOS
  - Provides `parse_default_args` which adds `-h` (help) and `-v`
    (verbose/`set -x`) flags to every docker script
  - Provides `build_container_image`, `push_container_image`,
    `remove_container_image`, `kill_container`, `exec_container` utilities
  - Provides Jupyter configuration helpers: vim keybindings, notification
    suppression, and Docker run option builders

### `version.sh`
- **What It Does**
  - Reports version information for Python3, pip3, and Jupyter
  - Lists all installed Python packages with versions
  - Used during Docker image builds to log environment configuration

- Display version information:
  ```bash
  > ./version.sh
  ```

- Save version information to a log file:
  ```bash
  > ./version.sh 2>&1 | tee version.log
  ```

# Template Customization and Maintenance

## Quick Start for New Projects

### Step 1: Copy the Template
```bash
> cd class_project/project_template
> cp -r . /path/to/your/new/project
> cd /path/to/your/new/project
```

### Step 2: Choose a Base Image
The template's `Dockerfile` contains three base-image styles as separate
sections. The first (Python 3.12 slim) is active by default; the other two
are commented out for reference. Choose the one that best fits your project:

| Option | Section | Best For |
| --- | --- | --- |
| **Lightweight** (default) | Python 3.12 slim | Minimal Python environment; reduced image size |
| **Standard** | Ubuntu 24.04 + pip | Full Ubuntu environment with system tools |
| **Modern Package Manager** | Ubuntu 24.04 + uv | Fast dependency resolution with [uv](https://docs.astral.sh/uv/) |

**How to choose:**

- **Keep Python Slim** (default) to minimize image size and build time
- **Use Ubuntu + pip** if you need system-level tools (git, curl, graphviz, etc.)
- **Use Ubuntu + uv** if you want faster, more reliable dependency management

### Step 3: Set Up Your Dockerfile
- Uncomment the section you want to use in `Dockerfile`, and comment out (or
  delete) the other two sections
  ```bash
  > vim Dockerfile
  ```

- Add your dependencies following the "Python Dependencies Policy" below
  - In most cases do nothing here: install the packages from the notebook
  - Only if the dependencies are hard to maintain by hand, use
    `requirements.in` and `pip-compile`
  ```bash
  > echo "tensorflow\nprotobuf\nnumpy" > requirements.in
  > pip-compile requirements.in > requirements.txt
  ```

### Step 4: Keep Customization Minimal
- Only modify what's necessary for your project
- Keep `Dockerfile` and `requirements.txt` identical to the template unless the
  "Python Dependencies Policy" below says otherwise
- Keep `bashrc` and `etc_sudoers` as-is unless you need custom shell setup
- Keep base image and Python version unless you have specific requirements

## Python Dependencies Policy

### Goal
- Use always the same single Docker image, built from this template, with only
  the basic dependencies, for all the tutorials and class projects
  - Basic dependencies are the packages in the template `requirements.txt`
    (e.g., `numpy`, `pandas`, `matplotlib`, `seaborn`, `tqdm`, `ipywidgets`)
- A single image avoids building, storing, and maintaining one image per
  project, and keeps the container identical across projects

### Notebook Needs One or a Few Extra Packages
- This is the default case: install the packages directly in the notebook with
  `pip install`
  - Do not modify `requirements.txt` or `Dockerfile`
  - Pin the versions so that the notebook is reproducible
- Add a cell near the top of the notebook, after the `autoreload` cell, such as:
  ```python
  !pip install -q sympy==1.14.0

  import sympy
  print("sympy version: ", sympy.__version__)
  ```
- Install every third-party package imported by the notebook and by its paired
  `*_utils.py` file
- To automate this, use the Claude skill `notebook.fix_packages`

### Dependencies Are Hard to Maintain
- Use a project specific `requirements.txt` only when the dependencies are
  difficult to maintain by hand, e.g.,
  - Packages depend on each other and need compatible versions (e.g.,
    `tensorflow` with `numpy` and `protobuf`)
  - Many packages need to be installed together so that the `pip` resolver finds
    a consistent set
  - A long list of pinned transitive dependencies is needed
- In this case:
  - Write the direct dependencies in `requirements.in` and generate
    `requirements.txt` with `pip-compile`
  - Add a comment at the top of `requirements.txt` explaining why the file is
    needed
  - Build a dedicated image with `docker_build.sh`

### Dockerfile Changes
- Modify `Dockerfile` only for what `pip` cannot install (e.g., system tools
  installed with `apt-get`)
- Comment clearly why each addition is needed

### Summary
| Case                                            | Where to put the packages           |
| :---------------------------------------------- | :---------------------------------- |
| Basic dependencies (`numpy`, `pandas`, ...)     | Template `requirements.txt`, as is  |
| One or a few extra packages                     | `!pip install` cell in the notebook |
| Dependencies hard to maintain (inter-dependent) | Project `requirements.txt`          |
| System tools not installable with `pip`         | `Dockerfile` with a comment         |

## Understanding the Dockerfile Flow
Each Dockerfile follows the same structure. Here are the key stages:

### Stage 1: Base Image and System Setup
```dockerfile
FROM ubuntu:24.04  # or python:3.12-slim, depending on your requirement
ENV DEBIAN_FRONTEND noninteractive
RUN apt-get -y update && apt-get -y upgrade
```

- **Purpose**: Start with a clean base image and disable interactive
  installation prompts

- **When to customize**: Only change the base image or version if your project
  has specific requirements (different Ubuntu version, specific Python version,
  etc.)

### Stage 2: System Utilities (Ubuntu-based Dockerfiles Only)
```dockerfile
RUN apt install -y --no-install-recommends \
    sudo \
    curl \
    systemctl \
    gnupg \
    git \
    vim
```

- **Purpose**: Install essential system tools for development and container
  management

- **When to customize**: Add only if needed for your project
  - `postgresql-client`: for database connections
  - `graphviz`: for graph visualizations
  - `ffmpeg`: for media processing

- **Best practice**: Use `--no-install-recommends` to keep the image small

### Stage 3: Python and Build Tools (Ubuntu-based Dockerfiles Only)
```dockerfile
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3 \
    python3-pip \
    python3-dev \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*
```

- **Purpose**: Install Python 3, pip, and build tools needed for compiled
  packages

- **Why venv**: Creates an isolated Python environment separate from system
  Python

- **When to customize**: Rarely. Only change if you need a specific Python
  version (e.g., `python3.11` instead of `python3`)

### Stage 4: Virtual Environment Setup
```dockerfile
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN python -m pip install --upgrade pip
```

- **Purpose**: Create and activate an isolated virtual environment for your
  project

- **Why this matters**: Ensures reproducibility and prevents dependency
  conflicts across projects

- **When to customize**: Never. This is a standard best practice

### Stage 5: Jupyter Installation
```dockerfile
RUN pip install jupyterlab jupyterlab_vim
```

- **Purpose**: Install JupyterLab and the Vim keybinding extension for
  interactive development
  - `jupyterlab`: the main IDE for running notebooks in the browser
  - `jupyterlab_vim`: adds Vim-style navigation to notebook cells

- **Why in Dockerfile, not requirements.txt**: These are infrastructure
  packages (the IDE itself), not project-specific dependencies
  - Do NOT add `jupyterlab`, `jupyterlab-vim`, or `ipywidgets` to
    `requirements.txt`; they are already installed here

- **When to customize**:
  - **Remove** this line if your project doesn't use Jupyter
  - **Add more extensions** if needed (e.g., `jupyterlab-git`,
    `jupyterlab-variableinspector`)

### Stage 6: Project Dependencies
```dockerfile
COPY requirements.txt /install/requirements.txt
RUN pip install --no-cache-dir -r /install/requirements.txt
```

- **Purpose**: Install the basic Python packages shared by all projects

- **When to customize**: Rarely. Install one or a few extra packages from the
  notebook with `pip install`. Add them to `requirements.txt` only when the
  dependencies are hard to maintain (see "Python Dependencies Policy" above)

- **Best practice**:
  - **Pin all versions**: `numpy==1.24.0` (not `numpy>=1.20.0`)
  - **Use `--no-cache-dir`**: Reduces image size by skipping pip cache
  - **For complex dependencies**: Use `requirements.in` with `pip-tools` or
    `pip-compile`

- **Example requirements.txt**:
  ```text
  numpy==1.24.0
  pandas==2.0.0
  scikit-learn==1.2.2
  tensorflow==2.13.0
  ```

### Stage 7: Configuration
```dockerfile
COPY etc_sudoers /etc/sudoers
COPY bashrc /root/.bashrc
```

- **Purpose**: Apply custom bash configuration and sudo permissions

- **When to customize**:
  - **Edit `bashrc`**: to add aliases, environment variables, or custom prompt
  - **Edit `etc_sudoers`**: if additional users need passwordless sudo access

### Stage 8: Version Logging
```dockerfile
ADD version.sh /install/
RUN /install/version.sh 2>&1 | tee version.log
```

- **Purpose**: Document the exact versions of Python, pip, Jupyter, and all
  installed packages

- **What it logs**:
  - Python 3 version
  - Pip version
  - Jupyter version
  - Complete list of all installed Python packages

- **Why it matters**: Creates a detailed record of your container's environment
  for troubleshooting and reproducibility

- **How to use**: After building, review `version.log` to verify all
  dependencies installed correctly
  ```bash
  > docker build -t my-project .
  > cat version.log
  ```

- **Extending it**: If you need to log additional tools (MongoDB, Node.js,
  etc.), add them to `version.sh`:
  ```bash
  > echo "# mongo"
  > mongod --version
  ```

### Stage 9: Port Declaration
```dockerfile
EXPOSE 8888
```

- **Purpose**: Declare that the container uses port 8888 (informational for
  Docker)

- **When to customize**: Add additional ports if your application needs them
  (e.g., `EXPOSE 8888 5432 3000`)

## Best Practices: Keep It Simple

### The Core Principle
Only change what's necessary for your project. Everything else should inherit
from the template.

This approach:

- Makes Dockerfiles easier to understand and maintain
- Keeps images smaller and faster to build
- Simplifies future updates from the template
- Ensures consistency across similar projects

### How to Do It Right
| What                         | Where                        | Example                         |
| :--------------------------- | :--------------------------- | :------------------------------ |
| Few extra Python packages    | `pip install` in notebook    | `!pip install -q sympy==1.14.0` |
| Hard-to-maintain Python deps | `requirements.txt`           | `tensorflow==2.13.0`            |
| Jupyter + Vim (always there) | Dockerfile Stage 5           | `jupyterlab jupyterlab_vim`     |
| System tools                 | Dockerfile `apt-get` section | `postgresql-client`             |
| Shell aliases                | `bashrc`                     | `alias jlab="jupyter lab"`      |
| Custom scripts               | `scripts/` directory         | Setup or initialization scripts |
| User permissions             | `etc_sudoers`                | Grant passwordless sudo         |

- **Do NOT add to `requirements.txt`**: `jupyterlab`, `jupyterlab-vim`,
  `jupyterlab_vim`, or `ipywidgets` — these are Jupyter infrastructure packages
  and are already installed in Stage 5 of the Dockerfile

### Wrong Vs. Right Approach
- **Wrong**: Embed everything in the Dockerfile
  ```dockerfile
  RUN pip install my-package && python my_setup.py && npm install
  ```

- **Right**: Use separate files and keep Dockerfile clean
  ```dockerfile
  COPY requirements.txt /install/
  RUN pip install -r /install/requirements.txt
  COPY scripts/setup.sh /install/
  RUN /install/setup.sh
  ```

## .Dockerignore Policy

### Why It Matters
The `.dockerignore` file prevents unnecessary files from being added to the
Docker build context:

- **Reduces build time**: Fewer files to transfer to Docker daemon
- **Reduces image size**: Only necessary files are included
- **Improves security**: Prevents leaking sensitive data

### What to Exclude: Category Breakdown
- Python Artifacts (Always Exclude)
  ```verbatim
  __pycache__/
  *.pyc
  *.pyo
  *.pyd
  ```
  - Why: Compiled bytecode generated at runtime. Regenerated in container, adds
    bloat

- Virtual Environments (Always Exclude)
  ```verbatim
  venv/
  .venv/
  env/
  .env/
  ```
  - Why: Local venvs aren't portable to containers. The Dockerfile creates its
    own

- Jupyter Checkpoints (Always Exclude)
  ```verbatim
  .ipynb_checkpoints/
  ```
  - Why: Auto-generated by Jupyter, not needed in the image

- Git and Version Control (Always Exclude)
  ```verbatim
  .git/
  .gitignore
  .gitattributes
  ```
  - Why: Repository history not needed at runtime

- Docker Build Scripts (Always Exclude)
  ```verbatim
  docker_build.sh
  docker_push.sh
  docker_clean.sh
  docker_exec.sh
  docker_cmd.sh
  docker_bash.sh
  docker_jupyter.sh
  docker_name.sh
  Dockerfile.*
  ```
  - Why: Local development scripts don't run inside the container

- Large Data Files (Recommended)
  ```verbatim
  data/
  *.csv
  *.pkl
  *.h5
  *.parquet
  ```
  - Why: Don't ship large training and test data in the image. Mount via volume
    instead
  - Best practice: `bash     > docker run -v /path/to/data:/data my-image     `

- Test Files (Project-Dependent)
  ```verbatim
  tests/
  tutorials/
  ```
  - Why: Exclude if tests don't run in the container
  - When to include: If CI and CD runs tests inside the container

- Documentation (Recommended)
  ```verbatim
  README.md
  docs/
  *.md
  ```
  - Why: Not needed at runtime
  - Exception: Only keep if your app reads these files at runtime

- Generated Files (Always Exclude)
  ```verbatim
  *.log
  *.tmp
  *.cache
  build/
  dist/
  ```
  - Why: Generated at runtime, not needed in the image

## Workflow: From Template to Your Project

### Complete Setup Checklist
- Copy the template
  ```bash
  > cp -r project_template my-new-project
  > cd my-new-project
  ```

- Review the base-image sections in the single `Dockerfile`
  ```verbatim
  Python 3.12 slim (default, active)
  Ubuntu 24.04 + pip (commented out)
  Ubuntu 24.04 + uv (commented out)
  ```

- Uncomment the section you want to use
  ```bash
  > vim Dockerfile
  ```

- Add your dependencies: install them from the notebook with `pip install`
  and edit `requirements.txt` only if they are hard to maintain (see "Python
  Dependencies Policy")
  ```bash
  > pip freeze > requirements.txt
  ```

- Configure `.dockerignore`: Review the template `.dockerignore` and add your
  project-specific exclusions (e.g., data directories)

- Test the build
  ```bash
  > docker build -t my-project:latest .
  > docker run -it my-project:latest bash
  ```

- Test Jupyter (if using)
  ```bash
  > ./docker_jupyter.sh -p 8888
  ```

- Document customizations in your project README:
  - Base image chosen and why
  - Key dependencies
  - Any Dockerfile modifications
  - How to build and run

## Maintaining Your Setup

### Document Any Changes
- If you modify the Dockerfile, add explanatory comments:
  ```dockerfile
  # Custom: PostgreSQL client for database access
  postgresql-client \

  # Custom: Node.js for frontend builds
  nodejs \
  ```

### Monitor Package Versions
- After each build, review `version.log`:
  ```bash
  > docker build -t my-project .
  > cat version.log
  ```

### Keep `.dockerignore` Updated
- If you add new directories or files, update `.dockerignore`. Add to
  `.dockerignore` if the directory shouldn't be in the image:
  ```verbatim
  data/
  cache/
  .temp/
  ```

### Contribute Improvements Back
When you improve your project's Docker setup:

- Test thoroughly in your project
- Document the improvement clearly
- Submit back to `project_template`
- Other projects can adopt it when they update

Example improvements:

- Better way to install TensorFlow with GPU support
- Optimized `.dockerignore` for data science projects
- Security hardening (non-root user setup)

## Troubleshooting

### Build Is Slow
- Check `.dockerignore`: Ensure large directories (data/, .git/) are excluded
- Check Docker daemon: Verify Docker is running properly
- Check layer caching: Docker reuses cached layers; avoid changing early layers

### Image Is Too Large
- Check layer sizes:
  ```bash
  > docker history my-project:latest
  ```

- Remove unnecessary packages, or keep the Python 3.12 slim section active in `Dockerfile`

### Package Not Found Error
- Verify package name in PyPI (packages are case-sensitive)
- Check Python version compatibility
- Pin specific version if needed

### Permission Issues in Container
- Check `etc_sudoers`: Ensure user has appropriate permissions
- Check file ownership: Ensure COPY doesn't create root-only files

### Jupyter Won't Connect
- Run Jupyter
  ```bash
  > ./docker_jupyter.sh -p 8888
  ```

- Verify http://localhost:8888 (not https). Check firewall if remote access
  needed

### Vim Keybindings Not Working
- If `run_jupyter.sh` exits with `ERROR: jupyterlab_vim is not installed`, it
  means `jupyterlab_vim` is missing from the container image
- Make sure `jupyterlab_vim` is installed in the Dockerfile:
  ```dockerfile
  RUN pip install jupyterlab jupyterlab_vim
  ```
- Rebuild the image after adding the package:
  ```bash
  > ./docker_build.sh
  ```
