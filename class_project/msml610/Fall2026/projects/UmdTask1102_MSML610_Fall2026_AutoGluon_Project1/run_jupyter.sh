#!/bin/bash
# Start JupyterLab inside the Docker container.

set -e

exec jupyter lab \
    --ip=0.0.0.0 \
    --port=8888 \
    --no-browser \
    --allow-root