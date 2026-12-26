#!/bin/bash
# Name and tag of the benchmark image, sourced by build.sh and run_tests.sh.
# Bump IMAGE_TAG on every change of Dockerfile or requirements.txt.
IMAGE_NAME=fin_ts_agents_bench
IMAGE_TAG=0.1.0
IMAGE="${IMAGE_NAME}:${IMAGE_TAG}"
