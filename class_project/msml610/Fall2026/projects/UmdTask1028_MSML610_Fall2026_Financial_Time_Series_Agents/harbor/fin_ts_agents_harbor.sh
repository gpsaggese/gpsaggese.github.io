#!/bin/bash
# """
# Run the pinned Harbor 0.27.0 on the Mac host with its telemetry off.
#
# Harbor 0.27.0 sends usage telemetry to PostHog by default; `HARBOR_TELEMETRY=0`
# turns it off. The script refuses the commands and flags that talk to Harbor's
# hosted services, as the command or anywhere in the arguments, e.g., `harbor
# jobs upload`. `harbor/pilot/run_harbor_local_probe.py` refuses the same words.
#
# Harbor runs with a clean environment: only the variables of `ALLOWED_VARS`
# reach it, plus `HARBOR_TELEMETRY=0`, so that no token or endpoint of the host
# shell, e.g., `ANTHROPIC_BASE_URL`, reaches Harbor or an agent container.
#
# Usage, from the project dir:
# > harbor/fin_ts_agents_harbor.sh run -p tasks -a oracle \
#     --jobs-dir experiments/oracle/jobs --job-name oracle
# """
set -euo pipefail

HARBOR_BIN=${FIN_TS_AGENTS_HARBOR_BIN:-$HOME/.local/share/fin_ts_agents/harbor-0.27.0/bin/harbor}
# Commands and flags of the hosted services; a flag is also refused as
# `<FLAG>=<VALUE>`.
REFUSED_COMMANDS=(upload publish hub auth download sync login logout)
REFUSED_FLAGS=(--upload --launch --share --server --public)
# Variables of the host that Harbor gets, if set: the paths, the locale, and the
# Docker client settings.
ALLOWED_VARS=(PATH HOME USER LOGNAME TMPDIR TERM LANG LC_ALL LC_CTYPE
    DOCKER_HOST DOCKER_CONTEXT DOCKER_CONFIG DOCKER_CERT_PATH DOCKER_TLS_VERIFY)

refuse() {
    # """
    # Print why an argument is refused and exit with code 2.
    #
    # :param arg: the refused argument
    # """
    echo "Refusing '$1': no hosted service of Harbor is used" >&2
    exit 2
}

# Refuse the hosted services anywhere in the arguments.
for arg in "$@"; do
    for command in "${REFUSED_COMMANDS[@]}"; do
        if [ "$arg" = "$command" ]; then
            refuse "$arg"
        fi
    done
    for flag in "${REFUSED_FLAGS[@]}"; do
        if [ "$arg" = "$flag" ] || [[ "$arg" == "$flag="* ]]; then
            refuse "$arg"
        fi
    done
done

# Run Harbor with the allowed variables only and the telemetry off.
env_args=()
for name in "${ALLOWED_VARS[@]}"; do
    if [ -n "${!name+x}" ]; then
        env_args+=("$name=${!name}")
    fi
done
# `${a[@]+"${a[@]}"}` keeps an empty array valid with `set -u` in bash 3.2.
exec env -i ${env_args[@]+"${env_args[@]}"} HARBOR_TELEMETRY=0 "$HARBOR_BIN" "$@"
