#!/bin/bash
# """
# Run the pinned Harbor 0.27.0 on the Mac host with its telemetry off.
#
# Harbor 0.27.0 sends usage telemetry to PostHog by default; `HARBOR_TELEMETRY=0`
# turns it off. The script refuses the commands and flags that talk to Harbor's
# hosted services, as the command or anywhere in the arguments, e.g., `harbor
# jobs upload`. `harbor/pilot/run_harbor_local_probe.py` refuses the same words.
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

# Run Harbor with the telemetry off.
export HARBOR_TELEMETRY=0
exec "$HARBOR_BIN" "$@"
