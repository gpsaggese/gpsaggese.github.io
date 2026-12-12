#!/usr/bin/env bash
# """
# Start an M4 stage in a detached tmux session that survives an SSH disconnect.
#
# On this VM linger is off, so `systemd-run --user` units stop 10 s after the
# last login session ends; a tmux session keeps running (KillUserProcesses is
# false). Memory is capped with `ulimit -v` instead of a cgroup.
#
# --live: before starting, checks that milestone2/.env exists with mode 600
# (never reads it here); inside the session it loads that file for this run
# only and runs `scripts/run_m4_stage.py --live`. The key is never printed.
# --dry-run: the same session mechanics with the mocked provider and no key.
#
# Usage (from milestone4/):
# > bash scripts/launch_m4_stage.sh m4_sokoban_pilot_v1 --live
# Reattach read-only (detach with Ctrl-b, then d):
# > tmux attach -r -t m4_sokoban_pilot_v1
# Progress, read-only:
# > .venv/bin/python scripts/stage_status.py --stage m4_sokoban_pilot_v1
# """
set -euo pipefail

M4="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$(cd "$M4/../milestone2" && pwd)/.env"
# Address-space cap in KiB (4 GiB of the VM's 6 GB RAM); a run peaks near 0.25 GB.
MEM_KB=4194304

# Inside the tmux session: cap memory, load the key (live only), run, log.
if [ "${1:-}" = "--inside" ]; then
  STAGE="$2"
  MODE="$3"
  # Same mode names as the runner's files: run_live.log, run_dryrun.log.
  if [ "$MODE" = "--live" ]; then NAME=live; else NAME=dryrun; fi
  LOG="$M4/experiments/$STAGE/run_$NAME.log"
  ulimit -v "$MEM_KB"
  if [ "$MODE" = "--live" ]; then
    set -a
    # shellcheck disable=SC1090
    . "$ENV_FILE"
    set +a
  fi
  cd "$M4"
  echo "start $(date -u +%FT%TZ) $STAGE $MODE (ulimit -v $MEM_KB)" | tee -a "$LOG"
  set +e
  .venv/bin/python scripts/run_m4_stage.py --stage "$STAGE" "$MODE" 2>&1 | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  set -e
  echo "end $(date -u +%FT%TZ) exit code $rc" | tee -a "$LOG"
  exit "$rc"
fi

# Outside: check the stage and the key file, then start the session.
STAGE="${1:?usage: launch_m4_stage.sh <stage> --live|--dry-run}"
MODE="${2:?usage: launch_m4_stage.sh <stage> --live|--dry-run}"
case "$MODE" in
  --live | --dry-run) ;;
  *) echo "mode must be --live or --dry-run" >&2; exit 2 ;;
esac
if [ ! -f "$M4/experiments/$STAGE/experiment_manifest.json" ]; then
  echo "no stage $STAGE" >&2
  exit 2
fi
if [ "$MODE" = "--live" ]; then
  if [ ! -f "$ENV_FILE" ]; then
    echo "missing $ENV_FILE" >&2
    exit 2
  fi
  perm="$(stat -c %a "$ENV_FILE")"
  if [ "$perm" != 600 ]; then
    echo "$ENV_FILE has mode $perm, not 600" >&2
    exit 2
  fi
fi
if tmux has-session -t "=$STAGE" 2>/dev/null; then
  echo "tmux session $STAGE already exists: check it, then tmux kill-session -t $STAGE" >&2
  exit 2
fi
# Keep the pane after the run ends, so its last lines and exit code stay
# readable; one command sequence, so the option is set before the run can end.
tmux new-session -d -s "$STAGE" -x 200 -y 50 \
  "bash '$M4/scripts/launch_m4_stage.sh' --inside '$STAGE' '$MODE'" \; \
  set-option -w remain-on-exit on >/dev/null
echo "started tmux session $STAGE ($MODE)"
