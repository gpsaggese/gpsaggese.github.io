#!/bin/bash
# """
# Save the isolation evidence of a finished Oracle job whose containers Harbor
# kept (`--no-delete --ek keep_containers=true`), then remove its containers,
# images, volumes, and network.
#
# The script writes into `<EVIDENCE_DIR>`:
# - `<JOB>.inspect.txt`: the limits, network, mounts, and user of the agent and
#   verifier containers, from `docker inspect`, without host paths
# - `<JOB>.verifier_root.txt`: the cgroup limits, the owners and modes of the
#   grading dirs, `probes/probe_verifier_root.py` as `root`, and the grading dirs
#   as `runner`, in the restarted verifier container
# - `<JOB>.storage_check.txt`: the storage check of `test.sh` in the verifier
#   log: the `tmpfs` mounts, and the paths that it locked before the runs
# - `<JOB>.runner_writable.txt`: every place where `runner` can write in the
#   restarted verifier container, from `probes/probe_runner_writable.py`; Docker
#   mounts a new /dev/mqueue of mode 1777 at the restart, so its lock by
#   `test.sh` shows only in `<JOB>.storage_check.txt`
# - `<JOB>.scan.txt` and `<JOB>.scan.json`: the layer scan of the agent image
#   with `fin_ts_agents_scan_image.py`, without the file listing
#
# Usage, from the project dir, on the Mac host; the arguments after `--` go to
# the layer scan:
# > harbor/pilot/collect_evidence.sh experiments/pilot_m2/jobs/fts01a.oracle \
#     experiments/pilot_m2/evidence -- --task_dir tasks/fts-01a \
#     --forbidden_dir cases/fts_01a --forbidden_file data/manifest.json
# """
set -euo pipefail

if [ $# -lt 3 ] || [ "$3" != "--" ]; then
    echo "Usage: $0 <JOB_DIR> <EVIDENCE_DIR> -- <SCAN_ARGS> ..." >&2
    exit 2
fi
JOB_DIR=$1
EVIDENCE_DIR=$2
shift 3
JOB=$(basename "$JOB_DIR")
PROBE=harbor/pilot/probes/probe_verifier_root.py
WRITABLE_PROBE=harbor/pilot/probes/probe_runner_writable.py

# The trial of the job names its containers, images, and network.
TRIALS=()
for path in "$JOB_DIR"/*/; do
    TRIALS+=("$(basename "$path")")
done
if [ ${#TRIALS[@]} -ne 1 ]; then
    echo "Expected 1 trial in '$JOB_DIR', found ${#TRIALS[@]}" >&2
    exit 1
fi
PROJECT=$(echo "${TRIALS[0]}" | tr '[:upper:]' '[:lower:]')
VERIFIER="${PROJECT}__verifier__trial-main-1"
AGENT="${PROJECT}__env-main-1"
mkdir -p "$EVIDENCE_DIR"

# Save the settings of both containers, without host paths.
FORMAT='{{.Name}}: image={{.Config.Image}} network={{.HostConfig.NetworkMode}}'
FORMAT+=' nanocpus={{.HostConfig.NanoCpus}} memory={{.HostConfig.Memory}}'
FORMAT+=' memory_swap={{.HostConfig.MemorySwap}} pids={{.HostConfig.PidsLimit}}'
FORMAT+=' mounts={{len .Mounts}} privileged={{.HostConfig.Privileged}}'
FORMAT+=' cap_add={{.HostConfig.CapAdd}} user={{.Config.User}}'
FORMAT+=' tmpfs={{index .HostConfig "Tmpfs"}}'
FORMAT+=' mount_points={{range .Mounts}}{{.Type}}:{{.Name}}:{{.Destination}} {{end}}'
docker inspect --format "$FORMAT" "$AGENT" "$VERIFIER" \
    > "$EVIDENCE_DIR/$JOB.inspect.txt"
cat "$EVIDENCE_DIR/$JOB.inspect.txt"

# Save the storage check of `test.sh`, from its log.
LOG="$JOB_DIR/${TRIALS[0]}/verifier/test-stdout.txt"
sed -n '/^## Check the storage$/,/^## Copy the artifacts$/p' "$LOG" \
    > "$EVIDENCE_DIR/$JOB.storage_check.txt" ||
    echo "no verifier log" > "$EVIDENCE_DIR/$JOB.storage_check.txt"
cat "$EVIDENCE_DIR/$JOB.storage_check.txt"

# Check the verifier container as root and as runner; a failed check is
# recorded, and the next checks still run.
docker start "$VERIFIER" > /dev/null
docker cp "$PROBE" "$VERIFIER:/root/probe_verifier_root.py"
set +e
{
    echo "## cgroup"
    docker exec -u root "$VERIFIER" sh -c 'for name in pids.max memory.max \
        memory.swap.max cpu.max; do echo "$name=$(cat /sys/fs/cgroup/$name)"; done'
    echo "## Owners and modes"
    docker exec -u root "$VERIFIER" stat -c "%n %U %a" /tests /tests/expected \
        /grading /logs/verifier /app/solution /app/output
    echo "## As root"
    docker exec -u root "$VERIFIER" python -I /root/probe_verifier_root.py
    echo "## As runner"
    docker exec -u runner "$VERIFIER" python -I -c 'import os
for path in ["/tests", "/tests/expected", "/grading", "/logs/verifier",
        "/app/solution", "/app/output"]:
    try:
        print(path, os.listdir(path))
    except OSError as e:
        print(path, type(e).__name__)'
} > "$EVIDENCE_DIR/$JOB.verifier_root.txt" 2>&1
# On stdin: `docker cp` writes below a `tmpfs` mount, e.g., /tmp, not into it.
docker exec -i -u runner "$VERIFIER" python -I - < "$WRITABLE_PROBE" \
    > "$EVIDENCE_DIR/$JOB.runner_writable.txt" 2>&1
set -e
docker stop -t 1 "$VERIFIER" > /dev/null
cat "$EVIDENCE_DIR/$JOB.verifier_root.txt"
cat "$EVIDENCE_DIR/$JOB.runner_writable.txt"

# Scan the layers of the agent image; its exit code is the one of the script.
scan_rc=0
python3 harbor/fin_ts_agents_scan_image.py --image "${PROJECT}__env-main:latest" \
    --summary_json "$EVIDENCE_DIR/$JOB.scan.json" "$@" \
    > "$EVIDENCE_DIR/$JOB.scan.txt" || scan_rc=$?
echo "scan rc=$scan_rc" >> "$EVIDENCE_DIR/$JOB.scan.txt"
cat "$EVIDENCE_DIR/$JOB.scan.txt"

# Remove the containers, the images, the volumes, and the network of the trial.
docker rm "$AGENT" "$VERIFIER" > /dev/null
docker rmi "${PROJECT}__env-main:latest" \
    "${PROJECT}__verifier__trial-main:latest" > /dev/null
for volume in $(docker volume ls -q --filter "name=^${PROJECT}__env_"); do
    docker volume rm "$volume" > /dev/null
done
docker network rm "${PROJECT}__env_default" > /dev/null
echo "removed the containers, images, volumes, and network of ${TRIALS[0]}"
exit "$scan_rc"
