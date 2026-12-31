#!/usr/bin/env bash
# Only for the dedicated, prepared lease. One atomic claim, no implicit retries.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
: "${TR_INSTANCE:?missing authorized lease}"
: "${CONTAINER_ID:?missing container}"
[[ "$TR_INSTANCE" == "$CONTAINER_ID" && -f prepared.ok && ! -e records && ! -e start.claim ]]
.env/bin/python -B release.py preflight
mkdir start.claim
nohup bash -c '.env/bin/python -B -u release.py run > controller.log 2>&1; rc=$?; printf "%s\n" "$rc" > controller.exit.tmp; mv controller.exit.tmp controller.exit; exit "$rc"' < /dev/null > launch.log 2>&1 &
echo "$!" > launcher.pid
cat launcher.pid
