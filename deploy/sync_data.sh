#!/usr/bin/env bash
# Copy the data the public map needs from this machine to the server (about 30 GB the first time, then only changes).
# Usage: deploy/sync_data.sh user@server [/srv/hazardmap]
# Left out on purpose:
#   - the Bellwether partner rasters (SBFire_SJSU-*): partner data, never on a public server
#   - raw/ downloads and logs: only needed to rebuild the cache
#   - derived/firesim/: internal research runs
set -euo pipefail
DEST=${1:?usage: sync_data.sh user@server [/srv/hazardmap]}
ROOT=${2:-/srv/hazardmap}
SRC=${GEODATA_ROOT:-/data/wildfire_benchmark_data/ca}
HERE=$(cd "$(dirname "$0")/.." && pwd)

rsync -avh --partial --info=progress2 \
  --exclude 'raw/' --exclude 'logs/' --exclude 'derived/firesim/' \
  "$SRC/" "$DEST:$ROOT/data/ca/"
# Bay Area building footprints used by the location summary (gitignored, so not in the clone)
rsync -avh "$HERE/data/ms_buildings_bayarea.parquet" "$DEST:$ROOT/app/data/"
