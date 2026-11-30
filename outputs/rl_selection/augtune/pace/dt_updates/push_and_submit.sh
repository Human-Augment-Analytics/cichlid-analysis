#!/bin/bash
# Run locally from the dt-combo worktree (needs the GT VPN): copy the tracked source files (no outputs/, no data/) to
# PACE ~/scratch/cichlid-dt-updates, then run remote_submit.sh there through one ssh.
#   bash outputs/rl_selection/augtune/pace/dt_updates/push_and_submit.sh
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
here=outputs/rl_selection/augtune/pace/dt_updates
git ls-files | grep -v -E '^(outputs|data)/' > "$here/push_files.txt"
echo "$(wc -l < "$here/push_files.txt") files"
ssh gatech 'mkdir -p ~/scratch/cichlid-dt-updates ~/scratch/cichlid-dt-updates-data'
rsync -a --checksum --files-from="$here/push_files.txt" ./ gatech:scratch/cichlid-dt-updates/
# Pose tables (and their .json notes) of the 7 cross-validation videos, as used on Modal.
data=/Users/ding/omscs-rs/cichlid-analysis/outputs/generalizability/data
(cd "$data" && ls 0007_vid* 0031_vid*.parquet 0037_vid* vid3-v13_d13* vid5-v07_d05* vid6-v18_d18* vid7-v02_d00* \
    | grep -E '\.parquet(\.json)?$') > "$here/data_files.txt"
rsync -a --copy-links --files-from="$here/data_files.txt" "$data/" gatech:scratch/cichlid-dt-updates-data/  # --copy-links: some local pose tables are links
ssh gatech 'bash -s' < "$here/remote_submit.sh"
