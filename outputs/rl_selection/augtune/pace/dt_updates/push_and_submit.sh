#!/bin/bash
# Run locally from the dt-combo worktree (needs the GT VPN): copy the tracked source files (no outputs/, no data/) to
# PACE ~/scratch/cichlid-dt-updates, then run remote_submit.sh there through one ssh.
#   bash outputs/rl_selection/augtune/pace/dt_updates/push_and_submit.sh
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
here=outputs/rl_selection/augtune/pace/dt_updates
git ls-files | grep -v -E '^(outputs|data)/' > "$here/push_files.txt"
echo "$(wc -l < "$here/push_files.txt") files"
ssh gatech 'mkdir -p ~/scratch/cichlid-dt-updates'
rsync -a --checksum --files-from="$here/push_files.txt" ./ gatech:scratch/cichlid-dt-updates/
ssh gatech 'bash -s' < "$here/remote_submit.sh"
