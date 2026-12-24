#!/usr/bin/env bash
# Show the power mode and, with --apply, switch the Orin Nano to MAXN SUPER and lock clocks.
#   sudo bash scripts/jetson_performance.sh           # show only
#   sudo bash scripts/jetson_performance.sh --apply   # nvpmodel -m 2 (MAXN SUPER, Orin Nano) + jetson_clocks
# MAXN SUPER needs JetPack 6.2+ (L4T 36.4.3+) and adequate cooling (keep the dev-kit fan connected).
# The mode survives reboots; jetson_clocks does not. Undo: sudo nvpmodel -m 0 (15 W) and reboot.
set -euo pipefail
nvpmodel -q || true
if [ "${1:-}" = "--apply" ]; then
  model=$(tr -d '\0' < /proc/device-tree/model)
  case "$model" in
    *"Orin Nano"*) nvpmodel -m 2 ;;
    *) echo "Not an Orin Nano ($model): check 'nvpmodel -p --verbose' for the MAXN mode id"; exit 1 ;;
  esac
  jetson_clocks
  nvpmodel -q
  jetson_clocks --show | head -20 || true
fi
