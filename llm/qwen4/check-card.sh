#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob
total_files=(/sys/class/drm/card[0-9]*/device/mem_info_vram_total)
if ((${#total_files[@]} != 1)); then
	echo "Qwen4 expected one AMD GPU and found ${#total_files[@]}." >&2
	exit 1
fi
# The driver can take a moment to release allocations after the previous worker exits.
for attempt in 1 2 3 4 5; do
	IFS= read -r used <"${total_files[0]%/*}/mem_info_vram_used"
	if ((used < 2 * 1024 * 1024 * 1024)); then
		exit 0
	fi
	if ((attempt < 5)); then
		sleep 0.5
	fi
done
echo "The R9700 is already using $((used / 1024 / 1024)) MiB of VRAM. Close the other GPU worker before starting Qwen4." >&2
exit 1
