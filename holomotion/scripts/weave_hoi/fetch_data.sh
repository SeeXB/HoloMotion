#!/usr/bin/env bash
# Official G1 Inspire single-object demonstration and held-out motion files.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd)
target=${WEAVE_ROOT:-"$root/data/weave"}
base=https://hf-mirror.com/datasets/appolyn/Weave/resolve/main
fetch() {
    local path=$1 digest=$2
    local dest="$target/$path"
    mkdir -p "$(dirname "$dest")"
    if [[ -f $dest ]]; then
        printf '%s  %s\n' "$digest" "$dest" | sha256sum --check
        return
    fi
    echo "Downloading $path from $base"
    local attempt
    for attempt in {1..8}; do
        if curl -fLsS --connect-timeout 20 --speed-limit 1024 --speed-time 90 \
                --continue-at - --output "$dest.part" "$base/$path"; then
            break
        fi
        echo "Retrying $path from the last byte (attempt $attempt)" >&2
        sleep 3
    done
    printf '%s  %s\n' "$digest" "$dest.part" | sha256sum --check
    mv "$dest.part" "$dest"
}
while read -r digest path; do
    fetch "$path" "$digest"
done < "$root/holomotion/scripts/weave_hoi/SHA256SUMS"
