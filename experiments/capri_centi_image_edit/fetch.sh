#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: fetch.sh [--size] [--dest DIR] [pilot|scene|maskedit|magic-dev|all]'
    echo 'Default: pilot (one MaskEdit scene training shard and one test shard).'
}

here=$(cd -- "$(dirname -- "$0")" && pwd)
dest="$here/data"
cache="$here/.cache"
profile=
size_only=false
while (( $# )); do
    case "$1" in
        --size) size_only=true ;;
        --dest)
            if (( $# < 2 )) || [[ -z $2 ]]; then usage >&2; exit 2; fi
            dest=$2
            shift ;;
        --help|-h) usage; exit 0 ;;
        pilot|scene|maskedit|magic-dev|all)
            if [[ -n $profile ]]; then usage >&2; exit 2; fi
            profile=$1 ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done
profile=${profile:-pilot}

mask_repo=ReyChiaro/MaskEdit-10k
mask_rev=3e0c54f7a6aeca5fb3e12758cb93d0be14310f55
magic_repo=osunlp/MagicBrush
magic_rev=6c254560879df7851233ea0fd2ae2a62764d0ef2
mkdir -p -- "$cache"
work=$(mktemp -d "$cache/request.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
plan="$work/files.tsv"
: > "$plan"

plan_repo() {
    local repo=$1 rev=$2 pattern=$3 count=$4
    local manifest="$cache/$rev.json"
    if [[ ! -f $manifest ]] || ! jq -e --arg rev "$rev" '.sha == $rev and (.siblings | type == "array")' "$manifest" >/dev/null; then
        curl -fLsS --retry 3 "https://huggingface.co/api/datasets/$repo/revision/$rev?blobs=true" -o "$work/manifest.json"
        jq -e --arg rev "$rev" '.sha == $rev and (.siblings | type == "array")' "$work/manifest.json" >/dev/null
        mv -f -- "$work/manifest.json" "$manifest"
    fi
    jq -er --arg repo "$repo" --arg rev "$rev" --arg pattern "$pattern" --argjson n "$count" '
        [.siblings[] | select(.rfilename | test($pattern))] | sort_by(.rfilename) |
        if length == $n and all(.[];
            (.rfilename | test("^data/[a-zA-Z0-9_/-]+\\.parquet$")) and
            (.size | type == "number" and . > 0) and (.lfs.sha256 | test("^[a-f0-9]{64}$")))
        then .[] | [$repo, $rev, .rfilename, .size, .lfs.sha256] | @tsv
        else error("unexpected shard count, path, size or checksum for " + $repo) end' "$manifest" >> "$plan"
}

case "$profile" in
    pilot) plan_repo "$mask_repo" "$mask_rev" '^data/scene/(train|test)-00000-of-[0-9]+\.parquet$' 2 ;;
    scene) plan_repo "$mask_repo" "$mask_rev" '^data/scene/.*\.parquet$' 60 ;;
    maskedit|all) plan_repo "$mask_repo" "$mask_rev" '^data/.*\.parquet$' 111 ;;
esac
if [[ $profile == magic-dev || $profile == all ]]; then
    plan_repo "$magic_repo" "$magic_rev" '^data/dev-.*\.parquet$' 4
fi

awk -F '\t' -v profile="$profile" '{ total += $4 } END {
    printf "%s: %d shards, %.0f bytes (%.3f GB, %.3f GiB)\n", profile, NR, total, total/1e9, total/1073741824
}' "$plan"
if "$size_only"; then exit 0; fi

mkdir -p -- "$dest"
exec 9>"$dest/.fetch.lock"
flock 9

verified() {
    local file=$1 bytes=$2 sha=$3 digest
    [[ -f $file && $(stat -c %s -- "$file") == "$bytes" ]] || return 1
    digest=$(sha256sum < "$file") || return 1
    [[ ${digest%% *} == "$sha" ]]
}

while IFS=$'\t' read -r repo rev path bytes sha; do
    file="$dest/$repo/$path"
    if verified "$file" "$bytes" "$sha"; then
        echo "Verified $repo/$path"
        continue
    fi
    mkdir -p -- "$(dirname -- "$file")"
    part="$file.part"
    url="https://huggingface.co/datasets/$repo/resolve/$rev/$path"
    if [[ -f $part && $(stat -c %s -- "$part") -ge $bytes ]]; then
        if ! verified "$part" "$bytes" "$sha"; then truncate -s 0 -- "$part"; fi
    fi
    if [[ ! -f $part || $(stat -c %s -- "$part") -lt $bytes ]]; then
        echo "Fetching $repo/$path"
        curl -fLsS --retry 3 --continue-at - --output "$part" "$url"
    fi
    if ! verified "$part" "$bytes" "$sha"; then
        truncate -s 0 -- "$part"
        echo "Checksum or length mismatch for $repo/$path, rerun to retry." >&2
        exit 1
    fi
    mv -f -- "$part" "$file"
    echo "Verified $repo/$path"
done < "$plan"
