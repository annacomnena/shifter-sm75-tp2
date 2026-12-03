#!/usr/bin/env bash
# Poll upstream for the transport files that the distributed layer references
# but does not contain. Their appearance means upstream has started writing the
# TP implementation, which is the trigger to re-map this fork's TP=2 work onto
# its abstractions (see docs/UPSTREAM-TP.md).
#
# Usage:  tools/check_upstream_tp.sh [remote]     (default remote: upstream)

set -uo pipefail
remote=${1:-upstream}
root=$(git rev-parse --show-toplevel 2>/dev/null) || { echo "not a git repo" >&2; exit 2; }
cd "$root"

if ! git remote | grep -qx "$remote"; then
    echo "no '$remote' remote. Add it first:" >&2
    echo "  git remote add upstream https://github.com/yufenghuang/shifter.git" >&2
    exit 2
fi

echo "Fetching $remote..."
git fetch --quiet "$remote" || { echo "fetch failed" >&2; exit 1; }

base=components/shifter-runtime/src/shifter/recipes/types/cuda/native/distributed
collective=components/shifter-runtime/src/shifter/kernels/cuda/collective
missing=(wire.cpp transport.cpp launch.cpp startup.cpp bootstrap.cpp communication.cpp)
present=0 total=0

echo
echo "Upstream $(git rev-parse --short "$remote/main"):"
for f in "${missing[@]}"; do
    total=$((total + 1))
    if git cat-file -e "$remote/main:$base/$f" 2>/dev/null; then
        echo "  present   $base/$f"
        present=$((present + 1))
    else
        echo "  missing   $base/$f"
    fi
done

total=$((total + 1))
if git cat-file -e "$remote/main:$collective/entry.cpp" 2>/dev/null; then
    echo "  present   $collective/entry.cpp"
    present=$((present + 1))
else
    echo "  missing   $collective/entry.cpp"
fi

echo
echo "Commits touching the distributed layer:"
git log --oneline -5 "$remote/main" -- "$base" 2>/dev/null | sed 's/^/  /'

echo
if (( present == 0 )); then
    echo "RESULT: upstream has not started the transport (0/$total). Keep TP=2 fork-local."
elif (( present < total )); then
    echo "RESULT: transport is partially landed ($present/$total). Re-read docs/UPSTREAM-TP.md before rebasing."
    exit 1
else
    echo "RESULT: transport is complete ($present/$total). Upstream TP exists; re-map the fork now."
    exit 1
fi
