#!/bin/bash
# Brings a branch made before the new SGLive layout over to it. Run it inside the branch's checkout, with nothing uncommitted:
#   bash carry.sh
# It merges main as it was just before the move, moves the result with split.py, and then merges the rest of main.
# If the first merge conflicts, resolve and commit it, then run this again. Needs uv, which also
# brings the Python it uses.
set -e
here=$(cd "$(dirname "$0")" && pwd)
cd "$(git rev-parse --show-toplevel)"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "Commit your changes first."; exit 1; }
extra=$(git ls-files --others --exclude-standard examples/sglive)
[ -z "$extra" ] || { echo "Move these untracked files out of examples/sglive first, or they would be committed:"; echo "$extra"; exit 1; }
git fetch -q https://github.com/sgl-project/sglang-omni.git main
main=$(git rev-parse FETCH_HEAD)
move=${1:-$(git log -1 --diff-filter=D --format=%H "$main" -- examples/sglive/gateway/executor.py)}
[ -n "$move" ] || { echo "The new layout is not on main yet."; exit 1; }
if git merge-base --is-ancestor "$move" HEAD; then echo "This branch already has the new layout."; exit 0; fi
git merge --no-edit "$move^"
uv run --no-project --python ">=3.11" "$here/split.py" . || {
  # Nothing here was uncommitted or untracked, so this only removes what split.py wrote.
  git reset -q --hard; git clean -fdq examples/sglive
  echo "The move failed. Your branch is as it was, with main from before the move merged in."; exit 1
}
git add -A examples/sglive
git update-ref HEAD "$(git commit-tree "$(git write-tree)" -p HEAD -p "$move" -m "Merge main with the new SGLive file layout")"
git merge --no-edit "$main"
echo "Done. Run the tests, then push."
