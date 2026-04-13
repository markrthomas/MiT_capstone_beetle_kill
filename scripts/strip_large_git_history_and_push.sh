#!/usr/bin/env bash
# Remove accidentally committed multi-GB files from ALL commits, shrink .git, then force-push.
#
# Usage (from repo root):
#   ./scripts/strip_large_git_history_and_push.sh
#
# If GitHub blocks force-push to main (branch protection), push to a new branch and open a PR:
#   DEST_BRANCH=clean-main ./scripts/strip_large_git_history_and_push.sh
#
# Environment:
#   DEST_BRANCH   Remote branch to update (default: main)
#   REMOTE        Remote name (default: origin)
#   SKIP_FILTER   If set to 1, only prune refs + gc + push (history already rewritten)
#
# After history rewrite, collaborators must re-clone or reset to the new commits.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

REMOTE="${REMOTE:-origin}"
DEST_BRANCH="${DEST_BRANCH:-main}"
SKIP_FILTER="${SKIP_FILTER:-0}"

echo "==> .git size before:"
du -sh .git

if [[ "$SKIP_FILTER" != "1" ]]; then
  export FILTER_BRANCH_SQUELCH_WARNING=1
  git filter-branch --force --index-filter \
    'git rm -rf --cached --ignore-unmatch \
      data/archive.zip \
      data/cifar-10-python.tar.gz \
      data/MNIST \
      data/cifar-10-batches-py \
      Copy \
      MiT_DeepLearningCapStone \
      2>/dev/null || true' \
    --prune-empty --tag-name-filter cat -- --all
fi

# filter-branch leaves refs/original; packs stay huge until these are removed
rm -rf .git/refs/original/
git reflog expire --expire=now --all
git gc --prune=now --aggressive

echo "==> .git size after cleanup:"
du -sh .git
git count-objects -vH

git remote set-url "${REMOTE}" git@github.com:markrthomas/PyTorchProject-BeetleKill.git

echo "==> Force-push to ${REMOTE}/${DEST_BRANCH} (SSH)"
if ! git push -u "${REMOTE}" "HEAD:refs/heads/${DEST_BRANCH}" --force; then
  echo >&2 ""
  echo >&2 "Push failed. If GitHub says the branch is protected (no force-push to main), either:"
  echo >&2 "  A) Repo Settings → Branches → edit rule for main → allow force push (admins only), then:"
  echo >&2 "       git push -u origin HEAD:refs/heads/main --force"
  echo >&2 "  B) Push a new branch and merge via PR:"
  echo >&2 "       DEST_BRANCH=clean-main SKIP_FILTER=1 ./scripts/strip_large_git_history_and_push.sh"
  echo >&2 "    Then on GitHub: open PR clean-main → main (or temporarily relax protection)."
  exit 1
fi

echo "==> Done."
