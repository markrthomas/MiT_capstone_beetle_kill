#!/usr/bin/env bash
# Point this repo at https://github.com/markrthomas/PyTorchProject-BeetleKill
# and merge GitHub's main with your local history (LICENSE + README on GitHub).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ORIGIN_URL="https://github.com/markrthomas/PyTorchProject-BeetleKill.git"

echo "==> Repo: $ROOT"

if ! git rev-parse --git-dir >/dev/null 2>&1; then
  echo "No git repository here. Run: git init -b main" >&2
  exit 1
fi

if git remote get-url origin >/dev/null 2>&1; then
  git remote set-url origin "$ORIGIN_URL"
  echo "==> Set origin to $ORIGIN_URL"
else
  git remote add origin "$ORIGIN_URL"
  echo "==> Added origin $ORIGIN_URL"
fi

echo "==> Fetch origin"
git fetch origin

if ! git show-ref --verify --quiet refs/remotes/origin/main; then
  echo "No origin/main after fetch. Create main on GitHub or check default branch name." >&2
  exit 1
fi

# Ensure we are on main
current="$(git branch --show-current 2>/dev/null || true)"
if [[ "$current" != "main" ]]; then
  git branch -M main 2>/dev/null || git checkout -b main
fi

if ! git rev-parse -q --verify HEAD >/dev/null 2>&1; then
  echo "==> No local commits; tracking origin/main"
  git reset --hard origin/main
  echo "Done. Add your files, git add, commit, then push."
  exit 0
fi

if git merge-base --is-ancestor origin/main HEAD 2>/dev/null; then
  echo "==> origin/main already merged into HEAD"
else
  echo "==> Merging origin/main (allow unrelated histories)"
  export GIT_MERGE_AUTOEDIT=no
  if ! git merge origin/main --allow-unrelated-histories -m "Merge GitHub repo with local beetle-kill pipeline"; then
    echo "==> Resolving conflicts: keep remote LICENSE; prefer local README + note; other files prefer ours"
    while IFS= read -r f; do
      [[ -z "$f" ]] && continue
      case "$f" in
        LICENSE|LICENSE.txt)
          git checkout --theirs -- "$f" && git add -- "$f"
          ;;
        README.md|README|readme.md)
          git checkout --ours -- "$f" 2>/dev/null || true
          printf '\n\n---\nMerged with [PyTorchProject-BeetleKill](https://github.com/markrthomas/PyTorchProject-BeetleKill) default branch.\n' >> README.md
          git add -- README.md
          ;;
        *)
          git checkout --ours -- "$f" && git add -- "$f"
          ;;
      esac
    done < <(git diff --name-only --diff-filter=U || true)
    git commit -m "Merge GitHub repo with local beetle-kill pipeline"
  fi
fi

echo "==> Status:"
git status --short
echo "==> Recent commits:"
git log --oneline -5
echo ""
echo "Push: git push -u origin main"
