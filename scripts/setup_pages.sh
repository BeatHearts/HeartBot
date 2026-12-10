#!/usr/bin/env bash
# One-time setup so every push to the website branch publishes https://beathearts.github.io
#
# 1. Creates the public repo BeatHearts/beathearts.github.io. GitHub serves the organization's
#    site from the repo with exactly that name.
# 2. Makes a deploy key that may write to that repo, and stores its private half as the secret
#    PAGES_DEPLOY_KEY in BeatHearts/HeartBot. The website workflow
#    (.github/workflows/website.yml) uses it to copy website/ over.
# 3. Turns on GitHub Pages for the new repo, served from its main branch.
#
# Needs the GitHub CLI (gh), logged in as an admin of BeatHearts. Run it once:
#     bash scripts/setup_pages.sh
set -euo pipefail

ORG=BeatHearts
SITE_REPO="$ORG/beathearts.github.io"
SOURCE_REPO="$ORG/HeartBot"

if gh repo view "$SITE_REPO" >/dev/null 2>&1; then
  echo "$SITE_REPO already exists"
else
  gh repo create "$SITE_REPO" --public --add-readme --description "Play Hearts against our bots"
fi

# The key pair lives in a temporary folder and is deleted at the end
key_dir=$(mktemp -d)
trap 'rm -rf "$key_dir"' EXIT
ssh-keygen -q -t ed25519 -N "" -C "HeartBot website deploy" -f "$key_dir/key"
gh repo deploy-key add "$key_dir/key.pub" --repo "$SITE_REPO" --title "HeartBot website deploy" --allow-write
gh secret set PAGES_DEPLOY_KEY --repo "$SOURCE_REPO" < "$key_dir/key"

if gh api "repos/$SITE_REPO/pages" >/dev/null 2>&1; then
  echo "GitHub Pages is already on for $SITE_REPO"
else
  gh api -X POST "repos/$SITE_REPO/pages" -f "source[branch]=main" -f "source[path]=/" >/dev/null
fi

echo "Done. Push the website branch to publish https://beathearts.github.io"
