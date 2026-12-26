# Credential handling

The CPU demos, archived replays and tests run without credentials. Running a
new teacher sends the session's development examples, prompt, edits and tool
results to the configured provider. API calls and GPU rentals can cost money.

## Running experiments

- Give the controller a dedicated, spending-limited `OPENROUTER_API_KEY`.
  Use a secret manager or the [hidden prompt](README.md#run-a-teacher-on-arc).
  Avoid command-line arguments, shell tracing and copied environment dumps.
- WeightSmith requires no Vast.ai credentials. If you provision your own
  worker, keep its billing key on the provisioning host. A training worker
  needs the training files and program, with no access to the provider keys.
- Run generated code on a disposable, isolated machine without unrelated
  files, mounted credentials or cloud roles. The original enwik8 lab runs
  Python as the current user. Its lint is a research rule check. The numerical
  compiler uses a [separate Linux subprocess](wsp/program.py) with more
  restrictions. Neither mechanism replaces host isolation.
- Write raw outputs under `lab/`. Session transcripts, model responses,
  error reports, plots and checkpoints may contain private data. Ignore rules
  do not protect files already tracked or added with `git add -f`.

## Before publishing

Use a full clone and fetch all the branches and tags you intend to publish.
Install [Gitleaks](https://github.com/gitleaks/gitleaks/releases) on your PATH
(tested with 8.30.1). Run from the repository root.

```bash
git fetch --all --tags
git status --short
./scripts/check-secrets.sh
```

The script runs locally. It checks Git history on local refs, the staged diff,
and a temporary copy of tracked and non-ignored files. It asks Gitleaks to
redact values and inspect archives. The [configuration](.gitleaks.toml)
extends the default rules for OpenRouter and Vast.ai. The only project
exception is the exact tokenizer checksum line in the published manifests.

Review alerts privately. A clean scan cannot prove that every possible key
is absent. In particular, an unlabeled random string can resemble a weight
digest. Review new archives, screenshots, CI logs, uploaded release assets,
issue threads and public links separately. Enable GitHub secret scanning
and push protection where available.

## If a credential is exposed

Revoke or rotate the credential at the provider immediately, review recent
usage and charges, and update the secret store. Removing a file from the
latest commit leaves earlier versions in Git history. Check branches, tags,
forks, caches, release artifacts and logs before sharing the repository.

Use GitHub's private vulnerability reporting option if available. Otherwise
contact the maintainer privately. Share the file path, commit and provider
name without sending the key itself.
