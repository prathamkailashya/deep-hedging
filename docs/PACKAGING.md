# Packaging the artifact for release

**Nothing here is auto-executed** — run these yourself after reviewing.

The published artifact is **code + result JSONs + reproducibility material**.
The manuscript, thesis-era deliverables, posters, third-party reference scans
and heavy binaries stay local.

## 1. Anonymity and redistribution

Under double-blind review the code artifact must not identify the authors, and
it must not redistribute material that is not ours. Both were true of earlier
revisions of this repository and both have been fixed by untracking (files
remain on disk):

| Removed from the index | Why |
|---|---|
| `archive/reference/` (180 files) | page scans of third-party papers — not ours to redistribute |
| `archive/reports/` (9 files) | earlier reports, one filename carrying an enrolment number and surname |
| `archive/deliverable/` (78 files) | thesis-era deliverables carrying author name and affiliation |
| `archive/manuscripts/`, `archive/figures_superseded/` | earlier manuscripts; institutional logos |

Verify before every push — both commands must print nothing:

```bash
# 1. no identity in tracked content
git ls-files | xargs grep -ril "<your surname>\|<your institution>\|<your e-mail domain>"

# 2. no identity in tracked filenames
git ls-files | grep -iE "<your surname>|<your institution>|<enrolment id>"
```

Also check what the current `.gitignore` would now exclude but is still tracked:
```bash
git ls-files -ci --exclude-standard        # empty = index matches the ignore rules
```

Remaining manual steps before release:
- [ ] Push to an **anonymised** mirror (a fresh account or an anonymisation
      service), or write "code released upon acceptance" in the paper. Do not
      cite a personal GitHub URL in a double-blind submission.
- [ ] Squash or rewrite commit metadata if `git log` exposes author identity:
      `git log --format='%an <%ae>' | sort -u`.
- [ ] Add a `LICENSE` before public release (none is currently declared, which
      by default reserves all rights and blocks reuse).

## 2. Branch strategy

| Branch | Purpose |
|---|---|
| `main` | stable, reviewed code |
| `research/*` | working branches (the PR source) |
| `results/auto` | machine-written result JSONs from Colab (via `scripts/push_results.sh`), kept off the code branch so diffs stay readable |

## 3. Stage and commit

```bash
git status
git add -A
git commit -m "<message>"
git push -u origin <branch>
```

`scripts/push_results.sh` handles the results branch. It whitelists
`results/**/*.json`, `results/logs/*.log` and `config/*.json` — never datasets,
checkpoints or secrets — and needs two environment variables:

```bash
export GITHUB_TOKEN=...                       # fine-grained PAT, Contents: read/write
export RESULTS_REPO_SLUG=<owner>/<repo>
bash scripts/push_results.sh
```

The token is used only to build a one-shot push URL; it is never written to
disk or to the git config. Leave `GIT_AUTHOR_NAME` / `GIT_AUTHOR_EMAIL` unset
if the mirror must stay anonymous.

## 4. Release checklist

- [ ] `python -m pytest tests/ -q` → 8 passed
- [ ] `python scripts/sanity_check.py` → `ALL OK`
- [ ] `python analysis/verify_paper_numbers.py` → 0 failed
- [ ] `git ls-files -ci --exclude-standard` → empty
- [ ] both anonymity greps above → empty
- [ ] `config/experiment_manifest.json` lists every experiment the paper cites,
      with a runnable command and its output paths
- [ ] `LICENSE` present
