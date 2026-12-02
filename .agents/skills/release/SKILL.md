---
name: release
description: Prepare and publish a new TraceOn version release: generate bilingual release notes under docs/release-note/, bump version in Resources/Info.plist, commit, and push a v* tag to trigger the GitHub Actions release workflow. Use when the user asks to release a version, publish a tag, or prepare release notes.
---

# TraceOn Release Workflow

Follow this procedure when releasing a new version of TraceOn.

## 1. Inspect Repository State

Run these checks first:
- `git status` — verify whether there are uncommitted changes; ask the user before proceeding if unexpected dirty files exist.
- `git tag --sort=-v:refname | head -n 5` — find the latest existing tag (if any).
- `git log <last-tag>..HEAD --oneline` (or `git log --oneline -n 30` if no tag exists) — review all changes included in this release.

## 2. Determine Version & Update Info.plist

- Version tags must start with `v` (e.g., `v0.1.0`, `v0.2.0`, `v1.0.0-beta.1`) so `.github/workflows/release.yml` triggers.
- If the user did not specify a version, propose one based on SemVer and the current `CFBundleShortVersionString` in `Resources/Info.plist`, and confirm with the user.
- Update `Resources/Info.plist`:
  - Set `CFBundleShortVersionString` to the version without `v` (e.g., `0.1.0`).
  - Increment `CFBundleVersion` (integer string, e.g., `1` -> `2`, or keep `1` for the first release).

## 3. Generate Bilingual Release Notes

Create `docs/release-note/<tag>.md` (for example, `docs/release-note/v0.1.0.md`).
Ensure the `docs/release-note/` directory exists.

Use this bilingual structure:

```markdown
# TraceOn <tag>

## 中文

### 亮点更新
- ...

### 新增功能
- ...

### 修复与优化
- ...

### 运行要求
- Apple Silicon Mac（M1 及以上）
- macOS 15.0 及以上

---

## English

### Highlights
- ...

### New Features
- ...

### Fixes & Improvements
- ...

### Requirements
- Apple Silicon Mac (M1 or later)
- macOS 15.0 or later
```

Omit empty subsections (e.g., if there are no bug fixes in an initial release). Keep entries concise, user-facing, and accurate to the actual git commits.

## 4. Verify Release Build (Recommended)

Before tagging, verify the release build compiles cleanly:
```sh
swift build -c release --product TraceOnApp
```
(Or run `./build-app.sh --dmg <tag>` to also verify `.app` + `.dmg` packaging locally.)

## 5. Commit, Tag, and Push

Once the user confirms (or if they already asked to publish directly):

```sh
git add Resources/Info.plist docs/release-note/<tag>.md
git commit -m "chore(release): <tag>"
git tag -a <tag> -m "Release <tag>"
git push origin HEAD
git push origin <tag>
```

## 6. Confirm GitHub Actions Trigger

- Pushing `<tag>` triggers `.github/workflows/release.yml` on `macos-15`.
- The workflow runs `./build-app.sh --dmg <tag>`, attaches `dist/TraceOn-<tag>-arm64.dmg`, and publishes the GitHub Release with `docs/release-note/<tag>.md` as the release notes.
- If `gh` CLI is available, you can check status with `gh run list --workflow=release.yml --limit 1`.
