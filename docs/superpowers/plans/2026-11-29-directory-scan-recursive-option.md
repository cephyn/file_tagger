# Directory Scan Recursion Option Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let users choose whether a directory scan includes visible nested subfolders or scans only the selected directory.

**Architecture:** Add an explicit `recursive` boolean to visible-file enumeration and the directory scan worker. Before starting the worker, show a small PySide6 options dialog with an `Include subfolders` checkbox defaulted to checked; pass the selected value unchanged through preflight, Gemini confirmation, and analysis.

**Tech Stack:** Python 3.13, PySide6, existing `iter_visible_files()` and `DirectoryScanWorker`, pytest/pytest-qt.

**Spec:** `docs/plans/2026-11-26-recursive-folder-scanning-design.md`, with this turn's approved addition: recursive scanning remains the default and users can opt out before the scan begins.

## Global Constraints

- Recursive scanning remains the default to preserve existing behavior.
- Unchecking `Include subfolders` scans only regular visible files directly inside the selected directory.
- Hidden dot-prefixed entries, Windows hidden entries, symlinks, and junctions stay excluded in both modes.
- Cancelling the options dialog starts no worker and makes no Gemini or Ollama tag-analysis calls.
- The recursion choice applies to discovery only and does not change the existing cost-estimation, auto-apply, manual-review, or modern-indexing flows.
- Every approved Gemini directory cost confirmation applies to the exact file set selected by the recursion choice.
- Hidden directories and nested directories are never followed through links.

## Review Focus

- **The checkbox is unchecked:** nested files are excluded but root files and hidden/link exclusions remain unchanged.
- **The checkbox is checked:** nested descendant files remain included exactly as before.
- **The options dialog is cancelled:** no scan worker starts and no progress dialog remains open.
- **A nested path contains a junction or symlink:** neither mode follows it.
- **The recursion choice changes after preflight:** the current preflight/file set remains the single source of truth and is not recomputed under a different traversal mode.

---

### Task 1: Add Top-Level and Recursive Traversal Tests

**Files:**
- Modify: `tests/test_directory_scanning.py`
- Modify: `src/file_tagger/utils.py`

**Interfaces:**

- Consumes: `directory`, `recursive: bool = True`, and the existing cancellation predicate.
- Produces:
  - `iter_visible_files(directory, *, recursive: bool = True, should_stop=None) -> Iterator[str]`

- [ ] **Step 1: Write failing top-level traversal tests**

Add tests in `tests/test_directory_scanning.py`:

```python
def test_iter_visible_files_top_level_only_excludes_nested_files(
    tmp_path: Path,
) -> None:
    (tmp_path / "root.txt").write_text("root", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "child.txt").write_text("child", encoding="utf-8")

    assert list(iter_visible_files(tmp_path, recursive=False)) == [
        str(tmp_path / "root.txt")
    ]


def test_iter_visible_files_recursive_defaults_to_true(
    tmp_path: Path,
) -> None:
    (tmp_path / "root.txt").write_text("root", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "child.txt").write_text("child", encoding="utf-8")

    assert set(iter_visible_files(tmp_path)) == {
        str(tmp_path / "root.txt"),
        str(tmp_path / "nested" / "child.txt"),
    }
```

Also add:

- hidden root-level files/directories remain excluded in top-level mode;
- symlinks and junctions remain excluded in top-level mode;
- cancellation stops top-level enumeration before any file is yielded.

- [ ] **Step 2: Run focused tests and verify they fail**

Run:

`uv run pytest tests/test_directory_scanning.py -q`

Expected: the top-level-only assertions fail or raise a signature error because `recursive` is not yet accepted.

- [ ] **Step 3: Extend `iter_visible_files`**

Add `recursive: bool = True` to `iter_visible_files()`.

For `recursive=False`, enumerate only `os.scandir(root)` entries, preserve hidden/link checks and `is_hidden_path()`, and yield only regular files. Do not call `os.walk` in this mode.

For `recursive=True`, preserve the existing `os.walk(..., followlinks=False)` implementation.

- [ ] **Step 4: Run focused tests and verify they pass**

Run:

`uv run pytest tests/test_directory_scanning.py -q`

Expected: root-only and recursive modes pass, including hidden/link/cancellation coverage.

---

### Task 2: Add the Scan-Options Dialog and Worker Propagation

**Files:**
- Modify: `src/file_tagger/ui/directory_scan.py`
- Modify: `src/file_tagger/file_tag_manager.py`
- Test: `tests/test_directory_scanning.py`

**Interfaces:**

- Produces:
  - `DirectoryScanOptionsDialog(directory_path: str, parent: Any | None = None)`
  - `DirectoryScanOptionsDialog.include_subfolders: QCheckBox`
  - `DirectoryScanOptionsDialog.recursive: bool` property
  - `DirectoryScanWorker(..., recursive: bool = True, ...)`
- Consumes:
  - `recursive` in `DirectoryScanWorker.run()`
  - the selected boolean in `scan_directory_for_untagged()`

- [ ] **Step 1: Write failing dialog and worker tests**

Add tests in `tests/test_directory_scanning.py`:

```python
def test_directory_scan_options_defaults_to_recursive(qtbot) -> None:
    dialog = DirectoryScanOptionsDialog("/scan/root")
    qtbot.addWidget(dialog)

    assert dialog.include_subfolders.isChecked() is True
    assert dialog.recursive is True


def test_directory_scan_options_can_disable_recursion(qtbot) -> None:
    dialog = DirectoryScanOptionsDialog("/scan/root")
    qtbot.addWidget(dialog)
    dialog.include_subfolders.setChecked(False)

    assert dialog.recursive is False


def test_directory_worker_passes_recursive_choice(
    tmp_path: Path,
    qtbot,
) -> None:
    worker = DirectoryScanWorker(
        str(tmp_path),
        SimpleNamespace(),
        SimpleNamespace(),
        None,
        recursive=False,
    )

    assert worker.recursive is False
```

Add one UI test proving cancelling `DirectoryScanOptionsDialog.exec()` does not construct or start `DirectoryScanWorker`.

- [ ] **Step 2: Run focused tests and verify they fail**

Run:

`uv run pytest tests/test_directory_scanning.py -q`

Expected: missing `DirectoryScanOptionsDialog`, missing `recursive` worker argument, or missing worker propagation.

- [ ] **Step 3: Implement `DirectoryScanOptionsDialog`**

Add the dialog to `src/file_tagger/ui/directory_scan.py`.

The dialog must:

- display the selected directory path;
- add a checked-by-default `Include subfolders` checkbox;
- provide `Cancel` and `Start Scan` actions;
- return `recursive=True` only after explicit accepted start.

- [ ] **Step 4: Add `recursive` to `DirectoryScanWorker`**

Add `recursive: bool = True` to `DirectoryScanWorker.__init__()`.
Store `self.recursive`.
Pass `recursive=self.recursive` to `iter_visible_files()`.
In phase-two preflight/analysis workers, retain the same preflight file set and do not rescan the directory.

- [ ] **Step 5: Wire the manager scan entry**

In `FileTagManager.scan_directory_for_untagged()`:

- keep the existing valid-directory and overlapping-scan checks;
- open `DirectoryScanOptionsDialog(dir_path, self)` before creating progress or worker objects;
- if cancelled or rejected, return without starting a worker;
- start `DirectoryScanWorker(..., recursive=options_dialog.recursive, ...)` only after accepted start.

- [ ] **Step 6: Run focused tests and verify they pass**

Run:

`uv run pytest tests/test_directory_scanning.py -q`

Expected: checked mode is recursive by default, unchecked mode is top-level-only, and cancellation creates no worker.

---

### Task 3: Final Documentation and Verification

**Files:**
- Modify: `README.md`
- Modify: `docs/plans/2026-11-26-recursive-folder-scanning-design.md`
- Test: `tests/test_directory_scanning.py`

- [ ] **Step 1: Update documentation**

Document that the scan action asks whether to include subfolders, recursive is the checked/default choice, and top-level-only excludes nested folders.

- [ ] **Step 2: Run focused verification**

Run:

`uv run pytest tests/test_directory_scanning.py tests/ui/test_modern_tag_ui.py -q`

Expected: both traversal modes and existing directory/tag UI behavior pass.

- [ ] **Step 3: Run lint and full tests**

Run:

`uv run ruff check src tests`

`uv run pytest -q`

Expected: no lint failures and the full suite passes.

- [ ] **Step 4: Commit and review**

Review the diff for:

- recursive default preservation;
- top-level-only worker behavior;
- hidden/link/junction filtering;
- cancellation no-worker behavior;
- preflight file-set stability.

Commit with:

```bash
git add src/file_tagger/utils.py src/file_tagger/ui/directory_scan.py src/file_tagger/file_tag_manager.py tests/test_directory_scanning.py README.md docs/plans/2026-11-26-recursive-folder-scanning-design.md
git commit -m "feat: add recursive directory scan option" -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```
