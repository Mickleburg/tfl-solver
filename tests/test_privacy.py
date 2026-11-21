"""Регрессии публичного обезличенного корпуса."""

from __future__ import annotations

import pathlib
import subprocess


ROOT = pathlib.Path(__file__).resolve().parent.parent
TEXT_SUFFIXES = {".md", ".py", ".toml", ".tsv", ".json", ".jsonl", ".txt"}


def _public_text_files(root=ROOT):
    # Ignored scratch data is private; a force-added local file is public
    # nonetheless and must not escape the audit.
    tracked = subprocess.run(
        ['git', '-C', str(root), 'ls-files', '-z', '--', 'local'],
        capture_output=True, check=True, timeout=15,
    ).stdout.decode('utf-8').split('\0')
    tracked_local = set(tracked)
    excluded_roots = {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "build",
        "dist",
        "references",
        "venv",
    }
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        relative = path.relative_to(root)
        if relative.parts[0] == 'local' and relative.as_posix() not in tracked_local:
            continue
        if relative.parts[0] in excluded_roots or relative.parts[0].endswith(
            ".egg-info"
        ):
            continue
        # Текстовое зеркало официальных PDF сохраняет библиографию дословно.
        if relative.parts[:2] == ("corpus", "txt"):
            continue
        yield path


def test_private_working_directory_is_not_scanned_as_public_corpus():
    files = list(_public_text_files())
    assert ROOT / "docs" / "PROJECT-STATE.md" in files
    assert all(path.relative_to(ROOT).parts[0] != "local" for path in files)


def test_force_added_local_file_still_receives_public_privacy_audit(tmp_path):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True, capture_output=True)
    (tmp_path / 'local').mkdir()
    (tmp_path / '.gitignore').write_text('/local/\n', encoding='utf-8')
    private = tmp_path / 'local' / 'private.txt'
    public = tmp_path / 'local' / 'published.md'
    private.write_text('private scratch data', encoding='utf-16')
    public.write_text('published content', encoding='utf-8')
    subprocess.run(['git', '-C', str(tmp_path), 'add', '-f', 'local/published.md'],
                   check=True, capture_output=True)
    inventory = set(_public_text_files(tmp_path))
    assert public in inventory
    assert private not in inventory


def test_private_source_markers_do_not_return_to_public_tree():
    legacy_fragments = (
        "corpus/" + "chat",
        "references/" + "chat",
        "references/" + "students",
        "references/" + "vendor",
        "reports/" + "rk2-2026-photos",
        "reports/" + "vendor-repos",
        "chat_" + "AFA",
        "extract_" + "chat",
    )
    private_identifiers = tuple(
        part.lower()
        for part in (
            "boom" + "haa",
            "dm" + "800",
            "Prrro" + "manssss",
            "VD" + "EN5",
            "Useful" + "Tornado",
        )
    )

    violations: list[str] = []
    for path in _public_text_files():
        text = path.read_text(encoding="utf-8").replace("\\", "/")
        lowered = text.lower()
        found = [item for item in legacy_fragments if item.lower() in lowered]
        found += [item for item in private_identifiers if item in lowered]
        if found:
            violations.append(f"{path.relative_to(ROOT)}: {', '.join(found)}")

    assert not violations, "обнаружены следы частных источников:\n" + "\n".join(
        violations
    )
