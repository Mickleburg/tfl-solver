"""Protect the web export against missing mathematics and lost personal progress.

These are artifact checks, not a test of a remote model's teaching behaviour.
"""
import re

import pytest

from tools.build_rk2_retake_pack import DESTINATION, SOURCE, cards, documents, write

PROGRESS = 'RETAKE-PROGRESS.txt'
REAL = (SOURCE / 'REAL-TASKS.md').read_text(encoding='utf-8')
PRACTICE = (SOURCE / 'PRACTICE.md').read_text(encoding='utf-8')


def read(name):
    return (DESTINATION / name).read_text(encoding='utf-8')


def split_cards(text):
    matches = list(re.finditer(r'^## ([EG]\d{2})\. ([^\n]+)\n\n', text, re.M))
    return {match[1]: (match[2], text[match.end():matches[i + 1].start()
                      if i + 1 < len(matches) else len(text)].strip())
            for i, match in enumerate(matches)}


def source_math(text):
    return (text.replace('из памятки RETAKE-STUDY.txt', 'из METHODS.md')
                .replace('в памятке RETAKE-STUDY.txt', 'в METHODS.md'))


def test_checked_in_export_is_current_and_contains_only_the_upload_and_guide():
    expected = documents()
    assert {path.name for path in DESTINATION.iterdir()} == set(expected)
    assert set(expected) == {'README.md', 'RETAKE-STUDY.txt', 'RETAKE-KEYS.txt', PROGRESS}
    for name, text in expected.items():
        assert read(name) == text, name
        assert '\ufffd' not in text


def test_every_condition_hint_and_solution_survives_without_mathematical_edits():
    original = cards(REAL, 'E', 20) + cards(PRACTICE, 'G', 31)
    conditions = split_cards(read('RETAKE-STUDY.txt'))
    keys = split_cards(read('RETAKE-KEYS.txt'))
    assert set(conditions) == set(keys) == {c['id'] for c in original}
    for card in original:
        title, condition = conditions[card['id']]
        assert title == keys[card['id']][0] == card['title']
        assert source_math(condition) == card['condition']
        key = keys[card['id']][1]
        hint, solution = key.removeprefix('### Подсказка\n\n').split('\n\n### Решение\n\n')
        assert source_math(hint) == card['hint']
        assert source_math(solution) == card['solution']
        assert '### Решение' not in condition
        assert '### Подсказка' not in condition
    # The complete lemmas accompany keys referencing them, not an unavailable PDF.
    guide = read('RETAKE-STUDY.txt')
    assert 'x=x₁x₂x₃' in guide and 'x=uvrst' in guide and 's=uvxyz' in guide
    assert guide.count('## Условия') == 0  # one # heading, no nested duplicate
    assert guide.count('# Условия\n') == 1


def test_attachments_are_self_contained_and_the_launch_names_the_exact_files():
    start = (SOURCE / 'START.txt').read_text(encoding='utf-8')
    for name in ('RETAKE-STUDY.txt', 'RETAKE-KEYS.txt', PROGRESS):
        assert name in start
        content = read(name)
        assert '<details>' not in content
        assert not re.search(r'\.\./|(?<!\w)[A-Za-z]:[\\/]|\]\([^)]*\.md\)', content)
        for reference in re.findall(r'RETAKE-[A-Z-]+\.txt', content):
            assert (DESTINATION / reference).is_file(), reference
    assert 'Не выдумывай' in start and 'дождись моего ответа' in start
    assert 'прогресс пуст' in start and 'G01' in start


def test_single_study_route_and_local_links():
    root = SOURCE.parent
    assert list(root.rglob('START*.txt')) == [SOURCE / 'START.txt']
    assert list(root.rglob('*-STUDY.txt')) == [DESTINATION / 'RETAKE-STUDY.txt']
    for path in root.rglob('*.md'):
        text = path.read_text(encoding='utf-8')
        assert not re.search(r'(?<!\w)[A-Za-z]:[\\/]|Co-authored-by|yruloki', text)
        for target in re.findall(r'\[[^\]]+\]\(([^)]+)\)', text):
            if not target.startswith(('https:', '#')):
                assert (path.parent / target).resolve().is_file(), (path, target)


def test_progress_template_preserves_per_task_status_and_unfinished_attempt_fields():
    progress = read(PROGRESS)
    assert re.findall(r'^\| ([EG]\d{2}) \|', progress, re.M) == list(split_cards(read('RETAKE-STUDY.txt')))
    assert progress.count('| не начато |') == 51
    for field in ('Текущая задача:', 'Незавершённая попытка:', 'Последняя попытка своими словами:',
                  'Уже использованные подсказки:', 'Очередь повторения:'):
        assert field in progress
    assert 'самостоятельно |' not in progress


def test_rebuild_refuses_to_overwrite_a_students_actual_progress(tmp_path):
    write(tmp_path)
    write(tmp_path)  # an unchanged template may be regenerated
    (tmp_path / PROGRESS).write_text('Текущая задача: G17\nЭтап: попытка\nМой ответ: ...\n', encoding='utf-8')
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    with pytest.raises(ValueError, match='Перезапись запрещена'):
        write(tmp_path)
    assert before == {path.name: path.read_bytes() for path in tmp_path.iterdir()}


@pytest.mark.parametrize('bad_source', ['# Нет карточек',
    PRACTICE.replace('## Задача G31.', '## Задача G30.')])
def test_incomplete_or_duplicate_task_sources_cannot_be_exported(bad_source):
    with pytest.raises(ValueError):
        cards(bad_source, 'G', 31)
