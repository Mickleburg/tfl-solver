"""Protect the web export against missing mathematics and lost personal progress.

These are artifact checks, not a test of a remote model's teaching behaviour.
"""
from pathlib import Path
import re

import pytest

from tools.build_rk2_web_pack import DESTINATION, PROGRESS, SOURCE, cards, documents, write


def read(name):
    return (DESTINATION / name).read_text(encoding='utf-8')


def split_cards(text):
    matches = list(re.finditer(r'^## (R\d{2})\. ([^\n]+)\n\n', text, re.M))
    return {match[1]: (match[2], text[match.end():matches[i + 1].start()
                      if i + 1 < len(matches) else len(text)].strip())
            for i, match in enumerate(matches)}


def source_math(text):
    """Undo only the export's math delimiters and the renamed embedded reference."""
    text = re.sub(r'\\\((.*?)\\\)', lambda m: '$`' + m[1] + '`$', text)
    return text.replace('памятки в RK2-STUDY.txt', 'CONTEXT.md')


def test_checked_in_export_is_current_and_contains_only_the_five_deliverables():
    expected = documents()
    assert {path.name for path in DESTINATION.iterdir()} == set(expected)
    assert set(expected) == {'README.md', 'START.txt', 'RK2-STUDY.txt', 'RK2-KEYS.txt', PROGRESS}
    for name, text in expected.items():
        assert read(name) == text, name
        assert '\ufffd' not in text


def test_every_condition_hint_and_solution_survives_without_mathematical_edits():
    original = cards((SOURCE / 'TASKS.md').read_text(encoding='utf-8'))
    conditions = split_cards(read('RK2-STUDY.txt'))
    keys = split_cards(read('RK2-KEYS.txt'))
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
    guide = read('RK2-STUDY.txt')
    assert 'x=x₁x₂x₃' in guide and 'x=uvrst' in guide and 's=uvxyz' in guide
    assert guide.count('## Условия задач') == 0  # one # heading, no nested duplicate
    assert guide.count('# Условия задач\n') == 1


def test_attachments_are_self_contained_and_the_launch_names_the_exact_files():
    start = read('START.txt')
    for name in ('RK2-STUDY.txt', 'RK2-KEYS.txt', PROGRESS):
        assert name in start
        content = read(name)
        assert '<details>' not in content
        assert not re.search(r'\.\./|[A-Za-z]:[\\/]|\]\([^)]*\.md\)', content)
        for reference in re.findall(r'RK2-[A-Z-]+\.txt', content):
            assert (DESTINATION / reference).is_file(), reference
    assert 'не выдумывай' in start
    assert 'дожидаясь моего решения' in start
    assert 'если он пустой, начни с R01' in start


def test_progress_template_preserves_per_task_status_and_unfinished_attempt_fields():
    progress = read(PROGRESS)
    assert re.findall(r'^\| (R\d{2}) \|', progress, re.M) == [f'R{n:02}' for n in range(1, 25)]
    assert progress.count('| не начато |') == 24
    for field in ('Текущая задача:', 'Этап:', 'Последняя попытка студента:',
                  'Уже использованные подсказки:', 'Очередь повторения:'):
        assert field in progress
    assert 'самостоятельно |' not in progress


def test_rebuild_refuses_to_overwrite_a_students_actual_progress(tmp_path):
    write(tmp_path)
    write(tmp_path)  # an unchanged template may be regenerated
    (tmp_path / PROGRESS).write_text('Текущая задача: R17\nЭтап: попытка\nМой ответ: ...\n', encoding='utf-8')
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    with pytest.raises(ValueError, match='прогресс не перезаписывается'):
        write(tmp_path)
    assert before == {path.name: path.read_bytes() for path in tmp_path.iterdir()}


@pytest.mark.parametrize('bad_source', ['# Нет карточек',
    (SOURCE / 'TASKS.md').read_text(encoding='utf-8').replace('## Задача R24.', '## Задача R23.')])
def test_incomplete_or_duplicate_task_sources_cannot_be_exported(bad_source):
    with pytest.raises(ValueError):
        cards(bad_source)
