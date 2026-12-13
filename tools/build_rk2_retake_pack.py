"""Export the retake workbook without answers in the student's task file."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'study/rk2-2026/retake'
DESTINATION = SOURCE / 'web'
UNFINISHED = {'E08', 'E10', 'E12', 'E17'}
INCOMPLETE = {'E16', 'E19', 'E20'}

PROTOCOL = '''# Помощник для подготовки к РК2

Это подготовка после контроля. Общайся по-русски, коротко, без календаря.
В объяснениях оформляй математические формулы обычным LaTeX для ChatGPT,
а исходные регулярные выражения и подписи переходов сохраняй буквально.
Три вложения самодостаточны: STUDY содержит протокол, маршрут, теорию и
условия; KEYS — отдельные подсказки и решения; PROGRESS — личные попытки.
Сначала прочитай протокол и последнюю версию прогресса. При отсутствии
файла попроси нужный текст, не заявляй, что прочитал недоступное.

Без прогресса начни с G01. Выдавай только одно условие и дождись попытки.
До попытки изучи соответствующий ключ сам, но не раскрывай ответ студенту.
Если новая тема незнакома, объясни необходимое определение и маленький
пример, затем вернись к задаче. Не подсказывай вердикт названием блока.
При затруднении дай один следующий шаг, затем снова жди. Полный разбор
показывай после попытки или прямой просьбы разобрать пример.
В лемме Ю учи выбирать пару и проверять обе альтернативы для всех разбиений,
а не заучивать обозначения. Конечную проверку не называй доказательством.
Не выдумывай запуск Python или доступ к GitHub; инструменты необязательны.

При проверке найди первый содержательный неверный шаг, объясни его
контрпримером и предложи минимальное исправление. Принимай другие правильные
решения. E08/E10/E12/E17 пока имеют частичные ключи;
E16/E19/E20 не восстановлены. Не используй эти карточки для оценки,
не дописывай недостающие условия и не представляй частичный ключ полным.
Классификация одной грамматики и классификация её языка — разные вопросы.

Метки МПА рисуй как на семинарах: x, X/γ; вершина слева, дно Z₀.
Граф и таблица должны задавать одни переходы. Начало — входящая стрелка,
допуск — двойной круг, все дуги подписаны. Частичную учебную схему так
и называй; вопросы и пунктир не выдавай за готовый автомат. Для компактного
∀ перечисли точную область значений. Не создавай художественную картинку
с непроверенными переходами. При недоступной графике достаточно точной таблицы.

Существенную неясность сначала проверь по доступным официальным источникам
и ответам FLAQ. Если подключён GitHub и текущий пользователь разрешил
публикацию, определи его реальный авторизованный аккаунт и задай короткий
вопрос в соответствующей теме. Не используй аккаунт автора проекта как
универсальный и не приписывай текущему пользователю чужое разрешение.
Без доступа оставь точный вопрос и продолжай независимую часть.

После блока попроси решить один пример повторно с закрытым ключом.
Сохраняй только фактический прогресс: ID, попытка, первая ошибка, исправление,
уровень помощи, результат повторения, следующая задача. Показывай текст
для сохранения, не утверждай, что изменил вложение, если такой возможности нет.
В конце перемешай проверенные задачи и тренируй выбор метода.
'''


def cards(text: str, prefix: str, count: int) -> list[dict[str, str]]:
    chunks = re.split(r'(?m)(?=^## Задача [EG]\d{2}\.)', text)[1:]
    pattern = re.compile(
        r'## Задача (?P<id>[EG]\d{2})\. (?P<title>[^\n]+)\n\n'
        r'### Условие\n\n(?P<condition>.*?)\n\n'
        r'<details>\n<summary>Подсказка к решению</summary>\n\n'
        r'(?P<hint>.*?)\n\n</details>\n\n'
        r'<details>\n<summary>Решение</summary>\n\n'
        r'(?P<solution>.*?)\n\n</details>', re.S)
    result = []
    for chunk in chunks:
        match = pattern.fullmatch(chunk.strip())
        if match is None:
            raise ValueError('Нарушен формат карточки; экспорт остановлен')
        result.append(match.groupdict())
    if [c['id'] for c in result] != [f'{prefix}{i:02}' for i in range(1, count+1)]:
        raise ValueError('Неполный набор или повтор ID')
    return result


def documents() -> dict[str, str]:
    read = lambda name: (SOURCE / name).read_text(encoding='utf-8').strip()
    real = read('REAL-TASKS.md')
    practice = read('PRACTICE.md')
    tasks = cards(real, 'E', 20) + cards(practice, 'G', 19)
    # Keep route and all theorems inside the upload; omit repo-only navigation.
    guide = read('README.md')
    guide = guide.split('## Что показали переданные задачи', 1)[1]
    guide = '## Что показали переданные задачи' + guide
    guide = re.sub(r'Если стек и КС-грамматики забыты,.*?в него не внесены\.\n',
                   'Если забыта база, начни с определений в памятке ниже.\n', guide, flags=re.S)
    guide = guide.replace('МПА→КС: R04 старого набора', 'МПА→КС: тройная конструкция в памятке')
    conventions = real.split('\n\n', 1)[1].split('\n## Задача', 1)[0]
    study = [PROTOCOL.strip(), guide, read('METHODS.md'), '# Условия', conventions]
    keys = ['# Подсказки и решения — только после попытки или по прямой просьбе',
            'Частичные и невосстановленные карточки не являются проверенными ответами.']
    for c in tasks:
        title = f'## {c["id"]}. {c["title"]}'
        study.extend([title, c['condition']])
        keys.extend([title, '### Подсказка', c['hint'], '### Решение', c['solution']])
    progress = ['# Личный прогресс: новый набор РК2',
                'Пустой шаблон. Сохрани отдельную личную копию; прежний прогресс не переносится автоматически.',
                'Текущая задача: G01\nНезавершённая попытка: —\nСледующий шаг: прочитать условие G01',
                '| ID | Статус | Первая ошибка / исправление | Помощь | Повтор без ключа |',
                '|---|---|---|---|---|']
    for c in tasks:
        status = ('условие неполное' if c['id'] in INCOMPLETE else
                  'ключ частичный; без оценки' if c['id'] in UNFINISHED else 'не начато')
        progress.append(f'| {c["id"]} | {status} | — | — | — |')
    progress.extend(['', 'Последняя попытка своими словами: —', 'Следующая задача: G01'])
    readme = '''# Загрузка нового набора в ChatGPT Web

Прикрепи три файла:

- [RETAKE-STUDY.txt](RETAKE-STUDY.txt) — маршрут, теория и условия.
- [RETAKE-KEYS.txt](RETAKE-KEYS.txt) — подсказки и решения для помощника.
- [RETAKE-PROGRESS.txt](RETAKE-PROGRESS.txt) — твой прогресс.

Вставь текст из [START.txt](../START.txt) в сообщение и отправь. Не вставляй весь ключ
в первое сообщение. В конце занятия сохрани предложенный текст прогресса
в свою копию RETAKE-PROGRESS.txt и используй её в следующем чате.

STUDY содержит все условия и определения. KEYS отделён от них;
он включает и честные частичные результаты нерешённых реальных билетов.
Протокол запрещает выдавать такие карточки для оценки. Все новые G-задачи
имеют полные ключи. Для работы не нужны старые вложения и ссылки на файлы репозитория.
'''
    portable = lambda text: text.replace('из METHODS.md', 'из памятки RETAKE-STUDY.txt').replace('в METHODS.md', 'в памятке RETAKE-STUDY.txt')
    return {'RETAKE-STUDY.txt': portable('\n\n'.join(study))+'\n',
            'RETAKE-KEYS.txt': portable('\n\n'.join(keys))+'\n',
            'RETAKE-PROGRESS.txt': '\n'.join(progress)+'\n', 'README.md': readme}


def write(destination: Path) -> None:
    result = documents()
    progress = destination / 'RETAKE-PROGRESS.txt'
    if progress.exists() and progress.read_text(encoding='utf-8') != result[progress.name]:
        raise ValueError('Личный прогресс изменён; сохрани его копию. Перезапись запрещена.')
    destination.mkdir(parents=True, exist_ok=True)
    for name, text in result.items():
        (destination/name).write_text(text, encoding='utf-8', newline='\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        for name, text in documents().items():
            path = DESTINATION/name
            if not path.exists() or path.read_text(encoding='utf-8') != text:
                raise SystemExit(f'Экспорт устарел: {name}')
        print('Автономные вложения актуальны.')
    else:
        write(DESTINATION)
        print('Новый набор экспортирован; прежний набор не изменён.')


if __name__ == '__main__':
    main()
