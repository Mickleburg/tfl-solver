"""Приём задачи: что в ней дано, что спрашивают, на что она похожа.

Это шаг S0–S1 цикла из `docs/03-AGENT-PLAN.md`. На вход — текст задачи
как его прислал пользователь, на выход — разбор, по которому выбирается
рецепт и метод.

Что модуль делает и чего **не** делает.

Делает: находит в тексте формальные объекты (правила SRS, КС-грамматику,
атрибутную грамматику, регулярное выражение, описание языка в фигурных
скобках, счётчики подслов) и глаголы вопроса («проверить на регулярность»,
«построить минимальный», «завершима ли»), а затем ищет в корпусе похожие
условия с авторскими разборами.

Не делает: не выносит вердикт о классе. `classify` возвращает **ранжированный
список с уликами**, а не ответ; окончательное решение принимает тот, кто
читает задачу, и цена ошибки тут высока — неверно выбранный класс уводит
в неверный метод целиком.

Отдельно: **форма контроля (РК/экзамен/лаба) из текста задачи, как правило,
не выводится.** Одна и та же формулировка «проверить язык на регулярность»
встречается в разных работах. Поэтому форма берётся из пометки пользователя,
а не угадывается; без пометки она просто неизвестна, и это не мешает выбрать
метод. В курсе 2026 номер лабораторной ещё не определяет исторический рецепт.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
from collections import Counter
from dataclasses import dataclass, field

from tfl.hints import Hint, match as match_hints
from tfl.paths import ROOT

__all__ = [
    "Evidence",
    "Candidate",
    "Analysis",
    "analyse",
    "classify",
    "find_features",
    "find_asks",
    "suggest_micro_methods",
    "TaskIndex",
    "load_index",
    "load_seminar_index",
    "FEATURES",
    "ASKS",
]

INDEX_PATH = ROOT / "evals" / "tasks" / "index.jsonl"
SEMINAR_INDEX_PATH = ROOT / "corpus" / "seminars" / "index.jsonl"


# --------------------------------------------------------------------------
# Признаки: что в задаче дано
# --------------------------------------------------------------------------

#: Формальные объекты. Ключ — имя признака, значение — как его опознать.
FEATURES: dict[str, re.Pattern[str]] = {
    # `S′0.a := T.a + S′1.a` — присваивание атрибуту. Самый надёжный признак
    # во всём наборе, но `:=` обязано быть одиночным: в условиях лаб формат
    # входных данных задают в БНФ, где `::=` встречается на каждой строке.
    # Второй вариант ловит ссылку на атрибут (`S2.attr`, `T.free_a`, `S'.a`)
    # там, где присваивание записано через `=`, а не `:=` — так пишут
    # от руки в работах. Отрицательный просмотр назад отсекает
    # µ-выражения (`µY.bX` из экзаменационных билетов), где точка значит
    # совсем другое.
    "атрибутная грамматика": re.compile(
        r"(?<!:):=|(?<![µμ])[A-Z]['′]?[0-9]?\.[A-Za-z_][A-Za-z_0-9]*|"
        r"(?i:постро\w*\s+атрибутн\w*\s+грамматик)"
    ),
    # Правило переписывания: обе части — цепочки строчных букв.
    "правила SRS": re.compile(r"(?<![A-ZА-Я])[a-z][a-z0-9²³]*\s*(?:→|->)\s*[a-z]"),
    # Правило грамматики: слева заглавная буква (возможно со штрихом).
    "КС-грамматика": re.compile(r"[A-Z]['′]?\s*(?:→|->)"),
    "базис": re.compile(r"\bбазис", re.I),
    # Описание языка множеством: `{w | условие}`.
    "описание языка множеством": re.compile(
        r"\{[^}]*[|∣][^}]*\}|Язык\s*\n?\s*[{⟨]|\\lbrace\b[^$]*?\\mid\b"
    ),
    "счётчики подслов": re.compile(
        r"\|\s*w[0-9₀-₉]*\s*\|\s*[a-z]|\|w\||#[a-z]+\([a-z]\)|\|[a-z]\|_\{?[a-z]+"
    ),
    "магазинный автомат": re.compile(r"\b(?:Д?МПА|D?PDA)\b|магазинн\w+\s+автомат", re.I),
    # В извлечённом тексте фигурные скобки описания языка нередко теряются:
    # в LaTeX они набраны крупными разделителями и приходят управляющими
    # символами. Поэтому описание опознаётся ещё и по своей начинке.
    "принадлежность алфавиту": re.compile(r"∈\s*[{(\[]|\\in\s*\\(?:lbrace|Sigma)\b"),
    "конъюнкция условий": re.compile(r"&|∧|\\land\b"),
    "дизъюнкция условий": re.compile(r"∨|\\lor\b|[=<>≤≥≠][^\n]{1,30}\bили\b", re.I),
    # Учитываем uᴿ, u^R и старую запись uR. Название LR(0) не задаёт обращение.
    "реверс": re.compile(r"(?<![A-Z])[a-zω](?:\s*R\b|ᴿ|\^\{?R\b)|\bреверс|обращени"),
    "регулярное выражение": re.compile(r"[a-z()][*∗+]|\([^)]*\|[^)]*\)"),
    "обратные ссылки": re.compile(
        r"\\[1-9]|обратн\w+\s+ссылк|регуляр\w*(?:\s+выражени\w*)?\s+с\s+памят", re.I
    ),
    "язык пар": re.compile(r"x1\s*\n?\s*y1|xi,\s*yi|верхняя строка"),
    "атрибуты как условие": re.compile(r"\.[ab]\s*[><]\s*\w+\.[ab]|атрибут\s+\w+\s+считает", re.I),
    "накачка": re.compile(r"накачк|лемм[аеы] о разраст"),
    "цена в баллах": re.compile(r"\(\d+\s*балл"),
    "числа в позиционной записи": re.compile(r"двоичн|троичн|десятичн|делящ|кратн"),
    "палиндром": re.compile(r"палиндром"),
    "скобочная последовательность": re.compile(r"скобоч|сбалансирован|скобк"),
}

#: Что именно спрашивают. Глагол вопроса определяет метод не меньше, чем объект.
ASKS: dict[str, re.Pattern[str]] = {
    "построить атрибутную грамматику": re.compile(
        r"постро\w*\s+атрибутн\w*\s+грамматик", re.I
    ),
    "регулярность": re.compile(r"регуляр(?!\w*\s+выражени|к[а-яё]*\b)", re.I),
    "КС-свойство": re.compile(
        r"\bКС\b(?![- ]грамматик)|контекстно[- ]свободн(?!\w*\s+грамматик)"
    ),
    "построить КС-грамматику": re.compile(
        r"постро\w*\s+(?:КС[- ]|контекстно[- ]свободн\w+\s+)грамматик"
    ),
    "построить МПА": re.compile(
        r"постро\w*\s+(?:детерминированн\w+\s+)?(?:Д?МПА\b|D?PDA\b|магазинн\w+\s+автомат)"
    ),
    "VPL-свойство": re.compile(r"\bVP[AL]\b|visibly\s+pushdown|видим\w+\s+стек", re.I),
    "детерминизм": re.compile(r"детерминиз|детерминирован|DPDA|\b(?:ДКС|DCFL)\b"),
    "позиционный автомат": re.compile(r"позиционн\w+\s+автомат|\bLR\s*\(\s*0\s*\)", re.I),
    "НФ Хомского": re.compile(r"\bНФХ\b|(?:нормальн\w+\s+форм\w*|НФ)\s+Хомск", re.I),
    "левая рекурсия": re.compile(r"лев\w+\s+рекурс", re.I),
    "лемма Ю": re.compile(r"лемм\w*\s+(?:Шен\w*\s+)?Ю\b", re.I),
    "LL-свойство": re.compile(r"\bLL\b|LL\(|LL-язык"),
    "минимальность": re.compile(r"минимальн"),
    "завершимость": re.compile(r"завершим|заверша\w*\s+ли|\bтерминир"),
    "замкнутость класса": re.compile(r"замкнут"),
    "беспрефиксность": re.compile(r"беспрефиксн|префиксн"),
    "построить распознаватель": re.compile(r"построить\s+(мин\w*\s+)?(ДКА|НКА|КА|автомат|PDA|грамматик|регул)"),
    # Семинары: кодировки, морфизмы, задержка раскодирования.
    "кодировка": re.compile(
        r"кодиру|кодировк|раскодир|декодир|морфизм|инъективн|задержк\w* раскод",
        re.I,
    ),
    # Правила с переменной: `aXb → bXa`.
    "образец с переменной": re.compile(r"образц|образец|(?-i:[a-z][A-Z][a-z])\s*(->|→)"),
    # ЛР5 2023: разбор с гиперстеком, все пути сразу.
    "недетерминированный разбор": re.compile(
        r"графовидн\w* стек|древовидн\w* стек|гиперстек|Generic\s+(SLR|LL|LR)|"
        r"GLR|Томит|лес разбора|SPPF|запакованн\w* лес",
        re.I,
    ),
    # ЛР2 2024 и ЛР3 2023: угадывание автомата запросами к учителю.
    "активное обучение": re.compile(
        r"МАТ|минимально адекватн|угадыват|запрос\w* (об|о) (эквивалентност|включени)|"
        r"L\*|NL\*|активн\w+ обучени",
        re.I,
    ),
    "место в иерархии": re.compile(r"иерархи|класс языка|к какому классу"),
    "эквивалентность": re.compile(r"эквивалентн"),
    "проверка готового решения": re.compile(
        r"найти\s+(?:перв\w+\s+)?ошибк|указать\s+ошибк|"
        r"ошибк\w*\s+в\s+(?:готов\w+\s+)?(?:решени|доказательств)|"
        r"проверить\s+(?:готовое\s+)?решение|нейрослоп",
        re.I,
    ),
    "проанализировать": re.compile(r"проанализировать|исследовать|проверить|является ли|задаёт ли|задајт ли"),
    # В части архивных билетов вопрос представлен одной именной группой.
    "описать язык": re.compile(r"(?:^|\n)\s*(?:\d[.)]\s*)?Язык[\s,]", re.M),
}

# Глагол вопроса часто открывает предложение («Детерминирован ли язык?»),
# поэтому регистр решать не должен. Флаг дописывается здесь, а не в каждой
# строке: так его не забудешь у очередной записи.
ASKS = {
    name: re.compile(pattern.pattern, pattern.flags | re.I)
    for name, pattern in ASKS.items()
}


@dataclass(frozen=True)
class Evidence:
    """Найденная улика: имя признака и кусок текста, где он найден."""

    name: str
    excerpt: str

    def __str__(self) -> str:
        return f"{self.name}: «{self.excerpt}»"


def _found(text: str, table: dict[str, re.Pattern[str]]) -> list[Evidence]:
    out = []
    for name, pattern in table.items():
        match = pattern.search(text)
        if match:
            excerpt = match.group(0).strip().replace("\n", " ")
            out.append(Evidence(name, excerpt[:60]))
    return out


def find_features(text: str) -> list[Evidence]:
    """Формальные объекты, встречающиеся в тексте задачи."""
    return _found(text, FEATURES)


def find_asks(text: str) -> list[Evidence]:
    """Вопросы, которые задача задаёт."""
    return _found(text, ASKS)


MICRO_METHODS: dict[str, tuple[str, ...]] = {
    "описание языка множеством": (
        "выписать область значений переменных",
        "расставить скобки в логическом условии",
        "проверить, что меняется при пустых частях и нулевых показателях",
    ),
    "дизъюнкция условий": (
        "разделить конъюнкции и дизъюнкции на случаи",
        "проверить совместность отрицания дизъюнкции",
    ),
    "правила SRS": (
        "зафиксировать направление каждого правила",
        "посчитать изменение длины и числа символов",
        "проверить перекрытия левых частей",
    ),
    "магазинный автомат": (
        "разделить конечную память и содержимое стека",
    ),
    "построить МПА": (
        "записать переходы x, X/γ и указать способ допуска после чтения всего слова",
    ),
    "построить КС-грамматику": (
        "найти базовые слова и способ добавлять согласованные блоки",
        "обосновать оба включения для полученной грамматики",
    ),
    "КС-грамматика": (
        "выписать базовые выводы для коротких слов",
        "отделить язык грамматики от свойства конкретной грамматики",
    ),
    "атрибутная грамматика": (
        "сначала описать выводимые слова без атрибутных условий",
        "затем выразить вклад каждого правила в атрибуты",
    ),
    "регулярность": (
        "проверить, не упрощается ли определение до известного языка",
        "разобрать короткие слова и крайние случаи",
    ),
    "завершимость": (
        "сначала искать простую монотонную меру",
        "отдельно искать короткую петлю как контрпример",
    ),
    "кодировка": (
        "разделить побуквенную инъективность и однозначность строк",
        "проверить encode/decode на коротком ручном примере",
    ),
    "образец с переменной": (
        "явно указать диапазон строковой переменной",
        "отделить чистые конфигурации от служебных",
    ),
    "проверка готового решения": (
        "проверять шаги по порядку и остановиться на первой ошибке",
        "искать минимальный контрпример к этому шагу",
    ),
}


def suggest_micro_methods(
    evidence: list[Evidence] | tuple[Evidence, ...],
) -> tuple[str, ...]:
    """Предложить короткие подготовительные действия по буквальным уликам."""
    out: list[str] = []
    for item in evidence:
        for method in MICRO_METHODS.get(item.name, ()):
            if method not in out:
                out.append(method)
    return tuple(out[:6])


# --------------------------------------------------------------------------
# Классы задач
# --------------------------------------------------------------------------

#: Вес признака для класса. Отрицательный вес — признак против класса.
#: Веса подобраны по размеченной части индекса (`evals/tasks/index.jsonl`),
#: точность измеряется в `tests/test_intake.py`, а не заявляется.
WEIGHTS: dict[str, dict[str, float]] = {
    "RK2-C": {"атрибутная грамматика": 10, "атрибуты как условие": 3, "КС-грамматика": 1},
    "RK2-A": {"правила SRS": 4, "базис": 6, "КС-грамматика": 2,
              "позиционный автомат": 6, "НФ Хомского": 6, "левая рекурсия": 6,
              "атрибутная грамматика": -10},
    "RK2-B": {"описание языка множеством": 4, "счётчики подслов": 3, "реверс": 2,
              "VPL-свойство": 8, "обратные ссылки": 6, "лемма Ю": 6, "магазинный автомат": 3,
              "принадлежность алфавиту": 3, "конъюнкция условий": 2, "дизъюнкция условий": 2,
              "место в иерархии": 2, "атрибутная грамматика": -10, "базис": -4},
    "RK1-A": {"язык пар": 8, "числа в позиционной записи": 4, "регулярность": 1,
              "атрибутная грамматика": -10},
    "RK1-B": {"счётчики подслов": 4, "регулярность": 2, "описание языка множеством": 1,
              "принадлежность алфавиту": 2, "конъюнкция условий": 1, "дизъюнкция условий": 1,
              "атрибутная грамматика": -10, "базис": -4},
    "RK1-C": {"палиндром": 5, "скобочная последовательность": 4,
              "регулярное выражение": 2, "регулярность": 2,
              "атрибутная грамматика": -10},
    "LAB-1": {"правила SRS": 4, "завершимость": 5, "базис": -2},
    "LAB-2": {"регулярное выражение": 3, "минимальность": 3,
              "построить распознаватель": 2},
    "LAB-3": {"детерминизм": 5, "беспрефиксность": 4, "КС-грамматика": 2,
              "LL-свойство": 2},
    "LAB-4": {"КС-грамматика": 1, "КС-свойство": 2},
    "LAB-5": {"недетерминированный разбор": 9, "КС-грамматика": 1},
    "MAT": {"активное обучение": 9, "построить распознаватель": 1},
    "CODE": {"кодировка": 8, "образец с переменной": 6},
    "EXAM-1": {"регулярность": 2, "КС-свойство": 2, "описание языка множеством": 1},
    "EXAM-2": {"LL-свойство": 4, "детерминизм": 2, "КС-грамматика": 2},
    "EXAM-3": {"замкнутость класса": 6, "завершимость": 3},
    "EXAM-ERROR": {"проверка готового решения": 12},
    "PHARMA": {"цена в баллах": 8},
}

#: Какие классы возможны при данной пометке пользователя.
CURRENT_LAB_CLASSES = ("LAB-1", "LAB-2", "LAB-3", "LAB-4", "LAB-5", "MAT")
CURRENT_RK_CLASSES = (
    "RK1-A", "RK1-B", "RK1-C", "RK2-A", "RK2-B", "RK2-C"
)
BY_FORM: dict[str, tuple[str, ...]] = {
    "РК": CURRENT_RK_CLASSES,
    "РК1": ("RK1-A", "RK1-B", "RK1-C"),
    "РК2": ("RK2-A", "RK2-B", "RK2-C"),
    "экзамен": ("EXAM-1", "EXAM-2", "EXAM-3", "EXAM-ERROR"),
    "экзамен-ошибка": ("EXAM-ERROR",),
    "ЛР": CURRENT_LAB_CLASSES,
    "ЛР1": CURRENT_LAB_CLASSES,
    "ЛР2": CURRENT_LAB_CLASSES,
    "ЛР3": CURRENT_LAB_CLASSES,
    "ЛР4": CURRENT_LAB_CLASSES,
    "ЛР5": ("LAB-5",),
    "МАТ": ("MAT",),
    # Семинар — форма занятия, а не предметный класс; сохранить CLI-пометку.
    "семинар": tuple(WEIGHTS),
    "Аптека": ("PHARMA",),
}


@dataclass
class Candidate:
    """Класс-кандидат с уликами, по которым он предложен."""

    code: str
    score: float
    evidence: tuple[Evidence, ...] = ()

    def __str__(self) -> str:
        marks = ", ".join(e.name for e in self.evidence)
        return f"{self.code} ({self.score:.0f}): {marks}" if marks else f"{self.code} ({self.score:.0f})"


def classify(text: str, hint: str | None = None, limit: int = 3) -> list[Candidate]:
    """Ранжированный список классов-кандидатов с уликами.

    `hint` — пометка пользователя о форме контроля (`«РК»`, `«ЛР»`,
    `«экзамен»`). Она сужает набор классов, но не подменяет разбор. Номера
    лабораторных 2026 не привязаны к старым содержательным кодам, поэтому
    `ЛР1`…`ЛР4` оставляют доступными все исторические lab-рецепты.

    Возвращается именно список: пустой результат означает «признаков
    не хватило», а один кандидат с большим отрывом — совсем не то же
    самое, что два с равным счётом.
    """
    marks = {e.name: e for e in find_features(text) + find_asks(text)}
    allowed = BY_FORM.get(hint or "", tuple(WEIGHTS))

    scored: list[Candidate] = []
    for code in allowed:
        weights = WEIGHTS.get(code, {})
        score = sum(w for name, w in weights.items() if name in marks)
        if score <= 0:
            continue
        used = tuple(
            marks[name] for name, w in sorted(weights.items(), key=lambda kv: -kv[1])
            if name in marks and w > 0
        )
        scored.append(Candidate(code, score, used))

    scored.sort(key=lambda c: (-c.score, c.code))
    return scored[:limit]


# --------------------------------------------------------------------------
# Поиск похожих задач
# --------------------------------------------------------------------------

TOKEN = re.compile(r"[а-яёa-z]+|\d+|[|&∗*+∈≥≤→↔¬∨∧]")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


@dataclass
class TaskIndex:
    """Индекс условий из корпуса с поиском по косинусной близости.

    Мера — TF-IDF по словам и математическим значкам. Ничего умнее не нужно:
    задача не в семантическом поиске, а в том, чтобы найти вариант того же
    жанра, к которому есть авторский разбор.
    """

    records: list[dict]
    _idf: dict[str, float] = field(default_factory=dict, repr=False)
    _vectors: list[dict[str, float]] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        documents = [tokenize(_search_text(r)) for r in self.records]
        seen: Counter[str] = Counter()
        for tokens in documents:
            seen.update(set(tokens))
        total = len(documents) or 1
        self._idf = {t: math.log(total / (1 + n)) + 1 for t, n in seen.items()}
        self._vectors = [self._vector(tokens) for tokens in documents]

    def __len__(self) -> int:
        return len(self.records)

    def _vector(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        raw = {t: (1 + math.log(n)) * self._idf.get(t, 1.0) for t, n in counts.items()}
        norm = math.sqrt(sum(v * v for v in raw.values())) or 1.0
        return {t: v / norm for t, v in raw.items()}

    def similar(
        self,
        text: str,
        limit: int = 5,
        form: str | None = None,
        exclude: str | None = None,
        *,
        query_coverage_weight: float = 0.0,
        routes: set[str] | None = None,
    ) -> list[tuple[float, dict]]:
        """Похожие условия, от самого близкого.

        Для короткого условия и подробной семинарской карточки чистый косинус
        занижает близость: полезные слова карточки увеличивают её норму. Поэтому
        семинарский поиск может примешать долю покрытия слов самого запроса.
        ``routes`` отсекает карточки другого предметного маршрута до ранжирования.
        """
        if not 0.0 <= query_coverage_weight <= 1.0:
            raise ValueError("query_coverage_weight должен быть от 0 до 1")
        query_tokens = tokenize(text)
        query = self._vector(query_tokens)
        query_terms = set(query_tokens)
        scored: list[tuple[float, dict]] = []
        for vector, record in zip(self._vectors, self.records):
            if form and record["form"] != form:
                continue
            if exclude and record["id"] == exclude:
                continue
            record_routes = set(map(str, record.get("routes", ())))
            if routes is not None and not routes.intersection(record_routes):
                continue
            shared = set(query) & set(vector)
            if not shared:
                continue
            cosine = sum(query[t] * vector[t] for t in shared)
            coverage = len(query_terms & set(vector)) / max(len(query_terms), 1)
            score = (
                (1.0 - query_coverage_weight) * cosine
                + query_coverage_weight * coverage
            )
            scored.append((score, record))
        scored.sort(key=lambda pair: -pair[0])
        return scored[:limit]


def load_index(path: pathlib.Path | None = None) -> TaskIndex:
    """Загрузить индекс, собранный `tools/build_task_index.py`."""
    source = path or INDEX_PATH
    if not source.exists():
        raise FileNotFoundError(
            f"нет {source}; соберите индекс: py -3 tools/build_task_index.py"
        )
    records = [
        json.loads(line)
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return TaskIndex(records)


def _search_text(record: dict) -> str:
    """Текст записи для поиска, включая явные методические метки.

    Старый индекс задач содержит только ``text``. Семинарская память также
    хранит признаки, основной метод и малые приёмы: эти поля важны для поиска
    аналога, но не должны искусственно дописываться к формулировке задачи.
    """
    parts = [str(record.get("text", "")), str(record.get("method", ""))]
    for name in ("signals", "micro_methods", "discovery_path", "prerequisites"):
        value = record.get(name, ())
        if isinstance(value, list):
            parts.extend(str(item) for item in value)
    return "\n".join(part for part in parts if part)


def load_seminar_index(path: pathlib.Path | None = None) -> TaskIndex:
    """Загрузить проверенные карточки уже пройденных семинаров.

    Сырой датированный текст остаётся в ``references/seminar``. В переносимый
    индекс попадает только обезличенная карточка с методом и проверкой.
    Не прошедшие проверку записи намеренно не участвуют в подборе аналога.
    """
    source = path or SEMINAR_INDEX_PATH
    if not source.exists():
        return TaskIndex([])
    records = [
        json.loads(line)
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    required = {
        "id",
        "date",
        "status",
        "routes",
        "text",
        "method",
        "micro_methods",
        "discovery_path",
        "signals",
        "prerequisites",
        "verification",
        "source",
    }
    seen_ids: set[str] = set()
    for number, record in enumerate(records, 1):
        missing = required - set(record)
        if missing:
            raise ValueError(
                f"{source}:{number}: нет полей {', '.join(sorted(missing))}"
            )
        if record["id"] in seen_ids:
            raise ValueError(f"{source}:{number}: повтор id {record['id']}")
        seen_ids.add(record["id"])
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(record["date"])):
            raise ValueError(f"{source}:{number}: неверная дата {record['date']}")
        if record["status"] not in {"raw", "partial", "verified"}:
            raise ValueError(f"{source}:{number}: неверный статус {record['status']}")
        for name in (
            "routes",
            "micro_methods",
            "discovery_path",
            "signals",
            "prerequisites",
        ):
            if not isinstance(record[name], list):
                raise ValueError(f"{source}:{number}: {name} должен быть списком")
        if "required_patterns" in record and not isinstance(
            record["required_patterns"], list
        ):
            raise ValueError(
                f"{source}:{number}: required_patterns должен быть списком"
            )
    verified = [record for record in records if record["status"] == "verified"]
    return TaskIndex(verified)


# --------------------------------------------------------------------------
# Сводный разбор
# --------------------------------------------------------------------------

def _rk2_checks(text: str, hint: str | None, marks: set[str]) -> list[str]:
    """Напоминания из разбора РК2 нужны и при найденном семинарском аналоге."""
    if hint not in (None, "РК", "РК2", "семинар"):
        return []
    checks = []
    if "позиционный автомат" in marks:
        checks.append("LR(0) — замыкай позиции после каждого сдвига, пока не добавлены "
                      "все начальные позиции нетерминалов справа от точки.")
    if "НФ Хомского" in marks:
        checks.append("НФХ — перебери все подмножества вхождений обнуляемых символов "
                      "в каждой правой части, включая повторные вхождения.")
    if "левая рекурсия" in marks:
        checks.append("После подстановки добавь общий рекурсивный хвост к каждой основе βᵢ. "
                      "Для основы ε останется сам хвост.")
    if "обратные ссылки" in marks and not re.search(r"\bCSY\b", text, re.I):
        checks.append("Для РК2 по умолчанию PCRE2. Нумеруй захваты по открывающим скобкам, "
                      "проверь область квантификаторов и последнее завершённое значение. "
                      "Ссылка на незаданную группу не срабатывает.")
    if "правила SRS" in marks and (hint == "РК2" or marks & {"базис", "КС-свойство"}):
        checks.append("Язык SRS над базисом включает ноль шагов и все промежуточные слова. "
                      "Для явного вопроса о нормальных формах отбери только неприводимые.")
    dcfl = "детерминизм" in marks and (
        hint == "РК2" or "описание языка множеством" in marks
        or re.search(r"\b(?:ДКС|DCFL)\b", text, re.I)
    )
    if "лемма Ю" in marks or (dcfl and "построить МПА" not in marks):
        checks.append("Для опровержения через Ю ищи хвост с блоком, растущим с p. "
                      "Сверь первые буквы хвостов и исключи обе альтернативы для всех разбиений.")
    return checks


@dataclass
class Analysis:
    """Всё, что удалось понять о задаче до начала решения."""

    text: str
    hint: str | None
    features: tuple[Evidence, ...]
    asks: tuple[Evidence, ...]
    candidates: tuple[Candidate, ...]
    similar: tuple[tuple[float, dict], ...] = ()
    hints: tuple[Hint, ...] = ()
    mode: str = "training"
    seminar_similar: tuple[tuple[float, dict], ...] = ()
    micro_methods: tuple[str, ...] = ()

    def rk2_checks(self) -> list[str]:
        return _rk2_checks(self.text, self.hint, {e.name for e in self.features + self.asks})

    @property
    def confident(self) -> bool:
        """Есть ли отрыв у лидера.

        Без отрыва выбирать класс автоматически нельзя: разница между
        `RK1-B` и `RK2-B` — это разница между «доказать нерегулярность»
        и «определить место в иерархии», и метод у них разный.
        """
        if not self.candidates:
            return False
        if len(self.candidates) == 1:
            return True
        return self.candidates[0].score >= self.candidates[1].score + 3

    def report(self) -> str:
        lines = ["## Разбор задачи", ""]
        lines.append(f"Пометка пользователя: {self.hint or '—'}")
        lines.append(f"Режим решения: {self.mode}")
        lines.append("")
        if self.hint in {"ЛР1", "ЛР2", "ЛР3", "ЛР4"}:
            lines.append(
                "> В курсе 2026 номер лабораторной не выбирает старый рецепт: "
                "маршрут определяется полным условием."
            )
            lines.append("")
        if self.hint in {"ЛР5", "Аптека"}:
            lines.append(
                "> Эта форма архивная для курса 2026; материал используется "
                "только как источник методов и регрессий."
            )
            lines.append("")
        lines.append("**Что дано:** " + (", ".join(e.name for e in self.features) or "не опознано"))
        lines.append("")
        lines.append("**Что спрашивают:** " + (", ".join(e.name for e in self.asks) or "не опознано"))
        lines.append("")
        lines.append("**Кандидаты:**")
        lines.append("")
        if not self.candidates:
            lines.append("* признаков не хватило — класс определяйте вручную")
        for candidate in self.candidates:
            lines.append(f"* {candidate}")
        lines.append("")
        if not self.confident and self.candidates:
            lines.append("> Отрыва у лидера нет: класс не определён, "
                         "выбирать метод по этому списку нельзя.")
            lines.append("")
        lines.extend(self.rk2_checks())
        if self.micro_methods:
            lines.append("**Малые шаги до основного метода:**")
            lines.append("")
            for method in self.micro_methods:
                lines.append(f"* {method}")
            lines.append("")
        if self.hints:
            lines.append("**Структурные образцы** (гипотезы, не вердикты):")
            lines.append("")
            for hint in self.hints:
                lines.append(f"* {hint}")
                if hint.note:
                    lines.append(f"  * оговорка: {hint.note}")
            lines.append("")
        if self.seminar_similar:
            lines.append("**Сначала проверить аналоги из пройденных семинаров:**")
            lines.append("")
            for score, record in self.seminar_similar:
                head = record["text"].replace("\n", " ")[:90]
                methods = ", ".join(record.get("micro_methods", ())[:3])
                path = " → ".join(record.get("discovery_path", ())[:3])
                lines.append(
                    f"* `{record['id']}` ({score:.2f}, {record['date']}) — "
                    f"{head}… Метод: {record['method']}. Малые приёмы: {methods}. "
                    f"Путь открытия: {path}."
                )
            lines.append("")
        if self.similar:
            lines.append("**Похожие условия из корпуса:**")
            lines.append("")
            for score, record in self.similar:
                head = record["text"].replace("\n", " ")[:90]
                lines.append(f"* `{record['id']}` ({score:.2f}, {record['form']}) — {head}…")
            lines.append("")
        return "\n".join(lines)

    def solver_briefing(self) -> str:
        """Короткий проверяемый стартовый пакет для решающей модели.

        Он содержит результат детерминированного intake, а не готовое решение:
        аналог ещё нужно сопоставить с новым условием и проверить оракулом.
        Формат намеренно линейный, чтобы небольшая модель не тратила контекст
        на обход репозитория и сбор тех же сведений из нескольких файлов.
        """
        lines = ["## Стартовый пакет решателя"]
        lines.append(f"Режим: {self.mode}")
        lines.append(
            "Что спрашивают: "
            + (", ".join(e.name for e in self.asks) or "не опознано")
        )
        if self.candidates:
            candidates = ", ".join(str(candidate) for candidate in self.candidates[:3])
            confidence = "уверенный лидер" if self.confident else "требуется ручная сверка"
            lines.append(f"Кандидаты класса: {candidates} ({confidence}).")
        else:
            lines.append("Кандидаты класса: не найдены; классифицировать вручную.")
        lines.extend(self.rk2_checks())
        if not self.seminar_similar:
            if self.micro_methods:
                lines.append("Малые действия до основного метода:")
                lines.extend(f"- {method}" for method in self.micro_methods)
            lines.append("Проверенного семинарного аналога не найдено.")
            lines.append(
                "Не подбирай аналог по общим словам; выбери метод по структуре условия."
            )
            return "\n".join(lines)

        score, record = self.seminar_similar[0]
        lines.append("Проверенный семинарный аналог-кандидат:")
        lines.append(f"- id: {record['id']} (оценка поиска {score:.2f})")
        lines.append(f"- признаки карточки: {'; '.join(record['signals'])}")
        lines.append(f"- предпосылки переноса: {'; '.join(record['prerequisites'])}")
        lines.append(f"- основной метод: {record['method']}")
        lines.append(
            f"- малые приёмы карточки: {'; '.join(record['micro_methods'])}"
        )
        lines.append("- путь открытия:")
        lines.extend(
            f"  {number}. {step}"
            for number, step in enumerate(record["discovery_path"], 1)
        )
        lines.append("- проверка: " + str(record["verification"]))
        lines.append(
            "Карточка задаёт гипотезу маршрута, а не доказывает новую задачу: "
            "сверь предпосылки и выполни указанную проверку."
        )
        return "\n".join(lines)


def analyse(
    text: str,
    hint: str | None = None,
    index: TaskIndex | None = None,
    limit: int = 5,
    *,
    mode: str = "training",
    seminar_index: TaskIndex | None = None,
) -> Analysis:
    """Полный приём задачи: признаки, вопросы, кандидаты, похожие условия."""
    if mode not in {"training", "full"}:
        raise ValueError("mode должен быть 'training' или 'full'")
    features = tuple(find_features(text))
    asks = tuple(find_asks(text))
    candidates = tuple(classify(text, hint))
    similar: tuple[tuple[float, dict], ...] = ()
    if index is not None:
        similar = tuple(index.similar(text, limit=limit))
    seminar_similar: tuple[tuple[float, dict], ...] = ()
    if seminar_index is not None:
        eligible_seminars = (
            hit
            for hit in seminar_index.similar(
                text,
                limit=len(seminar_index),
                query_coverage_weight=0.5,
                routes={candidate.code for candidate in candidates} or None,
            )
            if all(
                re.search(pattern, text, re.IGNORECASE)
                for pattern in hit[1].get("required_patterns", ())
            )
            if hit[0] >= 0.075
        )
        seminar_similar = tuple(eligible_seminars)[: min(limit, 3)]
    return Analysis(
        text=text,
        hint=hint,
        features=features,
        asks=asks,
        candidates=candidates,
        similar=similar,
        hints=tuple(match_hints(text)),
        mode=mode,
        seminar_similar=seminar_similar,
        micro_methods=suggest_micro_methods(features + asks),
    )
