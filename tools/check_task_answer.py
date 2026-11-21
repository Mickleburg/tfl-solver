"""Check the explicit task-answer Markdown template, not its mathematics.

Uses only the standard library. Hint quality, Russian usage and preservation
of the original statement require a separate human/editorial review.
"""

from __future__ import annotations

import argparse
from html.parser import HTMLParser
from pathlib import Path
import re


def _without_fences(markdown: str) -> str:
    """Do not interpret HTML-looking text in fenced code as real spoilers."""
    result = []
    fence = ""
    for line in markdown.splitlines(keepends=True):
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line.rstrip("\r\n"))
        if not fence and marker:
            fence = marker[1]
            result.append("\n")
        elif fence:
            if (marker and marker[1][0] == fence[0]
                    and len(marker[1]) >= len(fence) and not marker[2].strip()):
                fence = ""
            result.append("\n")
        else:
            result.append(line)
    return "".join(result)


class _Spoilers(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[dict[str, object]] = []
        self.before: list[str] = []
        self.outside: list[str] = []
        self.issues: list[str] = []
        self.depth = 0
        self.in_summary = False

    def handle_starttag(self, tag, attrs):
        if tag == "details":
            if self.depth:
                self.issues.append("nested-details")
            else:
                self.blocks.append({"summary": [], "body": [], "summaries": 0})
            self.depth += 1
            if any(key == "open" for key, _ in attrs):
                self.issues.append("open-details")
        elif tag == "summary":
            if not self.depth or self.in_summary:
                self.issues.append("misplaced-summary")
            else:
                block = self.blocks[-1]
                block["summaries"] += 1
                self.in_summary = True

    def handle_endtag(self, tag):
        if tag == "summary":
            if not self.in_summary:
                self.issues.append("misplaced-summary")
            self.in_summary = False
        elif tag == "details":
            if not self.depth:
                self.issues.append("unmatched-details-close")
            else:
                if self.in_summary:
                    self.issues.append("unclosed-summary")
                    self.in_summary = False
                self.depth -= 1

    def handle_data(self, data):
        if self.depth:
            field = "summary" if self.in_summary else "body"
            self.blocks[-1][field].append(data)
        elif self.blocks:
            self.outside.append(data)
        else:
            self.before.append(data)


def check_task(markdown: str) -> list[str]:
    """Return structural issues for one task in the documented template."""
    parser = _Spoilers()
    text = _without_fences(markdown)
    # HTMLParser is not a Markdown/MathJax parser: '<n' in a formula must not
    # swallow the next closing tag, nor should inline code create a spoiler.
    def protect(match):
        return match[0].replace("<", "&lt;").replace(">", "&gt;")

    text = re.sub(r"(?s)(`+)(.*?)\1", protect, text)
    text = re.sub(r"(?s)\$\$.*?\$\$|\$(?:\\.|[^$])*\$", protect, text)
    parser.feed(text)
    parser.close()
    issues = list(parser.issues)
    if parser.depth:
        issues.append("unclosed-details")
    if parser.in_summary:
        issues.append("unclosed-summary")
    before = "".join(parser.before)
    condition = re.search(r"(?m)^### Условие\s*$", before)
    if not condition:
        issues.append("missing-condition")
    elif not re.search(r"\bТребуется\s+\S", before[condition.end():]):
        issues.append("missing-requirement")
    if len(parser.blocks) != 2:
        issues.append("expected-two-spoilers")
    for index, block in enumerate(parser.blocks):
        expected = ("Подсказка к решению", "Решение")
        summary = " ".join("".join(block["summary"]).split())
        if (index >= len(expected) or block["summaries"] != 1
                or summary != expected[index]):
            issues.append("wrong-spoiler-label-or-order")
        if not "".join(block["body"]).strip():
            issues.append("empty-spoiler")
    if "".join(parser.outside).strip():
        issues.append("text-outside-spoilers")
    return sorted(set(issues))


def check_document(markdown: str) -> list[str]:
    """Check each '## Задача …' block, or a single unnumbered task."""
    # Remove fences before splitting so example headings in code are ignored.
    text = _without_fences(markdown)
    headings = list(re.finditer(r"(?m)^## Задача\b[^\n]*", text))
    if not headings:
        return check_task(text)
    issues = []
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        for issue in check_task(text[heading.start():end]):
            issues.append(f"{heading[0]}: {issue}")
    return issues


def check_github_document(markdown: str) -> list[str]:
    """Strict authoring profile, not a GitHub renderer or a proof checker.

    Accept single-line $...$ and $`...`$ only. Literal code fences are ignored;
    a wrapping fence around the entire document is not an issue body.
    """
    text = _without_fences(markdown)
    issues = check_document(markdown)
    headings = re.findall(r"(?m)^## Задача[^\n]*", text)
    if not headings or any(not re.fullmatch(r"## Задача \d+[а-яА-Я]?\. \S.*", h) for h in headings):
        issues.append("github-task-heading")
    return sorted(set(issues + check_github_syntax(markdown)))


def check_github_syntax(markdown: str) -> list[str]:
    """Source checks for both task answers and ordinary discussion comments.

    GitHub Markdown runs before its math renderer: backslash-escaped
    punctuation in plain dollar math can be consumed by Markdown.
    This is not an actual MathJax or browser-rendering test.
    """
    text = _without_fences(markdown)
    issues = []
    lines = text.splitlines()
    table_columns = None
    for number, line in enumerate(lines):
        if "</summary>" in line and number + 1 < len(lines) and lines[number + 1].strip():
            issues.append("blank-after-summary")
        if "</details>" in line and number and lines[number - 1].strip():
            issues.append("blank-before-details-close")
        if re.search(r"\\(?:operatorname|begin\{(?:aligned|array)\})", line):
            issues.append("unsupported-math-command")
        if any(token in line for token in (r"\[", r"\]", r"\(", r"\)")):
            issues.append("legacy-math-delimiter")
        # Scan math before inline code, because GitHub's $`...`$ is math.
        i = 0
        while i < len(line):
            if line[i] == "\\":
                i += 2
                continue
            if line[i] == "`":
                ticks = re.match(r"`+", line[i:])[0]
                end = line.find(ticks, i + len(ticks))
                if end < 0:
                    issues.append("unclosed-inline-code")
                    break
                if re.search(r"\$|\\(?:frac|mathrm|displaystyle|lvert|mid)\b", line[i:end]):
                    issues.append("math-in-code")
                i = end + len(ticks)
                continue
            if line[i] != "$":
                i += 1
                continue
            if line.startswith("$$", i):
                issues.append("github-double-dollar")
                i += 2
                continue
            start = i
            code_math = line.startswith("$`", i)
            opening = 2 if code_math else 1
            closing = "`$" if code_math else "$"
            end = i + opening
            while end < len(line):
                if line[end] == "\\":
                    end += 2
                elif line.startswith(closing, end):
                    break
                else:
                    end += 1
            if end >= len(line):
                issues.append("unclosed-math")
                break
            body = line[i + opening:end]
            # Markdown can consume escapes or pair asterisks as emphasis before
            # GitHub's math renderer receives ordinary $...$ source.
            if not code_math and re.search(r"\\[{}#_]|\*", body):
                issues.append("markdown-sensitive-math-use-backticks")
            nesting = 0
            pos = 0
            while pos < len(body):
                char = body[pos]
                if char == "\\":
                    pos += 2
                    continue
                if char == "#":
                    issues.append("unescaped-math-hash")
                if char == "{":
                    nesting += 1
                elif char == "}":
                    nesting -= 1
                    if nesting < 0:
                        issues.append("unbalanced-math-braces")
                pos += 1
            if nesting:
                issues.append("unbalanced-math-braces")
            if "|" in body and line.strip().startswith("|"):
                issues.append("raw-pipe-in-math")
            if not body.strip():
                issues.append("empty-math")
            if r"\displaystyle" in body:
                if not code_math or line.strip() != line[start:end + len(closing)]:
                    issues.append("display-math-own-line")
                if (number == 0 or lines[number - 1].strip()
                        or number + 1 == len(lines) or lines[number + 1].strip()):
                    issues.append("display-math-blank-lines")
            i = end + len(closing)
        if line.strip().startswith("|"):
            columns = len(re.split(r"(?<!\\)\|", line.strip())) - 2
            if table_columns is not None and columns != table_columns:
                issues.append("table-column-count")
            table_columns = columns
        else:
            table_columns = None
    return sorted(set(issues))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--github", action="store_true", help="strict GitHub Issue task profile")
    mode.add_argument("--github-text", action="store_true", help="GitHub source syntax for ordinary comments")
    args = parser.parse_args(argv)
    try:
        checker = check_github_syntax if args.github_text else check_github_document if args.github else check_document
        issues = checker(args.file.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError) as error:
        print(f"ERROR: {error}")
        return 2
    for issue in issues:
        # ASCII escaping keeps diagnostics usable on Windows terminals.
        print("FAIL: " + issue.encode("ascii", "backslashreplace").decode("ascii"))
    if not issues:
        if args.github or args.github_text:
            print("PASS: source syntax only; rendering and mathematical meaning need review")
        else:
            print("PASS: structure only; meaning, hint quality and language need review")
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
