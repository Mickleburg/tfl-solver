"""Render the print-only RK2 introduction as a simple, embedded-font A4 PDF.

Build dependencies: reportlab, plus DejaVu fonts (for example via matplotlib).
Optional PNG previews use PyMuPDF. Mathematical checks use the source Markdown.
"""
from __future__ import annotations

import argparse
from html import escape
from io import BytesIO
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SOURCE = ROOT / 'study/rk2-2026/print'
PDF = SOURCE / 'RK2-BASICS.pdf'


def grammar_blocks(text: str) -> dict[str, str]:
    return dict(re.findall(r'```text ([\w-]+)\n(.*?)\n```', text, re.S))


def source_text() -> str:
    return (SOURCE / 'RK2-BASICS.md').read_text(encoding='utf-8')


def pda_data() -> dict:
    return json.loads((SOURCE / 'pda.json').read_text(encoding='utf-8'))


def stack_trace(data: dict, word: str = '00#11') -> list[tuple[str, str, tuple[str, ...]]]:
    state, stack = data['start'], tuple(data['start_stack'])
    result = [('ε', state, stack)]
    for pos, char in enumerate(word):
        rows = [t for t in data['transitions'] if t['from'] == state and t['read'] == char
                and tuple(t['pop']) == stack[:len(t['pop'])]]
        if len(rows) != 1:
            raise ValueError('Трасса требует единственного входного перехода')
        row = rows[0]
        state = row['to']
        stack = tuple(row['push']) + stack[len(row['pop']):]
        result.append((word[:pos + 1], state, stack))
    return result


def font_directory() -> Path:
    import matplotlib
    return Path(matplotlib.get_data_path()) / 'fonts' / 'ttf'


def build(output: Path = PDF, preview: Path | None = None) -> list[dict]:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Flowable, Paragraph, Preformatted, Spacer, Table, TableStyle
    from tfl.cfg import parse_cfg
    from tools.present_pda import HEADERS, canonical, stack_text

    fonts = font_directory()
    for name, file in [('Body', 'DejaVuSans.ttf'), ('Bold', 'DejaVuSans-Bold.ttf'),
                       ('Mono', 'DejaVuSansMono.ttf')]:
        pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
    pdfmetrics.registerFontFamily('Body', normal='Body', bold='Bold', italic='Body', boldItalic='Bold')
    text = source_text()
    # Missing glyphs fail before saving, rather than silently printing boxes.
    displayed = text + '•⊣₀₁₂ε→'
    for name in ('Body', 'Bold', 'Mono'):
        missing = {c for c in displayed if not c.isspace()
                   and ord(c) not in pdfmetrics.getFont(name).face.charToGlyph}
        if missing:
            raise ValueError(f'В шрифте {name} отсутствуют символы: {missing}')

    styles = {
        'body': ParagraphStyle('body', fontName='Body', fontSize=10.6, leading=14.1, spaceAfter=6),
        'h1': ParagraphStyle('h1', fontName='Bold', fontSize=20, leading=25, spaceAfter=11),
        'h2': ParagraphStyle('h2', fontName='Bold', fontSize=16, leading=20.5, spaceBefore=5, spaceAfter=10),
        'h3': ParagraphStyle('h3', fontName='Bold', fontSize=11.6, leading=15, spaceBefore=7, spaceAfter=7),
        'code': ParagraphStyle('code', fontName='Mono', fontSize=9.6, leading=12.5,
                               leftIndent=10, spaceBefore=2, spaceAfter=9),
        'cell': ParagraphStyle('cell', fontName='Body', fontSize=9.3, leading=12.1),
        'cell-bold': ParagraphStyle('cell-bold', fontName='Bold', fontSize=9.1, leading=11.8),
        'center': ParagraphStyle('center', fontName='Body', fontSize=9.5, leading=12.2, alignment=TA_CENTER),
        'caption': ParagraphStyle('caption', fontName='Body', fontSize=8.6, leading=11.4, spaceAfter=7),
    }
    page_width, page_height = A4
    margin, bottom, top = 46, 40, page_height - 40
    width = page_width - 2 * margin
    view = canonical(pda_data())
    states, edges = parse_cfg(grammar_blocks(text)['lr']).lr0_states()

    def rich(value: str) -> str:
        value = escape(value, quote=False)
        value = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', value)
        return value.replace('&lt;br&gt;', '<br/>')

    def table(rows, widths=None, centered=False, compact=False):
        if any(len(row) != len(rows[0]) for row in rows):
            raise ValueError('Неодинаковое число ячеек в строках таблицы')
        if widths is None:
            widths = [width / len(rows[0])] * len(rows[0])
        data = [[Paragraph(rich(str(cell)), styles['cell-bold' if i == 0 else
                                                  'center' if centered and j == 0 else 'cell'])
                 for j, cell in enumerate(row)] for i, row in enumerate(rows)]
        result = Table(data, colWidths=widths, hAlign='LEFT')
        result.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.Color(.95, .95, .95)),
            ('LINEBELOW', (0, 0), (-1, 0), .5, colors.black),
            ('LINEBELOW', (0, -1), (-1, -1), .35, colors.Color(.6, .6, .6)),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('LEFTPADDING', (0, 0), (-1, -1), 7),
            ('RIGHTPADDING', (0, 0), (-1, -1), 7),
            ('TOPPADDING', (0, 0), (-1, -1), 3 if compact else 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3 if compact else 5),
        ]))
        result.spaceAfter = 9
        return result

    class StackTrace(Flowable):
        def __init__(self):
            super().__init__()
            self.width, self.height = width, 86

        def draw(self):
            c = self.canv
            data = stack_trace(pda_data())
            step = width / len(data)
            c.setLineWidth(.55)
            for i, (prefix, state, symbols) in enumerate(data):
                center = step * (i + .5)
                c.setFont('Body', 9)
                c.drawCentredString(center, 74, prefix)
                # Bottom of the diagram is the bottom of the stack.
                for level, symbol in enumerate(reversed(symbols)):
                    y = 18 + level * 14
                    c.rect(center - 18, y, 36, 14, stroke=1, fill=0)
                    c.drawCentredString(center, y + 3.2, view.stack[symbol])
                c.drawCentredString(center, 3, view.states[state])
            c.setFont('Body', 8)
            c.drawString(0, 87, 'Прочитанный префикс; под ним стек (верхняя ячейка — вершина):')

    def special(token):
        if token == '{{PDA_TABLE}}':
            rows = [HEADERS]
            for row in view.rows:
                rows.append((view.states[row.source], row.read or 'ε', stack_text(row.pop, view.stack),
                             view.states[row.target], stack_text(row.push, view.stack)))
            return [table(rows, [78, 91, 87, 91, width - 347])]
        if token == '{{STACK_TRACE}}':
            return [Spacer(1, 6), StackTrace(), Spacer(1, 5), Paragraph(
                'Трасса слова 00#11. После последней 1 ε-переход переводит q₁ в q₂.', styles['caption'])]
        if token == '{{LR_STATES}}':
            rows = [('Состояние', 'Ситуации')]
            for i, state in enumerate(states):
                rows.append((f'I{i}', '<br>'.join(str(item) for item in sorted(state, key=str))))
            return [table(rows, [86, width - 86], centered=True, compact=True)]
        if token == '{{LR_EDGES}}':
            rows = [('Из', 'По символу → в состояние')]
            for i in range(len(states)):
                outgoing = [(symbol, target) for (source, symbol), target in edges.items() if source == i]
                if outgoing:
                    rows.append((f'I{i}', ';   '.join(f'{symbol} → I{target}' for symbol, target in sorted(outgoing))))
            return [table(rows, [86, width - 86], centered=True, compact=True)]
        raise ValueError(f'Неизвестный блок: {token}')

    def flowables(part):
        lines, index = part.strip().splitlines(), 0
        while index < len(lines):
            line = lines[index].strip()
            if not line:
                index += 1
                continue
            if line.startswith('```'):
                code = []
                index += 1
                while index < len(lines) and not lines[index].startswith('```'):
                    code.append(lines[index])
                    index += 1
                for row in code:
                    if pdfmetrics.stringWidth(row, 'Mono', styles['code'].fontSize) > width - 10:
                        raise ValueError(f'Слишком длинная строка кода: {row}')
                yield Preformatted('\n'.join(code), styles['code'])
            elif line.startswith('{{'):
                yield from special(line)
            elif line.startswith('|'):
                rows = []
                while index < len(lines) and lines[index].strip().startswith('|'):
                    cells = [cell.strip() for cell in lines[index].strip().strip('|').split('|')]
                    if not all(re.fullmatch(r':?-+:?', cell) for cell in cells):
                        rows.append(cells)
                    index += 1
                # Narrative lookup gets wider columns than a short parser table.
                widths = [width * .53, width * .47] if len(rows[0]) == 2 else [width / len(rows[0])] * len(rows[0])
                yield table(rows, widths)
                continue
            elif line.startswith('#'):
                hashes, value = line.split(' ', 1)
                yield Paragraph(rich(value), styles['h' + str(len(hashes))])
            else:
                paragraph = [line]
                while index + 1 < len(lines) and lines[index + 1].strip():
                    if lines[index + 1].startswith(('#', '|', '```', '{{')):
                        break
                    index += 1
                    paragraph.append(lines[index].strip())
                yield Paragraph(rich(' '.join(paragraph)), styles['body'])
            index += 1

    parts = text.split('<!-- page -->')
    stream = BytesIO()
    c = canvas.Canvas(stream, pagesize=A4, pageCompression=1, invariant=1)
    c.setTitle('РК2 · база после РК1')
    c.setAuthor('')
    layouts = []
    for number, part in enumerate(parts, 1):
        c.setFillColor(colors.Color(.35, .35, .35))
        c.setFont('Body', 8)
        c.drawString(margin, page_height - 24, 'ТФЯ · РК2 · базовые приёмы')
        c.drawRightString(page_width - margin, 22, f'{number} / {len(parts)}')
        c.setFillColor(colors.black)
        y = top
        for flowable in flowables(part):
            y -= flowable.getSpaceBefore()
            actual_width, height = flowable.wrapOn(c, width, max(0, y - bottom))
            if actual_width > width + .5 or y - height < bottom:
                raise ValueError(f'Страница {number}: блок {type(flowable).__name__} '
                                 f'выходит за поля, низ {y-height:.1f}, нужно ≥ {bottom}')
            flowable.drawOn(c, margin, y - height)
            y -= height + flowable.getSpaceAfter()
        layouts.append({'page': number, 'body_bottom': round(y, 2),
                        'body_top': round(top, 2), 'page_width': page_width,
                        'page_height': page_height})
        c.showPage()
    c.save()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(stream.getvalue())
    if preview:
        import pymupdf as fitz
        preview.mkdir(parents=True, exist_ok=True)
        document = fitz.open(output)
        for number, page in enumerate(document, 1):
            page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5)).save(preview / f'page-{number:02}.png')
        (preview / 'layout.json').write_text(json.dumps(layouts, indent=2), encoding='utf-8')
    return layouts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=PDF)
    parser.add_argument('--preview-dir', type=Path)
    args = parser.parse_args()
    layouts = build(args.output, args.preview_dir)
    print(json.dumps({'pdf': str(args.output), 'pages': len(layouts),
                      'body_bottoms': [row['body_bottom'] for row in layouts]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
