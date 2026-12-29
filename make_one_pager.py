#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ONE-PAGER WBB: одна страница A4, PDF + Markdown-исходник."""
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, HRFlowable)
import os

F = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("DV", F + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DV-B", F + "DejaVuSans-Bold.ttf"))

INK = colors.HexColor("#111827")
MUT = colors.HexColor("#4b5565")
ACC = colors.HexColor("#0f6b7a")
BG = colors.HexColor("#eef6f7")

st_title = ParagraphStyle("t", fontName="DV-B", fontSize=16, leading=19, textColor=INK, spaceAfter=2)
st_sub = ParagraphStyle("s", fontName="DV", fontSize=9, leading=11.5, textColor=MUT, spaceAfter=6)
st_h = ParagraphStyle("h", fontName="DV-B", fontSize=11, leading=13.5, textColor=ACC, spaceBefore=8, spaceAfter=3)
st_body = ParagraphStyle("b", fontName="DV", fontSize=9.5, leading=12.8, textColor=INK, spaceAfter=2)
st_bul = ParagraphStyle("u", parent=st_body, leftIndent=10, bulletIndent=2, spaceAfter=1.5)
st_form = ParagraphStyle("f", fontName="DV-B", fontSize=12, leading=15, textColor=INK, alignment=1)
st_note = ParagraphStyle("n", fontName="DV", fontSize=8, leading=10.5, textColor=MUT)


def P(t, s=st_body):
    return Paragraph(t, s)


def bullets(items):
    return [Paragraph(f"• {x}", st_bul) for x in items]


def main():
    doc = SimpleDocTemplate("ONE-PAGER.pdf", pagesize=A4,
                            leftMargin=16 * mm, rightMargin=16 * mm,
                            topMargin=14 * mm, bottomMargin=12 * mm,
                            title="WBB · One-pager", author="WBB")
    story = []
    story.append(P("ПРЕДЕЛ БЮДЖЕТА ЗАПИСИ ДЛЯ МЕМРИСТИВНОГО ОБУЧЕНИЯ", st_title))
    story.append(P("Write-budget bound · формально проверенный предел и политика fallback", st_sub))
    author = os.environ.get("AUTHOR", "Anonymous")
    email = os.environ.get("EMAIL", "")
    meta = f"Автор: {author}"
    if email:
        meta += f" · {email}"
    meta += " · 04.12.2026"
    story.append(P(meta, st_note))
    story.append(HRFlowable(width="100%", thickness=0.8, color=ACC, spaceBefore=2, spaceAfter=4))

    story.append(P("Проблема", st_h))
    story.append(P("Мемристивная память изнашивается: ячейка выдерживает E успешных переключений. "
                   "Обучение на таком массиве упирается в ресурс: после исчерпания ячейки «залипают», "
                   "точность падает. Чем больше учишься — тем ближе смерть массива.", st_body))

    story.append(P("Идея", st_h))
    tbl = Table([[P("total_eff ≤ ΣE_i,&nbsp;&nbsp; total_eff = успешные записи + скрытые (disturb)", st_form)]],
                colWidths=[178 * mm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG),
        ("BOX", (0, 0), (-1, -1), 0.6, ACC),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 3))
    story.append(P("Попытки записи не ограничены; ограничены только успешные переходы. "
                   "Когда бюджет исчерпан, обучение переходит на цифровой readout (WOD-RF), "
                   "а память больше не трогается — точность сохраняется.", st_body))

    story.append(P("Что доказано (04.12.2026)", st_h))
    story.extend(bullets([
        "<b>Dafny:</b> 58 verified, 0 errors (инвариант, гетерогенные E, супермартингал, энтропия).",
        "<b>Z3 + Hypothesis:</b> 2/2 слоя; <b>численные теоремы:</b> 10/10.",
        "<b>Исчерпывающий перебор:</b> 48 195 864 состояния, <b>0</b> нарушений.",
        "<b>TLA+:</b> 27 состояний, инвариант держится; <b>кросс-валидация:</b> 4/4; <b>unit:</b> 9/9.",
        "Всё воспроизводится одной командой: <b>./verify.sh → ALL_OK</b>.",
    ]))

    story.append(P("Чем отличается от prior art", st_h))
    story.extend(bullets([
        "<b>eSpine (2021)</b> — endurance-aware маппинг SNN; границы нет.",
        "<b>TIME (2020)</b> — разрежение и wear leveling; эвристики.",
        "<b>ELight (2021)</b> — write-aware training; без per-cell бюджета.",
        "<b>ALLOT (2026)</b> — бюджет для LLM-памяти; без N×E и доказательства.",
        "<b>Наше:</b> формальный инвариант + attempted/factual + скрытые записи + fallback + машинная верификация.",
    ]))

    story.append(P("Чего нет (честно)", st_h))
    story.append(P("Нет кремния и FPGA: результат формальный и модельный, TRL 2–3. "
                   "Патентный черновик и claim chart готовы; заявка — до новых публикаций.", st_body))

    story.append(P("Просьба", st_h))
    story.append(P("15 минут критики: видите ли вы пересечение с eSpine/TIME, которое я не заметил? "
                   "Стоит ли доводить формальную границу до статьи? "
                   "Детали, demo и replication kit — по запросу.", st_body))
    story.append(P("Как проверить", st_h))
    story.append(P("1) Получить replication kit (по запросу). 2) Запустить <b>./verify.sh</b>. "
                   "3) Ожидаемый вывод: <b>ALL_OK</b>; 58 verified · 2/2 · 10/10 · "
                   "48 195 864 состояния · 4/4 · 9/9 · TLA+ No error.", st_body))
    story.append(P("Что дальше", st_h))
    story.append(P("FPGA-прототип (LIF + VTEAM + бюджет-контроллер) · патентная заявка до публикаций · "
                   "независимая репликация.", st_body))

    story.append(Spacer(1, 4))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#d1d5db"), spaceAfter=3))
    story.append(P("Проверка: ./verify.sh · PRIOR-ART-MATRIX.md · CLAIM-CHART.md · demo/wbb_demo.html", st_note))

    doc.build(story)
    print("ONE-PAGER.pdf")


if __name__ == "__main__":
    main()
