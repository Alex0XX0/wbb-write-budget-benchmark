#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ONE-PAGER для педагогов: простыми словами, без жаргона."""
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, HRFlowable)

F = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("DV", F + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DV-B", F + "DejaVuSans-Bold.ttf"))

INK = colors.HexColor("#111827")
MUT = colors.HexColor("#4b5565")
ACC = colors.HexColor("#0f6b7a")
BG = colors.HexColor("#eef6f7")

T = ParagraphStyle("T", fontName="DV-B", fontSize=21, leading=25, textColor=INK, spaceAfter=3)
S = ParagraphStyle("S", fontName="DV", fontSize=11.5, leading=15, textColor=MUT, spaceAfter=8)
H = ParagraphStyle("H", fontName="DV-B", fontSize=13, leading=16, textColor=ACC, spaceBefore=10, spaceAfter=4)
B = ParagraphStyle("B", fontName="DV", fontSize=11.5, leading=16, textColor=INK, spaceAfter=4)
U = ParagraphStyle("U", parent=B, leftIndent=14, bulletIndent=2, spaceAfter=3)
Fm = ParagraphStyle("F", fontName="DV-B", fontSize=16, leading=20, textColor=INK, alignment=1)
N = ParagraphStyle("N", fontName="DV", fontSize=9, leading=12, textColor=MUT)

AUTHOR = os.environ.get("AUTHOR", "Anonymous")
EMAIL = os.environ.get("EMAIL", "")


def P(t, s=B):
    return Paragraph(t, s)


def main():
    doc = SimpleDocTemplate("ONE-PAGER-TEACHER.pdf", pagesize=A4,
                            leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=14 * mm,
                            title="WBB · для педагогов", author=AUTHOR)
    st = []
    st.append(P("СКОЛЬКО РАЗ МОЖНО ПЕРЕПИСАТЬ ПАМЯТЬ?", T))
    st.append(P("Закон бюджета записи — простыми словами", S))
    meta = AUTHOR
    if EMAIL:
        meta += f" · {EMAIL}"
    meta += " · 04.12.2026"
    st.append(P(meta, N))
    st.append(HRFlowable(width="100%", thickness=0.8, color=ACC, spaceBefore=2, spaceAfter=6))

    box = Table([[P("Представьте записную книжку: N страниц, на каждой можно сделать E пометок. "
                    "Всего — не больше N×E. Сколько бы вы ни пытались, больше не влезет.", Fm)]],
                colWidths=[174 * mm])
    box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG),
        ("BOX", (0, 0), (-1, -1), 0.8, ACC),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
    ]))
    st.append(box)
    st.append(Spacer(1, 6))

    st.append(P("Что мы сделали", H))
    st.append(P("• Доказали, что это не просто арифметика: попыток может быть сколько угодно, "
                "а успешных записей — не больше бюджета.", U))
    st.append(P("• Придумали, что делать, когда пометки кончились: учится цифровая «голова», "
                "а книжка больше не трогается. Точность не падает.", U))
    st.append(P("• Учли «скрытые» пометки: запись на одной странице пачкает соседние.", U))

    st.append(P("Как проверили", H))
    st.append(P("• Формальные доказательства на компьютере — не «на глаз».", U))
    st.append(P("• Перебрали 48 195 864 вариантов — ни одного нарушения.", U))
    st.append(P("• Всё повторяется одной командой — результат можно проверить.", U))

    st.append(P("Чего пока нет", H))
    st.append(P("Железа. Это теория и модель, а не готовое устройство. Говорю честно.", B))

    st.append(P("Зачем это нужно", H))
    st.append(P("Память для ИИ, датчиков, телефонов, космоса — везде, где она изнашивается "
                "от перезаписи. Если научиться считать её ресурс, устройства будут жить дольше.", B))

    st.append(P("Просьба", H))
    st.append(P("20 минут, чтобы показать это педагогам: закон, доказательство и демонстрацию. "
                "Без формул на первом слайде. Нужна обратная связь и совет, к кому обратиться дальше.", B))

    st.append(Spacer(1, 6))
    st.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#d1d5db"), spaceAfter=4))
    st.append(P("Проверка: ./verify.sh → ALL_OK · one-pager для учёных — по запросу", N))
    doc.build(st)
    print("ONE-PAGER-TEACHER.pdf")


if __name__ == "__main__":
    main()
