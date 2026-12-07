import html
from urllib.parse import urlsplit

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.shared import Inches, Pt
from markdown_it import MarkdownIt
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def _safe_url(url: str) -> str:
    try:
        parsed = urlsplit(url)
    except ValueError:
        return ""
    return url if parsed.scheme in {"http", "https"} and parsed.netloc else ""


def _numbering(document, ordered: bool, start: int) -> int:
    numbering = document.part.numbering_part.element
    style = "ListNumber" if ordered else "ListBullet"
    for abstract in numbering.xpath("./w:abstractNum"):
        styles = abstract.xpath(
            './*[local-name()="lvl"]/*[local-name()="pStyle"]/@*[local-name()="val"]'
        )
        if style in styles:
            number = numbering.add_num(int(abstract.get(qn("w:abstractNumId"))))
            if ordered:
                number.add_lvlOverride(ilvl=0).add_startOverride(start)
            return number.numId
    raise ValueError(f"Word template is missing the {style} numbering definition")


def _word_hyperlink(paragraph, text: str, url: str, bold: bool, italic: bool) -> None:
    relationship = paragraph.part.relate_to(
        url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True
    )
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), relationship)
    run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    style = OxmlElement("w:rStyle")
    style.set(qn("w:val"), "Hyperlink")
    properties.append(style)
    if bold:
        properties.append(OxmlElement("w:b"))
    if italic:
        properties.append(OxmlElement("w:i"))
    run.append(properties)
    value = OxmlElement("w:t")
    value.set(qn("xml:space"), "preserve")
    value.text = text
    run.append(value)
    link.append(run)
    paragraph._p.append(link)


def _inline(paragraph, tokens) -> str:
    """Render the same inline tokens to Word runs and safe ReportLab markup."""
    bold = italic = False
    link = ""
    output = []
    for token in tokens or []:
        if token.type == "strong_open":
            bold = True
            output.append("<b>")
        elif token.type == "strong_close":
            bold = False
            output.append("</b>")
        elif token.type == "em_open":
            italic = True
            output.append("<i>")
        elif token.type == "em_close":
            italic = False
            output.append("</i>")
        elif token.type == "link_open":
            link = _safe_url(token.attrGet("href") or "")
            if link:
                output.append(
                    f'<link href="{html.escape(link, quote=True)}" color="blue">'
                )
        elif token.type == "link_close":
            if link:
                output.append("</link>")
            link = ""
        elif token.type in {
            "text",
            "code_inline",
            "softbreak",
            "hardbreak",
            "html_inline",
        }:
            text = (
                " "
                if token.type == "softbreak"
                else "\n" if token.type == "hardbreak" else token.content
            )
            if link and "\n" not in text:
                _word_hyperlink(paragraph, text, link, bold, italic)
            else:
                run = paragraph.add_run(text)
                run.bold = bold
                run.italic = italic
                if token.type == "code_inline":
                    run.font.name = "Consolas"
            escaped = html.escape(text).replace("\n", "<br/>")
            output.append(
                f'<font name="Courier">{escaped}</font>'
                if token.type == "code_inline"
                else escaped
            )
    return "".join(output)


def _footer(canvas, document) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 9)
    canvas.drawString(document.leftMargin, 0.4 * inch, "Creatit | Research report")
    canvas.drawRightString(
        document.pagesize[0] - document.rightMargin, 0.4 * inch, str(document.page)
    )
    canvas.restoreState()


def render_report(
    document, report: str, sources: list[dict], title: str, generated_at: str, pdf_path
) -> None:
    normal = document.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(7)
    normal.paragraph_format.line_spacing = 1.15
    section = document.sections[0]
    section.header.paragraphs[0].text = "Creatit | Research report"
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("Page ")
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    document.add_heading(title, level=0)
    document.add_paragraph(f"Generated {generated_at}", style="Subtitle")

    styles = getSampleStyleSheet()
    styles["BodyText"].spaceAfter = 7
    styles["BodyText"].leading = 15
    story = [
        Paragraph(html.escape(title), styles["Title"]),
        Paragraph(html.escape(f"Generated {generated_at}"), styles["Italic"]),
        Spacer(1, 0.2 * inch),
    ]
    tokens = MarkdownIt("commonmark", {"html": False}).parse(report)
    lists = []
    for index, token in enumerate(tokens):
        if token.type in {"bullet_list_open", "ordered_list_open"}:
            ordered = token.type == "ordered_list_open"
            start = int(token.attrGet("start") or 1)
            lists.append(
                {
                    "ordered": ordered,
                    "number": start,
                    "first": False,
                    "num_id": _numbering(document, ordered, start),
                }
            )
        elif token.type in {"bullet_list_close", "ordered_list_close"}:
            lists.pop()
        elif token.type == "list_item_open":
            lists[-1]["first"] = True
        elif token.type in {"heading_open", "paragraph_open"}:
            content = tokens[index + 1]
            if content.type != "inline":
                continue
            is_heading = token.type == "heading_open"
            level = int(token.tag[1]) if is_heading else 0
            is_item = bool(lists and lists[-1]["first"])
            if is_heading:
                paragraph = document.add_heading(level=min(level, 6))
                pdf_style = styles[f"Heading{min(level, 3)}"]
            else:
                style = (
                    "List Number"
                    if is_item and lists[-1]["ordered"]
                    else "List Bullet" if is_item else None
                )
                paragraph = document.add_paragraph(style=style)
                pdf_style = styles["BodyText"]
            bullet = None
            if lists and not is_heading:
                paragraph.paragraph_format.left_indent = Inches(0.25 * len(lists))
                if is_item:
                    num_pr = paragraph._p.get_or_add_pPr().get_or_add_numPr()
                    num_pr.get_or_add_ilvl().val = 0
                    num_pr.get_or_add_numId().val = lists[-1]["num_id"]
                    bullet = (
                        f'{lists[-1]["number"]}.' if lists[-1]["ordered"] else "\u2022"
                    )
                    if lists[-1]["ordered"]:
                        lists[-1]["number"] += 1
                    lists[-1]["first"] = False
                pdf_style = ParagraphStyle(
                    "ReportList",
                    parent=pdf_style,
                    leftIndent=18 * len(lists),
                    firstLineIndent=0,
                    bulletIndent=18 * (len(lists) - 1),
                )
            markup = _inline(paragraph, content.children)
            story.append(Paragraph(markup or " ", pdf_style, bulletText=bullet))
        elif token.type in {"fence", "code_block"}:
            paragraph = document.add_paragraph()
            run = paragraph.add_run(token.content.rstrip("\n"))
            run.font.name = "Consolas"
            story.append(
                Paragraph(
                    html.escape(token.content).replace("\n", "<br/>"), styles["Code"]
                )
            )

    document.add_heading("Sources", level=1)
    story.append(Paragraph("Sources", styles["Heading1"]))
    for index, source in enumerate(sources, 1):
        source_title = str(source.get("title", "Untitled"))
        url = _safe_url(str(source.get("href", "")))
        paragraph = document.add_paragraph()
        paragraph.add_run(f"[{index}] {source_title}")
        markup = html.escape(f"[{index}] {source_title}")
        if url:
            paragraph.add_run("\n")
            _word_hyperlink(paragraph, url, url, False, False)
            safe = html.escape(url, quote=True)
            markup += f'<br/><link href="{safe}" color="blue">{html.escape(url)}</link>'
        story.append(Paragraph(markup, styles["BodyText"]))
    SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
    ).build(story, onFirstPage=_footer, onLaterPages=_footer)
