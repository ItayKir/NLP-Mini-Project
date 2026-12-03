"""Zero-dependency Markdown -> Academic Print HTML -> Headless Chrome/Edge PDF exporter.

Converts `report/FINAL_REPORT.md` into `report/FINAL_REPORT.html` and renders
`report/FINAL_REPORT.pdf` via local Chrome/Edge headless printing with:
  - Native Unicode bidirectional Hebrew + Latin rendering
  - Clean A4 academic print typography & styled tables
  - Embedded high-DPI figures (with figure captions and page-break protection)
  - Clean HTML rendering of inline math expressions (no raw `$` LaTeX tokens)
"""

from __future__ import annotations

import html
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MD_PATH = ROOT / "report" / "FINAL_REPORT.md"
HTML_PATH = ROOT / "report" / "FINAL_REPORT.html"
PDF_PATH = ROOT / "report" / "FINAL_REPORT.pdf"


def render_inline_math(expr: str) -> str:
    """Convert lightweight inline LaTeX used in FINAL_REPORT.md to crisp HTML."""
    s = expr.strip()
    replacements = [
        (r"\\%", "%"),
        (r"\\ge\b", "≥"),
        (r"\\le\b", "≤"),
        (r"\\times\b", "×"),
        (r"\\to\b", "→"),
        (r"\\Delta", "Δ"),
        (r"\\text\{([^}]*)\}", r"\1"),
        (r"\\log_2", "log<sub>2</sub>"),
        (r"F_1", "<i>F</i><sub>1</sub>"),
        (r"R\^2", "<i>R</i><sup>2</sup>"),
        (r"_\{([^}]*)\}", r"<sub>\1</sub>"),
        (r"_([A-Za-z0-9]+)", r"<sub>\1</sub>"),
        (r"\^\{([^}]*)\}", r"<sup>\1</sup>"),
        (r"\^([A-Za-z0-9]+)", r"<sup>\1</sup>"),
    ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s)
    # Italicize standalone single-letter math vars like N, p, z, L
    s = re.sub(r"\b([NpzL])\b", r"<i>\1</i>", s)
    return f'<span class="math">{s}</span>'


def format_inline(text: str, base_dir: Path) -> str:
    """Format inline Markdown (code, math, bold, italic, links)."""
    # Protect inline code first
    code_slots: list[str] = []

    def _save_code(m: re.Match) -> str:
        code_slots.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{len(code_slots)-1}\x00"

    t = re.sub(r"`([^`]+)`", _save_code, text)

    # Protect inline math $...$
    math_slots: list[str] = []

    def _save_math(m: re.Match) -> str:
        math_slots.append(render_inline_math(m.group(1)))
        return f"\x00MATH{len(math_slots)-1}\x00"

    t = re.sub(r"\$([^$]+)\$", _save_math, t)

    # Escape HTML
    t = html.escape(t)

    # Markdown links [label](href)
    def _link(m: re.Match) -> str:
        lbl, href = m.group(1), m.group(2)
        return f'<a href="{href}">{lbl}</a>'

    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _link, t)

    # Bold first (so nested *italics* inside **bold** work cleanly), then italic
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", r"<em>\1</em>", t)

    # Restore math and code
    for i, m_html in enumerate(math_slots):
        t = t.replace(f"\x00MATH{i}\x00", m_html)
    for i, c_html in enumerate(code_slots):
        t = t.replace(f"\x00CODE{i}\x00", c_html)
    return t


def md_to_html(md_text: str, base_dir: Path) -> str:
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)
    fig_counter = 0

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if stripped in ("---", "***", "___"):
            out.append("<hr/>")
            i += 1
            continue

        # Headings
        hm = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if hm:
            lvl = len(hm.group(1))
            cls = ' class="report-title"' if lvl == 1 else ""
            out.append(f"<h{lvl}{cls}>{format_inline(hm.group(2), base_dir)}</h{lvl}>")
            i += 1
            continue

        # Standalone Image: ![caption](path)
        im = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if im:
            fig_counter += 1
            cap = im.group(1)
            rel_path = im.group(2)
            abs_img = (base_dir / rel_path).resolve()
            img_uri = abs_img.as_uri()
            out.append(
                f'<figure class="fig-block">'
                f'<img src="{img_uri}" alt="{html.escape(cap)}"/>'
                f"<figcaption><strong>Figure {fig_counter}.</strong> {html.escape(cap)}</figcaption>"
                f"</figure>"
            )
            i += 1
            continue

        # Blockquote (metadata banner)
        if stripped.startswith(">"):
            bq_lines = []
            while i < n and lines[i].strip().startswith(">"):
                bq_lines.append(format_inline(lines[i].strip().lstrip(">").strip(), base_dir))
                i += 1
            out.append('<div class="meta-box">' + "<br/>".join(bq_lines) + "</div>")
            continue

        # Markdown Table
        if "|" in stripped and i + 1 < n and re.match(r"^\|?[\s:|\-]+\|?$", lines[i + 1].strip()):
            header_cells = [c.strip() for c in stripped.strip("|").split("|")]
            align_cells = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            aligns = []
            for a in align_cells:
                if a.startswith(":") and a.endswith(":"):
                    aligns.append("center")
                elif a.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            body_rows = []
            while i < n and "|" in lines[i].strip() and lines[i].strip():
                body_rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1

            tbl = ['<div class="table-wrap"><table><thead><tr>']
            for idx, hc in enumerate(header_cells):
                al = aligns[idx] if idx < len(aligns) else "left"
                tbl.append(f'<th style="text-align:{al}">{format_inline(hc, base_dir)}</th>')
            tbl.append("</tr></thead><tbody>")
            for row in body_rows:
                tbl.append("<tr>")
                for idx, cell in enumerate(row):
                    al = aligns[idx] if idx < len(aligns) else "left"
                    tbl.append(f'<td style="text-align:{al}">{format_inline(cell, base_dir)}</td>')
                tbl.append("</tr>")
            tbl.append("</tbody></table></div>")
            out.append("".join(tbl))
            continue

        # Ordered or unordered list (supporting 1-level nested bullets & blank lines between items)
        if re.match(r"^(\d+\.\s+|[-*]\s+)", stripped):
            m_ol = re.match(r"^(\d+)\.\s+", stripped)
            is_ol = bool(m_ol)
            start_num = int(m_ol.group(1)) if m_ol else 1
            tag = "ol" if is_ol else "ul"
            items: list[str] = []
            while i < n:
                if not lines[i].strip():
                    # Continue same list if next non-blank line is another item of same list kind
                    j = i + 1
                    while j < n and not lines[j].strip():
                        j += 1
                    if j < n:
                        nxt = lines[j].strip()
                        if (is_ol and re.match(r"^\d+\.\s+", nxt)) or ((not is_ol) and re.match(r"^[-*]\s+", nxt)):
                            i = j
                            continue
                    break
                cur = lines[i]
                cur_s = cur.strip()
                indent = len(cur) - len(cur.lstrip(" "))
                m_top = re.match(r"^(?:\d+\.\s+|[-*]\s+)(.*)$", cur_s)
                if not m_top:
                    break
                if indent >= 2 and items:
                    if "<ul>" not in items[-1]:
                        items[-1] += f"<ul><li>{format_inline(m_top.group(1), base_dir)}</li></ul>"
                    else:
                        items[-1] = items[-1][:-5] + f"<li>{format_inline(m_top.group(1), base_dir)}</li></ul>"
                else:
                    items.append(format_inline(m_top.group(1), base_dir))
                i += 1
            open_tag = f'<ol start="{start_num}">' if (is_ol and start_num != 1) else f"<{tag}>"
            out.append(open_tag + "".join(f"<li>{it}</li>" for it in items) + f"</{tag}>")
            continue

        # Normal paragraph
        para_lines = []
        while i < n and lines[i].strip() and not re.match(r"^(#{1,4}\s+|!\[|>|---|[-*]\s+|\d+\.\s+)", lines[i].strip()):
            if "|" in lines[i].strip() and i + 1 < n and re.match(r"^\|?[\s:|\-]+\|?$", lines[i + 1].strip()):
                break
            para_lines.append(format_inline(lines[i].strip(), base_dir))
            i += 1
        out.append("<p>" + " ".join(para_lines) + "</p>")

    return "\n".join(out)


CSS = """
@page {
  size: A4;
  margin: 16mm 15mm 18mm 15mm;
  @bottom-center {
    content: "Page " counter(page) " of " counter(pages);
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.5pt;
    color: #64748B;
  }
}
* { box-sizing: border-box; }
body {
  font-family: "Segoe UI", "David", "Arial", sans-serif;
  font-size: 9.6pt;
  line-height: 1.48;
  color: #1E293B;
  max-width: 190mm;
  margin: 0 auto;
  padding: 0;
}
h1.report-title {
  font-size: 17.5pt;
  line-height: 1.25;
  color: #0F172A;
  border-bottom: 2.5px solid #1E3A8A;
  padding-bottom: 8px;
  margin: 0 0 12px 0;
}
h2 {
  font-size: 12.8pt;
  color: #1E3A8A;
  border-bottom: 1px solid #CBD5E1;
  padding-bottom: 3px;
  margin: 18px 0 8px 0;
  page-break-after: avoid;
}
h3 {
  font-size: 10.6pt;
  color: #0F172A;
  margin: 12px 0 5px 0;
  page-break-after: avoid;
}
p { margin: 5px 0 8px 0; text-align: justify; }
hr { border: none; border-top: 1px solid #E2E8F0; margin: 12px 0; }
.meta-box {
  background: #F8FAFC;
  border-left: 4px solid #1E3A8A;
  padding: 9px 12px;
  margin: 8px 0 14px 0;
  font-size: 8.8pt;
  line-height: 1.5;
  color: #334155;
}
ul, ol { margin: 4px 0 8px 0; padding-left: 20px; }
li { margin-bottom: 3.5px; }
code {
  font-family: "Consolas", "Courier New", monospace;
  font-size: 8.6pt;
  background: #F1F5F9;
  padding: 1px 4px;
  border-radius: 3px;
  color: #0F172A;
}
.math { font-family: "Cambria Math", "Times New Roman", serif; }
a { color: #1D4ED8; text-decoration: none; }
.table-wrap {
  margin: 9px 0 12px 0;
  page-break-inside: avoid;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 8.3pt;
  line-height: 1.35;
}
thead th {
  background: #1E3A8A;
  color: #FFFFFF;
  font-weight: 600;
  padding: 5px 6px;
  border: 1px solid #1E3A8A;
}
tbody td {
  padding: 4.5px 6px;
  border: 1px solid #CBD5E1;
  vertical-align: top;
}
tbody tr:nth-child(even) { background: #F8FAFC; }
figure.fig-block {
  margin: 10px 0 14px 0;
  text-align: center;
  page-break-inside: avoid;
}
figure.fig-block img {
  max-width: 100%;
  max-height: 112mm;
  width: auto;
  height: auto;
  border: 1px solid #E2E8F0;
  border-radius: 3px;
}
figure.fig-block figcaption {
  margin-top: 4px;
  font-size: 8.3pt;
  color: #475569;
  font-style: italic;
}
"""


def find_browser() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("No headless Chrome or Edge executable found.")


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    body_html = md_to_html(md_text, MD_PATH.parent)
    full_html = (
        "<!DOCTYPE html>\n<html lang='en'>\n<head>\n<meta charset='utf-8'/>\n"
        "<title>Locative Alternation and Motion Verbs Across 3,000 Years of Hebrew</title>\n"
        f"<style>{CSS}</style>\n</head>\n<body>\n{body_html}\n</body>\n</html>\n"
    )
    HTML_PATH.write_text(full_html, encoding="utf-8")
    print(f"Wrote styled HTML -> {HTML_PATH} ({HTML_PATH.stat().st_size / 1024:.1f} KB)")

    browser = find_browser()
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        "--allow-file-access-from-files",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.resolve().as_uri(),
    ]
    print(f"Rendering PDF via {browser} ...")
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not PDF_PATH.exists():
        print("STDERR:", res.stderr)
        sys.exit(1)
    print(f"Successfully rendered PDF -> {PDF_PATH} ({PDF_PATH.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
