"""Build the user manual PDF: python docs/manual/build_manual.py

Fills the material table from the engine's catalog into manual.html and prints it to
docs/VCSEL_Simulator_Manual.pdf with headless Chromium (needs node + playwright).
Rebuild whenever a feature or material changes, and commit the PDF with the change."""
import re
import datetime
import html
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from vcsel_sim import materials  # noqa: E402


def materials_table():
    rows = []
    for m in materials.catalog():
        comp = ", ".join(v for v in (m.get("x_label"), m.get("y_label")) if v) or "–"
        rows.append(f"<tr><td><b>{html.escape(m['label'])}</b></td><td>{html.escape(m['category'])}</td>"
                    f"<td>{html.escape(comp)}</td><td>{html.escape(m['reference']).replace(chr(10), '<br>')}</td></tr>")
    return ("<table><tr><th style='width:20%'>Material</th><th style='width:11%'>Family</th>"
            "<th style='width:12%'>Composition</th><th>Model / reference</th></tr>" + "".join(rows) + "</table>")


SUP = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789−+"))
SUP_RUN = re.compile("[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]*[⁰⁴⁵⁶⁷⁸⁹⁻⁺][⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]*")


def fix_superscripts(html):
    """Unicode superscripts such as ⁻⁴ are missing from the body font, so the PDF falls back to another
    font for them and they look out of place. Turn any run that contains one into <sup>…</sup>; plain
    ² and ³ (as in |E|²) are in the font and stay as they are."""
    return SUP_RUN.sub(lambda m: "<sup>" + "".join(SUP[c] for c in m.group(0)) + "</sup>", html)


def main():
    src = open(os.path.join(HERE, "manual.html"), encoding="utf-8").read()
    out = src.replace("{{MATERIALS_TABLE}}", materials_table()).replace("{{DATE}}", datetime.date.today().isoformat())
    out = fix_superscripts(out)
    tmp = os.path.join(HERE, "_build.html")
    open(tmp, "w", encoding="utf-8").write(out)
    pdf = os.path.join(ROOT, "docs", "VCSEL_Simulator_Manual.pdf")
    subprocess.run(["node", os.path.join(HERE, "render_pdf.js"), tmp, pdf], check=True)
    os.remove(tmp)
    print("wrote", pdf)


if __name__ == "__main__":
    main()
