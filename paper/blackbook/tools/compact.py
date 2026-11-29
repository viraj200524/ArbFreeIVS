"""Layout compaction: floating placement and figure widths for the report chapters.

Usage: python tools/compact.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# figure file -> width as a fraction of \textwidth
WIDTHS = {
    "survey_fig1.pdf": 0.9, "survey_fig2.pdf": 0.78, "survey_fig3.pdf": 0.9, "survey_fig4.pdf": 0.9,
    "survey_fig5.pdf": 0.85, "survey_fig6.pdf": 0.9, "survey_fig7.pdf": 0.9, "survey_fig8.pdf": 0.75,
    "d01_architecture.pdf": 0.86, "d02_data_pipeline.pdf": 0.92, "d03_exact_lfm.pdf": 0.74,
    "d04_training.pdf": 0.92, "d05_usecase.pdf": 0.64, "d06_sequence.pdf": 0.92,
    "d07_activity.pdf": 0.5, "d08_components.pdf": 0.9, "d09_bp_protocol.pdf": 0.9,
    "d10_risk.pdf": 0.9, "d11_timeline.pdf": 0.86,
    "fig_input_checks.png": 0.62, "fig_data_overview.png": 0.95, "eda_05_pca.png": 0.75,
    "fig_bp_calib_tenor.png": 0.9, "fig_calibration.png": 0.9, "fig_bp_level.png": 0.9,
    "fig_bp_w1_latent.png": 0.9, "fig_spy_shapes.png": 0.9, "fig_shapes.png": 0.9, "fig_risk.png": 0.9,
}


def main():
    for tex in sorted((ROOT / "chapters").glob("*.tex")):
        text = tex.read_text(encoding="utf-8")
        new = text.replace("\\begin{figure}[H]", "\\begin{figure}[!htbp]").replace("\\begin{table}[H]", "\\begin{table}[!htbp]")

        def width(m):
            name = m.group(2)
            if name in WIDTHS:
                return f"\\includegraphics[width={WIDTHS[name]}\\textwidth]{{{name}}}"
            return m.group(0)

        new = re.sub(r"\\includegraphics\[width=([0-9.]*)\\textwidth\]\{([^}]*)\}", width, new)
        if new != text:
            tex.write_text(new, encoding="utf-8")
            print("updated", tex.name)


if __name__ == "__main__":
    main()
