"""Generate 3 publication-grade vector PDF figures for Paper XI using pure Python PDF 1.4."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
RES_DIR = ROOT / "results"


class PDFCanvas:
    """Minimal zero-dependency vector PDF 1.4 canvas (Helvetica / Helvetica-Bold)."""

    def __init__(self, width: float, height: float) -> None:
        self.w = width
        self.h = height
        self.cmds: list[str] = []

    @staticmethod
    def _esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    def set_stroke(self, r: float, g: float, b: float, lw: float = 1.0) -> None:
        self.cmds.append(f"{r:.3f} {g:.3f} {b:.3f} RG {lw:.2f} w")

    def set_fill(self, r: float, g: float, b: float) -> None:
        self.cmds.append(f"{r:.3f} {g:.3f} {b:.3f} rg")

    def set_dash(self, dash: str = "") -> None:
        self.cmds.append(f"[{dash}] 0 d")

    def line(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.cmds.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")

    def polyline(self, pts: list[tuple[float, float]]) -> None:
        if len(pts) < 2:
            return
        seg = [f"{pts[0][0]:.2f} {pts[0][1]:.2f} m"]
        for x, y in pts[1:]:
            seg.append(f"{x:.2f} {y:.2f} l")
        seg.append("S")
        self.cmds.append(" ".join(seg))

    def rect(self, x: float, y: float, w: float, h: float, fill: bool = False, stroke: bool = True) -> None:
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.cmds.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re {op}")

    def circle(self, cx: float, cy: float, r: float, fill: bool = True, stroke: bool = True) -> None:
        k = 0.55228475 * r
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.cmds.append(
            f"{cx + r:.2f} {cy:.2f} m "
            f"{cx + r:.2f} {cy + k:.2f} {cx + k:.2f} {cy + r:.2f} {cx:.2f} {cy + r:.2f} c "
            f"{cx - k:.2f} {cy + r:.2f} {cx - r:.2f} {cy + k:.2f} {cx - r:.2f} {cy:.2f} c "
            f"{cx - r:.2f} {cy - k:.2f} {cx - k:.2f} {cy - r:.2f} {cx:.2f} {cy - r:.2f} c "
            f"{cx + k:.2f} {cy - r:.2f} {cx + r:.2f} {cy - k:.2f} {cx + r:.2f} {cy:.2f} c {op}"
        )

    def text(
        self, x: float, y: float, s: str, size: float = 8.5, bold: bool = False, align: str = "left", rotate: float = 0.0
    ) -> None:
        font = "F2" if bold else "F1"
        est_w = len(s) * size * 0.50
        dx = -est_w if align == "right" else (-0.5 * est_w if align == "center" else 0.0)
        if abs(rotate) < 1e-3:
            self.cmds.append(f"BT /{font} {size:.1f} Tf 1 0 0 1 {x + dx:.2f} {y:.2f} Tm ({self._esc(s)}) Tj ET")
        else:
            rad = math.radians(rotate)
            c, sn = math.cos(rad), math.sin(rad)
            self.cmds.append(
                f"BT /{font} {size:.1f} Tf {c:.4f} {sn:.4f} {-sn:.4f} {c:.4f} "
                f"{x + dx * c:.2f} {y + dx * sn:.2f} Tm ({self._esc(s)}) Tj ET"
            )

    def save(self, path: Path) -> None:
        stream = ("\n".join(self.cmds) + "\n").encode("latin-1")
        objs = [
            b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
            b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
            f"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.1f} {self.h:.1f}] "
            f"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >> endobj\n".encode(),
            b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
            b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> endobj\n",
            f"6 0 obj << /Length {len(stream)} >> stream\n".encode() + stream + b"endstream endobj\n",
        ]
        out = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for o in objs:
            offsets.append(len(out))
            out.extend(o)
        xref_pos = len(out)
        out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode())
        out.extend(f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode())
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(out))


def draw_axes(
    c: PDFCanvas, x0: float, y0: float, pw: float, ph: float,
    xmin: float, xmax: float, ymin: float, ymax: float,
    xticks: list[float], yticks: list[float],
    xlabel: str, ylabel: str, title: str,
    xtick_labels: list[str] | None = None, ytick_labels: list[str] | None = None,
):
    def mx(x: float) -> float:
        return x0 + (x - xmin) / (xmax - xmin) * pw

    def my(y: float) -> float:
        return y0 + (y - ymin) / (ymax - ymin) * ph

    c.set_fill(0.99, 0.99, 0.995)
    c.set_stroke(0.2, 0.2, 0.25, 0.9)
    c.rect(x0, y0, pw, ph, fill=True, stroke=True)

    c.set_stroke(0.88, 0.88, 0.90, 0.5)
    for xt in xticks:
        c.line(mx(xt), y0, mx(xt), y0 + ph)
    for yt in yticks:
        c.line(x0, my(yt), x0 + pw, my(yt))

    c.set_stroke(0.2, 0.2, 0.25, 0.9)
    c.set_fill(0.1, 0.1, 0.15)
    for i, xt in enumerate(xticks):
        gx = mx(xt)
        c.line(gx, y0, gx, y0 - 3.5)
        lbl = xtick_labels[i] if xtick_labels is not None else f"{xt:g}"
        c.text(gx, y0 - 12.0, lbl, size=7.2, align="center")
    for i, yt in enumerate(yticks):
        gy = my(yt)
        c.line(x0, gy, x0 - 3.5, gy)
        lbl = ytick_labels[i] if ytick_labels is not None else f"{yt:g}"
        c.text(x0 - 6.0, gy - 2.5, lbl, size=7.2, align="right")

    c.text(x0 + 0.5 * pw, y0 - 25.0, xlabel, size=8.3, bold=True, align="center")
    c.text(x0 - 33.0, y0 + 0.5 * ph, ylabel, size=8.3, bold=True, align="center", rotate=90.0)
    c.text(x0 + 0.5 * pw, y0 + ph + 8.0, title, size=8.8, bold=True, align="center")
    return mx, my


def make_fig1() -> None:
    d1 = json.loads((RES_DIR / "01_all_orders_qed_diving_and_cancellation.json").read_text())
    rows = d1["five_system_all_orders_qed"]
    bi = d1["uu_born_infeld_sweep"]
    c = PDFCanvas(540.0, 232.0)

    # Panel (a): All-Orders QED Cancellation across 5 Systems
    mx, my = draw_axes(
        c, 48, 36, 212, 166, -0.5, 4.5, -17.0, 12.5,
        [0, 1, 2, 3, 4], [-15, -10, -5, 0, 5, 10],
        "Heavy-Ion Quasi-Molecule (R_min)", "1s_sigma QED Shift (keV)",
        "(a) Soff-Greiner Non-Perturbative QED Cancellation",
        xtick_labels=[r["system"] for r in rows],
    )
    c.set_stroke(0.25, 0.25, 0.3, 0.9)
    c.line(mx(-0.5), my(0.0), mx(4.5), my(0.0))

    for i, r in enumerate(rows):
        # 4 grouped bars: Uehling (blue), SE (red), WK (orange), Net All-QED (dark green)
        bars = [
            (-12.5, r["dE_ueh_kev"], (0.14, 0.42, 0.80)),
            (-6.0,  r["dE_se_kev"],  (0.82, 0.20, 0.16)),
            (0.5,   r["dE_wk_kev"],  (0.88, 0.56, 0.08)),
            (7.0,   r["dE_all_qed_kev"], (0.10, 0.56, 0.28)),
        ]
        gx = mx(float(i))
        for dx, val, col in bars:
            y_base = my(0.0)
            y_val = my(val)
            c.set_fill(*col)
            c.set_stroke(0.15, 0.15, 0.2, 0.5)
            c.rect(gx + dx, min(y_base, y_val), 5.6, abs(y_val - y_base), fill=True, stroke=True)

    # Compact legend
    leg = [("Uehling VP", (0.14, 0.42, 0.80)), ("Self-Energy", (0.82, 0.20, 0.16)), ("Wichmann-Kroll", (0.88, 0.56, 0.08)), ("Net All-QED", (0.10, 0.56, 0.28))]
    for j, (lbl, col) in enumerate(leg):
        lx = mx(-0.35 + 2.35 * (j % 2))
        ly = my(11.0 - 2.3 * (j // 2))
        c.set_fill(*col)
        c.rect(lx, ly - 1.5, 6.5, 5.0, fill=True, stroke=False)
        c.set_fill(0.1, 0.1, 0.15)
        c.text(lx + 9.0, ly - 1.0, lbl, size=6.4, bold=True)

    # Panel (b): Born-Infeld Nonlinear Vacuum Saturation on U+U T_{e+}
    mx2, my2 = draw_axes(
        c, 315, 36, 205, 166, 2.3, 4.15, -10.0, 315.0,
        [2.5, 3.0, 3.5, 4.0], [0, 75, 150, 225, 300],
        "log10(b_BI / E_Schwinger)", "U+U Positron Peak T_e+ (keV)",
        "(b) Causal Born-Infeld Diving Suppression (U+U)",
        xtick_labels=["316", "1000", "3162", "10000"],
    )
    t_std = [r["T_pos_all_qed_kev"] for r in rows if r["system"] == "U+U"][0]
    c.set_stroke(0.10, 0.56, 0.28, 1.0)
    c.set_dash("4 2")
    c.line(mx2(2.3), my2(t_std), mx2(4.15), my2(t_std))
    c.set_dash("")
    c.set_fill(0.10, 0.50, 0.22)
    c.text(mx2(2.36), my2(t_std + 9.0), f"All-Orders Std QED ({t_std:.1f} keV)", size=6.6, bold=True)

    pts = [(mx2(math.log10(x["b_over_es"])), my2(x["T_pos_kev"])) for x in bi]
    c.set_stroke(0.76, 0.16, 0.18, 2.0)
    c.polyline(pts)
    for x, (px, py) in zip(bi, pts):
        c.set_fill(0.76, 0.16, 0.18)
        c.circle(px, py, 3.3, fill=True, stroke=False)
    c.set_fill(0.45, 0.10, 0.10)
    c.text(mx2(2.68), my2(48.0), "Diving quenched", size=6.8, bold=True, align="center")
    c.text(mx2(2.68), my2(28.0), "(b <= 500 E_S)", size=6.4, align="center")

    c.save(PAPER_DIR / "fig1_all_orders_qed_cancellation_and_bi.pdf")


def make_fig2() -> None:
    d2 = json.loads((RES_DIR / "02_open_quantum_fano_keldysh_vacuum_decay.json").read_text())
    sw = d2["sweeps"]
    c = PDFCanvas(540.0, 232.0)

    # Panel (a): Vacuum-Decay Purity Collapse Tr(rho_1s^2) vs Sticking Time
    mx, my = draw_axes(
        c, 48, 36, 208, 166, -0.5, 12.6, 0.68, 1.02,
        [0, 2, 4, 6, 8, 10, 12], [0.70, 0.80, 0.90, 1.00],
        "Nuclear Sticking Time T_stick (zs)", "Reduced Purity P = Tr(rho_1s^2)",
        "(a) Open-Quantum Vacuum-Decay Purity Collapse",
    )
    curves = [
        ("Pb+Pb (subcrit., Z=164)", sw["Pb+Pb_AllQED"]["runs"], (0.45, 0.48, 0.55)),
        ("U+U (All-QED, Z=184)",    sw["U+U_AllQED"]["runs"],   (0.14, 0.40, 0.82)),
        ("Cm+Cm (All-QED, Z=192)",  sw["Cm+Cm_AllQED"]["runs"], (0.82, 0.18, 0.14)),
    ]
    for idx_c, (lbl, runs, col) in enumerate(curves):
        pts = [(mx(r["t_stick_zs"]), my(r["final_qi"]["purity"])) for r in runs]
        c.set_stroke(*col, 1.9)
        c.polyline(pts)
        c.set_fill(*col)
        for px, py in pts:
            c.circle(px, py, 2.9, fill=True, stroke=False)
        c.text(mx(0.2), my(0.76 - 0.032 * idx_c), lbl, size=6.6, bold=True)

    # Panel (b): Entanglement Entropy S_vN, S_2 & Wootters Concurrence C vs T_stick
    mx2, my2 = draw_axes(
        c, 315, 36, 205, 166, -0.5, 12.6, 0.0, 0.78,
        [0, 2, 4, 6, 8, 10, 12], [0.0, 0.2, 0.4, 0.6, 0.7],
        "Nuclear Sticking Time T_stick (zs)", "Entanglement (nats) / Concurrence",
        "(b) Created e+e- Entanglement & Bell Concurrence",
    )
    # ln(2) Bell limit line
    c.set_stroke(0.35, 0.35, 0.40, 0.9)
    c.set_dash("3 2")
    c.line(mx2(-0.5), my2(math.log(2.0)), mx2(12.6), my2(math.log(2.0)))
    c.set_dash("")
    c.set_fill(0.30, 0.30, 0.35)
    c.text(mx2(0.1), my2(math.log(2.0) + 0.025), "Bell max ln(2) = 0.693 nats", size=6.4)

    cm_runs = sw["Cm+Cm_AllQED"]["runs"]
    uu_runs = sw["U+U_AllQED"]["runs"]
    series = [
        ("Cm+Cm Concurrence C", [(r["t_stick_zs"], r["final_qi"]["concurrence"]) for r in cm_runs], (0.82, 0.18, 0.14), ""),
        ("Cm+Cm S_vN (nats)",   [(r["t_stick_zs"], r["final_qi"]["s_vn_nats"]) for r in cm_runs],   (0.86, 0.46, 0.10), ""),
        ("Cm+Cm S_2 (Renyi-2)", [(r["t_stick_zs"], r["final_qi"]["s_renyi2_nats"]) for r in cm_runs], (0.58, 0.24, 0.72), "3 2"),
        ("U+U Concurrence C",   [(r["t_stick_zs"], r["final_qi"]["concurrence"]) for r in uu_runs], (0.14, 0.40, 0.82), ""),
        ("U+U S_vN (nats)",     [(r["t_stick_zs"], r["final_qi"]["s_vn_nats"]) for r in uu_runs],   (0.12, 0.60, 0.36), "2 2"),
    ]
    for j, (lbl, xy, col, dsh) in enumerate(series):
        pts = [(mx2(x), my2(y)) for x, y in xy]
        c.set_stroke(*col, 1.6)
        c.set_dash(dsh)
        c.polyline(pts)
        c.set_dash("")
        c.set_fill(*col)
        for px, py in pts:
            c.circle(px, py, 2.3, fill=True, stroke=False)
        c.text(mx2(0.15), my2(0.60 - 0.058 * j), lbl, size=6.2, bold=True)

    c.save(PAPER_DIR / "fig2_open_quantum_purity_entanglement_sticking.pdf")


def make_fig3() -> None:
    d3 = json.loads((RES_DIR / "03_multi_facility_exclusion_map.json").read_text())
    sa = [x for x in d3["sector_a_born_infeld_facilities"] if x["lambda_bi_mev"] is not None]
    sb = d3["sector_b_yukawa_x17_comparison"]
    c = PDFCanvas(540.0, 232.0)

    # Panel (a): Sector A Born-Infeld Scale Lambda_BI Reach (log10 MeV) across Facilities
    labels_a = ["U^91+ ESR", "U+U 5keV", "U+U 1keV", "Cm+Cm 5k", "Cm+Cm 1k", "LHC Pb-Pb"]
    mx, my = draw_axes(
        c, 48, 36, 208, 166, -0.6, 5.6, 0.8, 5.5,
        [0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5],
        "Laboratory Facility / Observable", "log10(Lambda_BI / MeV) Reach",
        "(a) Born-Infeld Reach: Static E >> E_S vs. High-q^2",
        xtick_labels=labels_a,
        ytick_labels=["10 MeV", "100 MeV", "1 GeV", "10 GeV", "100 GeV"],
    )
    cols_a = [(0.38, 0.44, 0.56), (0.18, 0.46, 0.82), (0.10, 0.30, 0.72), (0.86, 0.42, 0.14), (0.78, 0.18, 0.14), (0.14, 0.58, 0.32)]
    for i, (row, col) in enumerate(zip(sa, cols_a)):
        val = math.log10(row["lambda_bi_mev"])
        gx = mx(float(i))
        c.set_fill(*col)
        c.set_stroke(0.15, 0.15, 0.2, 0.7)
        c.rect(gx - 10.0, my(0.8), 20.0, my(val) - my(0.8), fill=True, stroke=True)
        c.set_fill(0.1, 0.1, 0.15)
        txt = f"{row['lambda_bi_mev']:.0f}M" if row["lambda_bi_mev"] < 1000 else "100G"
        c.text(gx, my(val) + 5.0, txt, size=6.3, bold=True, align="center")

    c.set_fill(0.12, 0.42, 0.22)
    c.text(mx(2.0), my(4.85), "LHC: high-q^2 photons", size=6.4, bold=True)
    c.set_fill(0.70, 0.18, 0.14)
    c.text(mx(2.0), my(4.45), "FAIR: static q^2~0, E~1000 E_S", size=6.4, bold=True)

    # Panel (b): Sector B Light Yukawa / X17 (0.1 - 100 MeV) Exclusion Map
    mx2, my2 = draw_axes(
        c, 315, 36, 205, 166, -1.1, 2.1, -12.0, -3.5,
        [-1, 0, 1, 2], [-12, -10, -8, -6, -4],
        "log10(m_phi / MeV)", "log10(|alpha_5| = |y_e y_n| / 4pi)",
        "(b) Light Yukawa & X17: FAIR vs. King Plots",
        xtick_labels=["0.1", "1", "10", "100"],
        ytick_labels=["1e-12", "1e-10", "1e-8", "1e-6", "1e-4"],
    )
    # X17 = 16.7 MeV vertical line
    x17_x = mx2(math.log10(16.7))
    c.set_stroke(0.55, 0.20, 0.68, 1.0)
    c.set_dash("3 2")
    c.line(x17_x, my2(-12.0), x17_x, my2(-3.5))
    c.set_dash("")
    c.set_fill(0.45, 0.12, 0.58)
    c.text(x17_x - 3.0, my2(-11.4), "X17 (16.7)", size=6.3, bold=True, align="right")
    # ATOMKI benchmark point alpha_5 = 1e-7
    c.set_fill(0.55, 0.16, 0.70)
    c.circle(x17_x, my2(-7.0), 3.6, fill=True, stroke=False)
    c.text(x17_x - 5.0, my2(-7.2), "ATOMKI", size=6.1, align="right")

    pts_king = [(mx2(math.log10(r["m_phi_mev"])), my2(math.log10(r["king_plot_ca_95cl"]))) for r in sb]
    pts_uu = [(mx2(math.log10(r["m_phi_mev"])), my2(math.log10(r["uu_fair_1kev_bound"]))) for r in sb]
    pts_cm = [(mx2(math.log10(r["m_phi_mev"])), my2(math.log10(r["cmcm_fair_1kev_bound"]))) for r in sb]

    for lbl, pts, col, ly in [
        ("FAIR U+U (1 keV)", pts_uu, (0.14, 0.42, 0.82), -4.1),
        ("FAIR Cm+Cm (1 keV)", pts_cm, (0.82, 0.20, 0.16), -4.75),
        ("Paper III Ca+ King Plot", pts_king, (0.10, 0.56, 0.28), -5.4),
    ]:
        c.set_stroke(*col, 1.7)
        c.polyline(pts)
        c.set_fill(*col)
        for px, py in pts:
            c.circle(px, py, 2.5, fill=True, stroke=False)
        c.text(mx2(-1.02), my2(ly), lbl, size=6.3, bold=True)

    c.save(PAPER_DIR / "fig3_multi_facility_exclusion_map.pdf")


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated all 3 vector PDF figures in paper/.")


if __name__ == "__main__":
    main()
