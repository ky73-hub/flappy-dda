"""Build the 48 x 36 in landscape poster PDF from the figures in docs/poster/figures.

    python scripts/make_figures.py --out docs/poster/figures --fig-scale 0.7 --veryhard
    python scripts/phase4_report.py results/phase4 results/phase4_ablation --out docs/poster/figures \\
        --order p4_fixed p4_rule p4_qlearn p4abl_qlearn_nopenalty --fig-scale 0.62 --figures-only
    python scripts/make_poster.py --out docs/poster/poster.pdf --preview docs/poster/poster_preview.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, FrameBreak, Image, PageTemplate, Paragraph, Spacer, Table,
                                TableStyle)

FIG = Path("docs/poster/figures")
W, H = 48 * inch, 36 * inch
MARGIN, GUTTER, TITLE_H = 0.85 * inch, 0.7 * inch, 4.0 * inch
NCOLS = 4
FOOTER_H = 0
COL_W = (W - 2 * MARGIN - (NCOLS - 1) * GUTTER) / NCOLS

DARK, ACCENT, TEXT, TEXT_2, RULE, SOFT = "#0f4a96", "#f47230", "#191919", "#555555", "#d0d0d0", "#eef4fc"

import matplotlib  # noqa: E402  (ships the full DejaVu family, matching the figures)

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("Sans", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("Sans-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("Sans-Oblique", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-Bold", italic="Sans-Oblique")

BODY = ParagraphStyle("body", fontName="Sans", fontSize=26.5, leading=36, textColor=TEXT, alignment=TA_LEFT,
                      spaceAfter=12)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=34, bulletIndent=4, spaceAfter=9,
                        bulletFontName="Sans-Bold", bulletFontSize=26.5)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=20, leading=26, textColor=TEXT_2, spaceAfter=6)
CAPTION = ParagraphStyle("caption", parent=SMALL, fontName="Sans-Oblique", spaceAfter=16)
H1 = ParagraphStyle("h1", fontName="Sans-Bold", fontSize=42, leading=50, textColor="white", backColor=DARK,
                    borderPadding=(6, 16, 10, 16), spaceBefore=26, spaceAfter=26)
H2 = ParagraphStyle("h2", fontName="Sans-Bold", fontSize=30, leading=38, textColor=TEXT, spaceBefore=8,
                    spaceAfter=6)
CALLOUT = ParagraphStyle("callout", parent=BODY, fontName="Sans-Bold", fontSize=29, leading=39, textColor=DARK,
                         backColor=SOFT, borderPadding=(16, 18, 16, 18), spaceBefore=12, spaceAfter=24)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=21, leading=26, spaceAfter=0)
CELL_B = ParagraphStyle("cellb", parent=CELL, fontName="Sans-Bold")


def fig(name: str, width: float = COL_W) -> Image:
    path = FIG / name
    w, h = PILImage.open(path).size
    return Image(str(path), width=width, height=width * h / w)


def bullets(items: list[str]) -> list[Paragraph]:
    return [Paragraph(t, BULLET, bulletText="•") for t in items]


def section(title: str) -> list:
    return [Paragraph(title, H1)]


def table(rows: list[list[str]], widths: list[float], header=True, zebra=True) -> Table:
    data = [[Paragraph(c, CELL_B if (header and i == 0) else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, hAlign="LEFT")
    style = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 6),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 6), ("LEFTPADDING", (0, 0), (-1, -1), 8),
             ("RIGHTPADDING", (0, 0), (-1, -1), 8), ("LINEBELOW", (0, 0), (-1, 0), 1.5, colors.HexColor(TEXT))]
    if zebra:
        for i in range(1, len(rows)):
            if i % 2 == 0:
                style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f5f5f5")))
    t.setStyle(TableStyle(style))
    return t


def title_bar(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(colors.HexColor(DARK))
    canvas.rect(0, H - TITLE_H, W, TITLE_H, stroke=0, fill=1)
    canvas.setFillColor(colors.white)
    canvas.setFont("Sans-Bold", 74)
    canvas.drawString(MARGIN, H - 1.55 * inch, "Can a Learned Difficulty Controller Help a Deep RL Agent Learn?")
    canvas.setFont("Sans", 38)
    canvas.drawString(MARGIN, H - 2.35 * inch,
                      "Learning-based dynamic difficulty adjustment for a DQN game agent: a controlled comparison")
    canvas.setFont("Sans", 32)
    canvas.drawString(MARGIN, H - 3.2 * inch, "Kishan Yerneni  ·  Rice University  ·  COMP/ELEC 576, Fall 2026  ·  github.com/ky73-hub/flappy-dda")
    logo_h, pad = 2.5 * inch, 0.3 * inch
    logo_w = logo_h * 3835 / 1500
    x0, y0 = W - MARGIN - logo_w - 2 * pad, H - TITLE_H / 2 - logo_h / 2 - pad
    canvas.setFillColor(colors.white)
    canvas.roundRect(x0, y0, logo_w + 2 * pad, logo_h + 2 * pad, 0.25 * inch, stroke=0, fill=1)
    canvas.drawImage(str(FIG / "rice_logo.png"), x0 + pad, y0 + pad, logo_w, logo_h, mask="auto")
    canvas.setFillColor(colors.HexColor(ACCENT))
    canvas.rect(0, H - TITLE_H - 0.12 * inch, W, 0.12 * inch, stroke=0, fill=1)
    canvas.restoreState()


# Very Hard follow-up, 10 seeds (results/phase6_report_10, docs/results/summary_veryhard.csv)
VH = dict(n="10", fixed="7.5", rule="11.6", q="7.1", rnd="7.1", rule_p=".13", q_p=".84", rnd_p=".84",
          rq_p=".10", rr_p=".09", fixed_easier="9 / 10", rule_easier="26 / 23", q_easier="31 / 22",
          rnd_easier="32 / 26", rule_t="34%", q_t="22%", rnd_t="23%", q_in="76%", r_in="5%", q_below="81%",
          settled="6", settled_mean="15.8", other_mean="5.3")


def content() -> list:
    s: list = []
    # ---------------------------------------------------------------- column 1: abstract, background
    s += section("1. Abstract")
    s.append(Paragraph(
        "Game-playing AI agents are usually trained at one fixed difficulty, even though their skill changes a lot "
        "during training. We ask whether a second, small learning agent that <b>chooses the game's difficulty</b> "
        "can help. A deep reinforcement learning player learns a Flappy Bird-style game while a simple learning "
        "controller picks Easy, Medium or Hard every five games. With equal training time and identical tests, "
        "it made players <b>much better on Easy but not on Medium</b>, and no better than a hand-written rule or "
        "random levels. When the target was <b>too hard to learn directly</b>, only the rule's ladder showed a gain, "
        "and only in runs that reached the target.",
        BODY))

    s += section("2. Background & Motivation")
    s.append(Paragraph("<b>Problem.</b> In our game a bird flaps through gaps between moving pipes. A game that is "
                       "too hard early on gives a learner only failures; one that stays easy later teaches little. "
                       "Can the training difficulty itself be <i>learned</i>?", BODY))
    s += bullets([
        "<b>Deep Q-Networks</b> learn to play games from trial and error by predicting the value of each action "
        "[1].",
        "<b>Dynamic difficulty adjustment</b> matches a game's challenge to the player [2]; <b>curriculum "
        "learning</b> orders training from easy to hard [3].",
        "<b>Teacher-student curricula</b> let a separate learner pick the next task [4]; others adapt "
        "levels [5, 6].",
    ])
    s.append(Paragraph(
        "<b>Open question:</b> does a learned teacher beat simple baselines (a fixed level, a threshold rule, "
        "random levels)? <b>Our contribution:</b> a matched-budget test that scores every player on the same fixed "
        "levels, so no teacher looks good by choosing easy games.", BODY))
    s.append(Paragraph("<b>Why it matters:</b> adaptive training is used in simulation, robotics and education; "
                       "when is a learned teacher worth it?", BODY))
    s.append(Spacer(1, 8))
    s.append(fig("system_vertical.png", COL_W * 0.8))
    s.append(Paragraph("Two learners: the DQN plays every frame; the controller picks the level every 5 episodes.",
                       CAPTION))
    s.append(Paragraph("Dataset", H2))
    s.append(Paragraph("None is fixed: the player generates its own data online (1M frames, "
                       "about 2,000 episodes per run). Tests use seeds never trained on.", BODY))
    s.append(FrameBreak())

    # ---------------------------------------------------------------- column 2: experimentation / model
    s += section("3. Experimentation & Model")
    s.append(Paragraph("<b>Data: generated levels.</b> Seeded random pipes; difficulty changes only the gap and "
                       "spacing, never physics. An exact check proved every preset winnable.", BODY))
    s.append(fig("presets.png"))
    s.append(Paragraph("Easy 400/850 px, Medium 300/720 px, Hard 260/550 px (gap/spacing).", CAPTION))
    s.append(Paragraph("<b>Player (deep RL).</b> Double DQN [1, 7] (MLP 7→128→64→2) on 7 game features; replay; reward "
                       "+1 per pipe, −1 per crash; acts every 2 frames.", BODY))
    s.append(Paragraph("<b>Controllers</b> (decide every 5 episodes, start on Easy, target band 2–8 pipes):", BODY))
    s += bullets([
        "<b>Fixed:</b> always Medium.",
        "<b>Rule:</b> mean ≥ 8 → harder; ≤ 2 → easier.",
        "<b>Q-learning:</b> 27 states (level × below/in/above band × trend), reward +1 in band + progress − 0.1 per "
        "switch, ε = 0.1, learned fresh in every run.",
    ])
    s.append(Paragraph("What we tried", H2))
    s.append(table([
        ["Experiment", "Result"],
        ["Reward +0.1 per frame, −5 floor", "✗ under 1 pipe"],
        ["Reward +1 per pipe, −1 per crash", "✓ about 12 pipes on Medium"],
        ["Exploration flapping 50% of the time", "✗ stuck at the ceiling; 10%"],
        ["Update every 4 steps; larger LR, buffer", "✗ no gain or worse"],
        ["Act every 2 frames", "✓ biggest gain: 14.7 vs 7.4"],
        ["Final ε 0.05 → 0.01", "✓ training games 1.5 → 4–7"],
        ["Search-based player to rate difficulty", "✗ unreliable; exact oracle"],
        ["Target band [3, 15] → [2, 8]", "✗ stuck on Easy → ✓ used"],
        ["No switch penalty (ablation)", "2× switching, same scores"],
    ], [COL_W * 0.58, COL_W * 0.42]))
    s.append(Spacer(1, 14))
    s.append(Paragraph("<b>Protocol.</b> 5 seeds × 1M frames per condition (same budget). Score: last 5 checkpoints × "
                       "100 held-out seeds per level; 95% CIs; exact permutation tests vs fixed.", BODY))
    s.append(Paragraph("Where the training time went", H2))
    s.append(table([
        ["Condition", "Easy", "Medium", "Hard", "Switches"],
        ["Fixed Medium", "0%", "100%", "0%", "0"],
        ["Rule", "51%", "47%", "2%", "81"],
        ["Q-learning", "47%", "41%", "12%", "164"],
        ["Q v2, graded*", "65%", "31%", "3%", "177"],
        ["Random level*", "65%", "24%", "10%", "268"],
        ["Target progress*", "60%", "23%", "17%", "92"],
    ], [COL_W * 0.32, COL_W * 0.15, COL_W * 0.17, COL_W * 0.15, COL_W * 0.21]))
    s.append(Paragraph("Share of training frames per level; switches per run (5-seed means). *Follow-ups, defined in 4 (cont.).", SMALL))
    s.append(Paragraph("Demo: the controller in a real run", H2))
    demo = fig("demo_still.png", COL_W * 0.6)
    t = Table([[demo, Paragraph("A real run: the player (left); the controller's window, band, Q-values and "
                                "decision (right).", CAPTION)]],
              colWidths=[COL_W * 0.6 + 16, COL_W * 0.4 - 16], hAlign="LEFT")
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (0, 0), 16), ("TOPPADDING", (0, 0), (-1, -1), 0),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    s.append(t)
    s.append(FrameBreak())

    # ---------------------------------------------------------------- column 3: results
    s += section("4. Results")
    s.append(table([
        ["Mean pipes (held-out)", "Easy", "Medium", "Hard"],
        ["Fixed Medium", "14.6", "<b>13.0</b>", "0.46"],
        ["Rule", "<b>73.6</b> (p=.008)", "9.9 (p=.39)", "0.86 (p=.06)"],
        ["Q-learning", "47.2 (p=.03)", "9.3 (p=.29)", "0.96 (p=.02)"],
        ["Fixed Hard*", "0.16", "0.34", "<b>37.7</b> (p=.008)"],
        ["Q v2, graded*", "41.7 (p=.03)", "7.1 (p=.04)", "0.85 (p=.06)"],
        ["Learn. progress*", "50.2 (p=.02)", "3.2 (p=.008)", "0.64 (p=.32)"],
        ["Random level*", "58.9 (p=.008)", "9.1 (p=.21)", "1.06 (p=.02)"],
        ["Target progress*", "38.0 (p=.02)", "2.8 (p=.008)", "1.02 (p=.12)"],
    ], [COL_W * 0.31, COL_W * 0.24, COL_W * 0.23, COL_W * 0.22]))
    s.append(Paragraph("Means over 5 seeds; p vs fixed Medium. *Follow-up, see 4 (cont.). With 10 seeds: Easy p ≤ .009, "
                       "Medium p ≥ .28.", SMALL))
    s.append(Spacer(1, 14))
    s.append(fig("final.png"))
    s.append(Paragraph("Final score per seed (dots), mean and 95% CI (black).", CAPTION))
    s += bullets([
        "<b>Medium: no gain.</b> Fixed training is best and fastest (10 pipes at 325k frames vs 500–600k); "
        "adaptive runs spent their first 300–400k frames on Easy.",
        "<b>Easy: much better, Hard: slightly</b> (about 1 pipe vs 0.5) with any adaptive schedule.",
        "<b>Skills do not transfer:</b> fixed-Hard players score under 1 pipe on Easy and Medium.",
        "<b>New: adapting added nothing.</b> Random levels matched both controllers (p ≥ .22): the gains come "
        "from practicing several levels.",
    ])
    s.append(Paragraph("When the target is too hard to learn directly", H2))
    s.append(Paragraph("<b>Ladder:</b> gap 300 → 260 → <b>200 px</b> (Very Hard), all at 550 px spacing. "
                       "Winnable, but fixed training on it fails.", BODY))
    s.append(fig("veryhard.png"))
    s.append(Paragraph("Score on Very Hard: per seed (mean, 95% CI) and during training.", CAPTION))
    s.append(table([
        ["Mean pipes (held-out)", "Very Hard", "300 / 260 px", "Time on VH"],
        ["Fixed Very Hard", f"{VH['fixed']}", f"{VH['fixed_easier']}", "100%"],
        ["Rule", f"<b>{VH['rule']}</b> (p={VH['rule_p']})", f"{VH['rule_easier']}", f"{VH['rule_t']}"],
        ["Q-learning", f"{VH['q']} (p={VH['q_p']})", f"{VH['q_easier']}", f"{VH['q_t']}"],
        ["Random level", f"{VH['rnd']} (p={VH['rnd_p']})", f"{VH['rnd_easier']}", f"{VH['rnd_t']}"],
    ], [COL_W * 0.31, COL_W * 0.27, COL_W * 0.22, COL_W * 0.20]))
    s.append(Paragraph(f"Means over {VH['n']} seeds; p vs fixed Very Hard. Rule vs Q-learning p={VH['rq_p']}, "
                       f"vs random p={VH['rr_p']}.", SMALL))
    s += bullets([
        f"<b>The rule's gain needs the target reached:</b> {VH['settled']} runs that settled on Very Hard "
        f"averaged {VH['settled_mean']}; the other 4, {VH['other_mean']}.",
        f"<b>Q-learning left Very Hard</b> when in the band ({VH['q_in']}; rule {VH['r_in']}) and stayed when "
        f"below it ({VH['q_below']}; rule 0%).",
    ])
    s.append(FrameBreak())

    # ---------------------------------------------------------------- column 4: controller, demo, conclusion
    s += section("4. Results (cont.): the controller")
    s.append(fig("decisions_2.png"))
    s.append(Paragraph("Decisions after each kind of 5-episode window (5 runs each, pooled).", CAPTION))
    s += bullets([
        "<b>It learned to raise difficulty:</b> after too-easy Easy windows it moved up 93% of the time "
        "(every seed ≥ 90%).",
        "<b>It mostly did not lower it:</b> after failing on Medium it backed off only 4% (rule: 100%).",
        "Cause: outside the band every level pays 0, so staying beats paying the switch penalty (−0.1).",
    ])
    s.append(Paragraph("Can it be fixed? Follow-ups*", H2))
    s += bullets([
        "<b>Q v2, graded:</b> outside the band it pays minus the distance to the band, not 0, and has no switch "
        "penalty. It backed off more after failing (Hard 64% vs 38%), but scored no better.",
        "<b>Learning progress [4]:</b> picks the level improving fastest; stuck on Easy (78%).",
        "<b>Target progress:</b> rewarded by gains in a Medium test score; mostly noise.",
    ])
    s += section("5. Conclusion")
    s.append(Paragraph("A learned controller broadened skill but did not deepen it. Even on a target too hard to "
                       "learn directly, only the rule's ladder showed a gain, and only when it reached the target.",
                       CALLOUT))
    s += bullets([
        "<b>Why no gain on Medium:</b> it is learnable directly and skill is level-specific, so a curriculum "
        "only <i>divides</i> practice.",
        f"<b>Very Hard:</b> the gain is suggestive (p = {VH['rule_p']}, {VH['n']} seeds) and needs the target reached.",
        "<b>The learned teacher</b> followed its band reward, not progress.",
    ])
    s.append(Paragraph("<b>Report:</b> all experiments are complete; the paper adds full details. <b>Future work:</b> more "
                       "Very Hard seeds; a teacher rewarded for staying on the target.",
                       BODY))
    s += section("6. References")
    for ref in [
        "[1] Mnih et al., Human-level control through deep RL, Nature 2015.",
        "[2] Hunicke, The case for dynamic difficulty adjustment in games, ACE 2005.",
        "[3] Bengio et al., Curriculum learning, ICML 2009.",
        "[4] Matiisen et al., Teacher-student curriculum learning, arXiv 2017.",
        "[5] Biemer & Kearney, DDA via MDP-guided level generation, AIIDE 2023.",
        "[6] Dennis et al., Unsupervised environment design, arXiv 2020.",
        "[7] van Hasselt et al., Deep RL with double Q-learning, AAAI 2016.",
    ]:
        s.append(Paragraph(ref, SMALL))
    s.append(Spacer(1, 12))
    s.append(Paragraph("<b>Acknowledgements.</b> Study, system and experiments designed by Kishan Yerneni. Claude "
                       "(Anthropic), an AI assistant, ran the experiments.", SMALL))
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("docs/poster/poster.pdf"))
    ap.add_argument("--preview", type=Path, default=None, help="also render a PNG preview (needs pymupdf)")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    top = H - TITLE_H - 0.55 * inch
    frames = [Frame(MARGIN + i * (COL_W + GUTTER), MARGIN + FOOTER_H, COL_W, top - MARGIN - FOOTER_H, id=f"c{i}", leftPadding=0,
                    rightPadding=0, topPadding=0, bottomPadding=0) for i in range(NCOLS)]
    doc = BaseDocTemplate(str(args.out), pagesize=(W, H), leftMargin=MARGIN, rightMargin=MARGIN,
                          topMargin=MARGIN, bottomMargin=MARGIN, title="Learned difficulty controller poster",
                          author="Kishan Yerneni")
    doc.addPageTemplates([PageTemplate(id="poster", frames=frames, onPage=title_bar)])
    doc.build(content())
    import pymupdf

    pdf = pymupdf.open(args.out)
    print(f"wrote {args.out}: {pdf.page_count} page(s)")
    if pdf.page_count != 1:
        print("WARNING: content overflowed onto extra pages; shorten a column")
    if args.preview:
        pdf[0].get_pixmap(dpi=40).save(args.preview)
        print(f"preview: {args.preview}")


if __name__ == "__main__":
    main()
