"""Synthetic pilot corpus generator (G1): rendered ground truth by construction.

Page kinds (slice field):
  text_en / text_zh      single-column paragraphs (PIL)
  dense                  small font, tight leading (PIL)
  multicol               two-column layout (PIL)
  zh_layout              ZH text with embedded EN terms (PIL)
  formula                LaTeX-rendered pages (pdflatex -> pdftoppm), EN prose
  table_plain            ruled/unruled tables, no spans (PIL)
  table_merged           tables with colspan/rowspan (PIL)
  mixed                  PIL text + pasted LaTeX formula strip (PIL+LaTeX)

Every page's label is the exact source used to render it, so tier =
render_verified (receipt per record: generator, seed, renderer). Output:
  OUT/images/<page_id>.png, OUT/gt.jsonl, OUT/sources.json (ledger)

Usage: ./run.sh python3 scripts/gen_synthetic.py --out .project-data/datasets/synthetic-v0
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import io  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont, ImageOps  # noqa: E402

from majorana_ocr.schemas import content_sha256  # noqa: E402

PAGE_W, PAGE_H = 1240, 1754
MARGIN = 110


def _fc_match(pattern: str) -> str:
    out = subprocess.run(
        ["fc-match", "-f", "%{file}", pattern],
        capture_output=True, text=True, timeout=30,
    )
    return out.stdout.strip()


def load_font(pattern: str, size: int) -> ImageFont.FreeTypeFont:
    path = _fc_match(pattern)
    if not path or not Path(path).exists():
        raise RuntimeError(f"font not found for pattern {pattern!r}")
    return ImageFont.truetype(path, size)


FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(pattern: str, size: int) -> ImageFont.FreeTypeFont:
    key = (pattern, size)
    if key not in FONT_CACHE:
        FONT_CACHE[key] = load_font(pattern, size)
    return FONT_CACHE[key]


EN_SENTENCES = [
    "The experimental results confirm the hypothesis under all tested conditions.",
    "Measurements were repeated three times to reduce statistical uncertainty.",
    "Figure 2 summarizes the distribution of the observed values across samples.",
    "The proposed method improves accuracy while reducing computational cost.",
    "Several limitations should be considered before generalizing these findings.",
    "The data were collected from twelve independent sites over two years.",
    "A significant correlation was found between temperature and reaction rate.",
    "The model assumes that all observations are mutually independent.",
    "Results are reported as means with standard deviations in parentheses.",
    "The appendix provides additional details on the calibration procedure.",
    "This observation is consistent with previous reports in the literature.",
    "The instrument was calibrated daily using certified reference materials.",
    "Treatment effects varied considerably between the two study groups.",
    "The samples were stored at minus twenty degrees until analysis.",
    "No adverse events were reported during the intervention period.",
    "The regression coefficients remained stable across alternative specifications.",
    "Participants completed the questionnaire within approximately fifteen minutes.",
    "The protocol was approved by the institutional review board before commencement.",
    "Sensitivity analyses produced conclusions consistent with the primary analysis.",
    "The manuscript was prepared according to the journal's author guidelines.",
    "Interpolation between the two endpoints yields an estimate of the midpoint.",
    "The algorithm terminates when the error falls below the prescribed tolerance.",
    "Randomization was performed using a computer-generated sequence.",
    "The findings highlight the importance of long-term monitoring programs.",
    "Equilibrium is reached when the net flux across the boundary vanishes.",
    "The spectrum exhibits a broad absorption feature near the visible range.",
    "Control samples were processed identically except for the omitted reagent.",
    "The variance of the estimator decreases quadratically with sample size.",
    "Details of the synthesis route are described in the supporting information.",
    "The committee reviewed the annual report during the spring session.",
    "Baseline characteristics were balanced between the randomized arms.",
    "The trajectory converges to a unique fixed point under mild conditions.",
    "Dilution series were prepared in triplicate for each assay run.",
    "The survey covered households in both urban and rural districts.",
    "Posterior distributions were obtained by Markov chain sampling.",
    "The coating remained intact after prolonged exposure to ultraviolet light.",
]

ZH_SENTENCES = [
    "实验结果在所有测试条件下均证实了这一假设的正确性。",
    "为了降低统计不确定性，所有测量均重复进行了三次。",
    "图二总结了不同样本中观测值的分布情况。",
    "所提出的方法在降低计算成本的同时提高了准确率。",
    "在推广这些发现之前，应当考虑若干局限性。",
    "数据收集自十二个独立站点，历时两年时间。",
    "研究发现温度与反应速率之间存在显著相关性。",
    "该模型假设全部观测结果之间相互独立。",
    "结果以均值形式报告，括号内为标准差。",
    "附录提供了校准程序的更多细节说明。",
    "这一观察结果与文献中的既往报告一致。",
    "仪器每日使用认证参考物质进行校准。",
    "两组研究对象之间的处理效应差异明显。",
    "样品在分析前保存在零下二十度的环境中。",
    "干预期间未报告任何不良事件的发生。",
    "回归系数在不同模型设定下保持稳定。",
    "参与者在大约十五分钟内完成了问卷调查。",
    "该方案在开始前已获得机构审查委员会批准。",
    "敏感性分析得出的结论与主要分析一致。",
    "稿件按照期刊作者指南的要求进行准备。",
    "插值方法可由两个端点估计出中点数值。",
    "当误差低于规定容差时算法即终止运行。",
    "随机化过程采用计算机生成的序列完成。",
    "研究结果强调了长期监测计划的重要性。",
    "当边界两侧的净通量为零时达到平衡状态。",
    "光谱在可见光范围附近呈现宽吸收特征。",
    "对照样品除省略试剂外处理方式完全相同。",
    "估计量的方差随样本量增加呈二次下降。",
    "合成路线的细节见于支持信息文档中。",
    "委员会在春季会议上审议了年度报告。",
    "基线特征在随机分组之间保持平衡。",
    "在温和条件下轨迹收敛到唯一不动点。",
    "稀释梯度针对每次检测均制备了三份副本。",
    "调查覆盖了城市与农村地区的家庭住户。",
    "后验分布通过马尔可夫链抽样获得。",
    "涂层在长时间紫外线照射后保持完整。",
]

EN_TITLES = [
    "Annual Report on Field Measurements", "Methods and Materials",
    "Results of the Controlled Study", "Notes on the Calibration Procedure",
    "Survey of Household Energy Use", "Analysis of Sample Distributions",
    "Protocol for the Laboratory Assay", "Review of Monitoring Programs",
]
ZH_TITLES = [
    "野外测量年度报告", "方法与材料", "对照研究结果",
    "校准程序说明", "家庭能源使用调查", "样本分布分析",
    "实验室检测方案", "监测计划综述",
]


def wrap(draw: ImageDraw.ImageDraw, text: str, fnt, max_w: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split(" "):
        trial = f"{cur} {word}".strip()
        if draw.textlength(trial, font=fnt) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def wrap_zh(draw: ImageDraw.ImageDraw, text: str, fnt, max_w: int) -> list[str]:
    lines, cur = [], ""
    for ch in text:
        if draw.textlength(cur + ch, font=fnt) <= max_w or not cur:
            cur += ch
        else:
            lines.append(cur)
            cur = ch
    if cur:
        lines.append(cur)
    return lines


def draw_paragraph(draw, x, y, text, fnt, max_w, leading, lang):
    lines = wrap_zh(draw, text, fnt, max_w) if lang == "zh" else wrap(draw, text, fnt, max_w)
    for line in lines:
        draw.text((x, y), line, font=fnt, fill="black")
        y += leading
    return y


def paragraph(rng: random.Random, lang: str, n_sent: int | None = None) -> str:
    bank = ZH_SENTENCES if lang == "zh" else EN_SENTENCES
    n = n_sent or rng.randint(3, 5)
    return "".join(rng.choice(bank) for _ in range(n)) if lang == "zh" else " ".join(rng.choice(bank) for _ in range(n))


def new_page() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (PAGE_W, PAGE_H), "white")
    return img, ImageDraw.Draw(img)


# ----------------------------------------------------------------------
# LaTeX formula rendering
# ----------------------------------------------------------------------

def latex_formula(rng: random.Random) -> str:
    a, b, c = (rng.randint(2, 19) for _ in range(3))
    x, y, n = rng.choice("xyztuvw"), rng.choice("abcdpqrs"), rng.randint(1, 12)
    templates = [
        rf"\frac{{{a}x^{b} + {c}}}{{x - {a}}} = \sum_{{k=1}}^{{{n}}} \frac{{1}}{{k}}",
        rf"\int_{{{c}}}^{{{a*n}}} {x}^{b} \, d{x} = \frac{{{x}^{{{b+1}}}}}{{{b+1}}} + C",
        rf"\lim_{{{x} \to {c}}} \frac{{\sin({a}{x})}}{{{b}{x}}} = \frac{{{a}}}{{{b}}}",
        rf"\sqrt{{{a}{x} + {b}}} \geq \frac{{{c}{y} - {x}^2}}{{{n}}}",
        rf"\alpha_{a} + \beta_{b} = \gamma_{c}, \quad \theta \in [0, 2\pi)",
        rf"\begin{{pmatrix}} {a} & {b} \\ {c} & {n} \end{{pmatrix}} \begin{{pmatrix}} {x} \\ {y} \end{{pmatrix}}",
        rf"\prod_{{i=1}}^{{{n}}} \left(1 + \frac{{{a}}}{{i}}\right) \approx e^{{{b}}}",
        rf"\frac{{d}}{{d{x}}} \ln\left|{x}^2 + {c}\right| = \frac{{2{x}}}{{{x}^2 + {c}}}",
        rf"\sum_{{k=0}}^\infty \frac{{{x}^k}}{{k!}} = e^{x}, \quad \sum_{{k=1}}^{{{n}}} k = \frac{{{n}({n}+1)}}{{2}}",
        rf"\left\| {a}x + {b}y \right\|_{2} \leq \sqrt{{{c}}}",
        rf"\begin{{aligned}} F({x}) &= \int {a}t^{b} \, dt \\ &= \frac{{{a}}}{{{b+1}}}{x}^{{{b+1}}} + C \end{{aligned}}",
        rf"\binom{{{a+n}}}{{{n}}} = \frac{{({a+n})!}}{{{n}!{a}!}}",
        rf"\arg\max_{{\theta}} \sum_{{i=1}}^{{{n}}} \log p({y}_i \mid \theta)",
        rf"\mathbb{{E}}\left[{x}^{2}\right] = \sigma^2 + \mu^2 = {c}",
        rf"\partial_{x} \phi = \nabla \cdot \mathbf{{v}}, \quad \nabla^2 \psi = {a}{x}",
        rf"\overline{{{x}_{a}{x}_{b}}} \sim \mathcal{{N}}\left(0, \frac{{{c}}}{{{n}}}\right)",
        rf"\det \begin{{vmatrix}} {a} & {b} \\ {c} & {n} \end{{vmatrix}} = {a*n}-{b*c}",
        rf"\oint_{{\partial D}} \mathbf{{F}} \cdot d\mathbf{{r}} = \iint_D (\nabla \times \mathbf{{F}}) \cdot \hat{{\mathbf{{n}}}} \, dA",
        rf"\hat{{y}} = {a} + {b}{x} + {c}{x}^2 + \varepsilon, \quad \varepsilon \sim {x}_{0}(0,1)",
        rf"\Gamma({n}+\tfrac{{1}}{{2}}) = \frac{{(2{n})! \sqrt{{\pi}}}}{{4^{n} n!}}",
        rf"\forall \epsilon > 0 \; \exists \delta > 0 : |{x} - {c}| < \delta \Rightarrow |f({x}) - {a}| < \epsilon",
        rf"\underbrace{{{a} + {b} + \cdots + {c}}}_{{{n}\ \text{{terms}}}}",
        rf"\tan\left(\frac{{\pi}}{4}\right) = 1, \quad \sin^2\theta + \cos^2\theta = 1",
        rf"\mathbf{{A}}^{-1} = \frac{{1}}{{{a*n}-{b*c}}} \begin{{pmatrix}} {n} & -{b} \\ -{c} & {a} \end{{pmatrix}}",
    ]
    return rng.choice(templates)


def latex_formula_hard(rng: random.Random) -> str:
    """Structural hard cases: environments and multi-line constructs where
    both pilot teachers failed systematically (pmatrix, aligned, cases)."""
    a, b, c = (rng.randint(2, 19) for _ in range(3))
    x, y, n = rng.choice("xyztuvw"), rng.choice("abcdpqrs"), rng.randint(2, 12)
    templates = [
        rf"f({x}) = \begin{{cases}} {a}{x}^2, & {x} \geq 0 \\ {b}{x} + {c}, & {x} < 0 \end{{cases}}",
        rf"\begin{{array}}{{cc}} {a}x + {b}y & = {c*n} \\ {c}x - {y} & = {n} \end{{array}}",
        rf"\begin{{pmatrix}} {a} & {b} & {c} \\ {n} & {a} & {b} \\ {c} & {n} & {a} \end{{pmatrix}}",
        rf"\begin{{bmatrix}} {a} & {b} \\ {c} & {n} \end{{bmatrix}} \vec{{v}} = \begin{{pmatrix}} {x} \\ {y} \end{{pmatrix}}",
        rf"\begin{{vmatrix}} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{{vmatrix}} = 1",
        rf"\underset{{{x} \to \infty}}{{\lim}} \frac{{\ln {x}}}{{{x}}} = 0, \quad \overset{{n \to \infty}}{{\sum_{{k=1}}^n}} \frac{{1}}{{k^2}} < \infty",
        rf"\frac{{\frac{{{a}}}{{{b}}}}}{{\frac{{{c}}}{{{n}}}}} = \frac{{{a*n}}}{{{b*c}}}",
        rf"\binom{{{a+n}}}{{{n}}} + \binom{{{a+n}}}{{{n-1}}} = \binom{{{a+n+1}}}{{{n}}}",
        rf"\begin{{multline*}} {a}{x}^{3} + {b}{x}^{2} + {c}{x} \\ + \int {x} \, d{x} - \sum_{{k=1}}^n k \end{{multline*}}",
        rf"\begin{{aligned}} g({x}) &= {a} \int_{{{c}}}^{x} e^{{t}} \, dt \\ &= {a}(e^{x} - e^{{{c}}}) \\ &\approx {b}x + {n} \end{{aligned}}",
        rf"\sqrt[{n}]{{{a}{x}^{b} + {c}}} \leq {a} + \sqrt{{{x}}}",
        rf"\hat{{\beta}} = ({x}^\top {x})^{{-1}} {x}^\top \mathbf{{y}}, \quad \bar{{y}} = \frac{{1}}{n} \sum_{{i=1}}^n {y}_i",
        rf"\vec{{F}} = m\vec{{a}}, \quad \nabla \times \vec{{E}} = -\frac{{\partial \vec{{B}}}}{{\partial t}}",
        rf"\min_{{0 \leq {x} \leq 1}} \; {a}({x} - {b})^2 + {c}|{x}| \quad \text{{s.t.}} \quad {x} + {y} = {n}",
        rf"\underbrace{{{a} + {b} + \cdots + {c}}}_{{n\ \mathrm{{terms}}}} = \frac{{n({a}+{c})}}{{2}}",
        rf"\oint_C \frac{{dz}}{{z - {a}}} = 2\pi i, \quad \oint_C \frac{{dz}}{{(z-{a})^2}} = 0",
        rf"\mathcal{{L}}\left\{{e^{{{a}t}} \sin({b}t)\right\}} = \frac{{{b}}}{{s^2 - 2{a}s + {a}^2 + {b}^2}}",
        rf"\forall \delta > 0 \; \exists N : n \geq N \Rightarrow |{x}_n - L| < \delta",
    ]
    return rng.choice(templates)


_BARE_DISPLAY_ENVS = ("multline", "multline*", "align", "align*", "gather", "gather*", "equation", "equation*")


def display_wrap(formula: str) -> str:
    """Wrap a formula for display math, unless it is itself a display
    environment (multline/align/... cannot nest inside \\[ \\])."""
    if any(env in formula for env in _BARE_DISPLAY_ENVS):
        return formula
    return f"\\[ {formula} \\]"


def latex_formula_cjk(rng: random.Random) -> str:
    """Formulas containing Chinese text (\\text{...}) — the ZH-CDM weakness
    slice from the G4 v2 gate (ZH CDM 0.9354→0.9123 after v2). Rendered
    inside a CJKutf8/gkai environment (same stack the official CDM scorer
    uses for Chinese formulas)."""
    a, b, c = (rng.randint(2, 19) for _ in range(3))
    x, n = rng.choice("xyzt"), rng.randint(2, 12)
    templates = [
        rf"f({x}) = \begin{{cases}} {a}{x} + {b}, & \text{{当}} {x} \geq 0 \\ {c} - {x}, & \text{{当}} {x} < 0 \end{{cases}}",
        rf"\text{{定义域}}: \quad D = \left[ {a}, {b} \right], \quad \text{{值域}} = \left[ {c}, +\infty \right)",
        rf"\sum_{{k=1}}^{n} k = \frac{{n(n+1)}}{{2}} \quad \text{{其中}} n = {n}",
        rf"\int_{{{c}}}^{{{a}}} {x} \, d{x} = \frac{{{a}^2 - {c}^2}}{{2}} \quad \text{{单位}}: \mathrm{{m}}^2",
        rf"\text{{设}} {x}_1, {x}_2 \text{{为方程的两个根}}, \quad {x}_1 + {x}_2 = {a}, \quad {x}_1 {x}_2 = {b}",
        rf"\begin{{aligned}} \text{{由}} y = {a}{x} + {b} \text{{得}} \\ {x} &= \frac{{y - {b}}}{{{a}}} \end{{aligned}}",
        rf"P({x} \leq {c}) = \Phi\left(\frac{{{c} - \mu}}{{\sigma}}\right) \quad \text{{其中}} \mu = {a}, \sigma = {b}",
        rf"\text{{面积}} S = \pi r^2 = {c}\pi, \quad \text{{当}} r = {a} \text{{时}}",
    ]
    return rng.choice(templates)


def _has_cjk(s: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in s)


def render_latex_page(
    page_id: str, title: str, paras: list[str], formulas: list[str], work_root: Path
) -> Image.Image:
    """Render a full page through pdflatex -> pdftoppm at 200dpi."""
    work = work_root / page_id
    work.mkdir(parents=True, exist_ok=True)
    body = [f"\\section*{{{title}}}"]
    for p in paras:
        body.append(p.replace("%", "\\%"))
        if formulas:
            body.append(display_wrap(formulas.pop(0)))
    while formulas:
        body.append(display_wrap(formulas.pop(0)))
    body_text = "\n\n".join(body)
    needs_cjk = _has_cjk(body_text)
    preamble = (
        "\\documentclass[11pt]{article}\n"
        "\\usepackage[margin=2.2cm]{geometry}\n"
        "\\usepackage{amsmath,amssymb,amsfonts}\n"
        "\\usepackage{CJKutf8}\n"
        "\\pagestyle{empty}\n"
    )
    if needs_cjk:
        tex = preamble + "\\begin{document}\n{\\begin{CJK}{UTF8}{gkai}\n" + body_text + "\n\\end{CJK}}\n\\end{document}\n"
    else:
        tex = preamble + "\\begin{document}\n" + body_text + "\n\\end{document}\n"
    (work / "page.tex").write_text(tex, encoding="utf-8")
    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-output-directory", str(work), str(work / "page.tex")],
        capture_output=True, timeout=120, check=True,
    )
    subprocess.run(
        ["pdftoppm", "-png", "-r", "200", "-singlefile", str(work / "page.pdf"), str(work / "page")],
        capture_output=True, timeout=120, check=True,
    )
    return Image.open(work / "page.png").convert("RGB")


def render_formula_strip(formula: str, work_root: Path, tag: str) -> Image.Image:
    """Render one display formula, cropped tight, for pasting into PIL pages."""
    work = work_root / f"strip-{tag}"
    work.mkdir(parents=True, exist_ok=True)
    wrapped = display_wrap(formula)
    if _has_cjk(formula):
        wrapped = "{\\begin{CJK}{UTF8}{gkai}\n" + wrapped + "\n\\end{CJK}}"
    tex = (
        "\\documentclass[11pt]{article}\n\\usepackage[margin=0.2cm]{geometry}\n"
        "\\usepackage{amsmath,amssymb}\n\\usepackage{CJKutf8}\n\\pagestyle{empty}\n"
        "\\begin{document}\n" + wrapped + "\n\\end{document}\n"
    )
    (work / "s.tex").write_text(tex, encoding="utf-8")
    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-output-directory", str(work), str(work / "s.tex")],
        capture_output=True, timeout=120, check=False,
    )
    if not (work / "s.pdf").exists():
        raise RuntimeError(f"pdflatex produced no pdf for strip {tag}: {formula[:80]}")
    subprocess.run(
        ["pdftoppm", "-png", "-r", "300", "-singlefile", str(work / "s.pdf"), str(work / "s")],
        capture_output=True, timeout=120, check=True,
    )
    img = Image.open(work / "s.png").convert("RGB")
    gray = ImageOps.invert(img.convert("L"))
    bbox = gray.point(lambda v: 255 if v > 20 else 0).getbbox()
    return img.crop(bbox) if bbox else img


# ----------------------------------------------------------------------
# PIL table rendering (GT HTML built from the same grid spec)
# ----------------------------------------------------------------------

EN_CELLS = ["Alpha", "Beta", "Gamma", "Delta", "North", "South", "Control", "Treatment",
            "Before", "After", "Mean", "Total", "Value", "Sample", "Region", "Period"]
ZH_CELLS = ["甲组", "乙组", "丙组", "对照组", "处理组", "处理前", "处理后", "平均值",
            "合计", "样本量", "地区", "时期", "类别", "项目", "结果", "备注"]
ZH_HEAD = ["指标", "第一季度", "第二季度", "第三季度", "第四季度", "年度合计"]
EN_HEAD = ["Metric", "Q1", "Q2", "Q3", "Q4", "Total"]


EN_HEAD_HARD = ["Treatment group", "Baseline mean (SD)", "Week 12 mean", "Change from baseline",
                "95% CI lower", "95% CI upper", "P value", "Responder rate (%)", "Attrition (n)", "Notes"]
EN_CELL_SENTENCES = [
    "significantly higher than control group at week 12", "no adverse events were reported in this cohort",
    "patients withdrew due to relocation abroad", "dose increased after second administration",
    "primary endpoint met in the intention-to-treat population", "secondary outcomes were exploratory only",
]


def gen_table_spec(rng: random.Random, lang: str, merged: bool, hard: bool = False) -> dict:
    ncols = rng.randint(6, 10) if hard else rng.randint(3, 6)
    nrows = rng.randint(4, 8) if hard else rng.randint(3, 6)
    head_bank = ZH_HEAD if lang == "zh" else EN_HEAD
    cell_bank = ZH_CELLS if lang == "zh" else EN_CELLS
    if hard and lang == "en":
        headers = rng.sample(EN_HEAD_HARD, min(ncols, len(EN_HEAD_HARD)))
        while len(headers) < ncols:
            headers.append(rng.choice(EN_HEAD_HARD))
    else:
        headers = [rng.choice(head_bank if i == 0 else cell_bank) for i in range(ncols)]
    rows = []
    for _ in range(nrows):
        row = []
        for _c in range(ncols):
            r = rng.random()
            if hard and r < 0.25:
                row.append(rng.choice(EN_CELL_SENTENCES) if lang == "en" else rng.choice(cell_bank))
            elif hard and r < 0.55:
                row.append(f"${rng.uniform(1, 9999):,.0f}" if rng.random() < 0.4 else f"{rng.uniform(0, 100):.2f}%")
            elif r < 0.45:
                row.append(rng.choice(cell_bank))
            else:
                row.append(f"{rng.uniform(1, 999):.1f}")
        rows.append(row)
    spec = {"headers": headers, "rows": rows, "merged": merged, "lang": lang,
            "header_span": 1, "row_header": False, "span_rows": []}
    if merged:
        spec["header_span"] = rng.randint(2, min(3, ncols))
        spec["row_header"] = rng.random() < 0.5
        if rng.random() < 0.45 and nrows >= 3:
            spec["span_rows"] = [rng.randrange(nrows)]
    return spec


def table_html(spec: dict) -> str:
    parts = ["<table>"]
    headers = spec["headers"]
    span = spec.get("header_span", 1)
    head_cells = []
    i = 0
    while i < len(headers):
        if i == 0 and span > 1:
            head_cells.append(f'<th colspan="{span}">{headers[0]}</th>')
            i = span
        else:
            head_cells.append(f"<th>{headers[i]}</th>")
            i += 1
    parts.append("<tr>" + "".join(head_cells) + "</tr>")
    for ri, row in enumerate(spec["rows"]):
        if ri in spec.get("span_rows", []):
            parts.append(f'<tr><td colspan="{len(headers)}">{row[0]}</td></tr>')
            continue
        cells = []
        for j, val in enumerate(row):
            tag = "th" if (j == 0 and spec.get("row_header")) else "td"
            cells.append(f"<{tag}>{val}</{tag}>")
        parts.append("<tr>" + "".join(cells) + "</tr>")
    parts.append("</table>")
    return "".join(parts)


def draw_table(draw, x, y, spec, fnt, col_w: int, row_h: int, ruled: bool) -> int:
    """Draw the table with wrapped cell text; row heights adapt to content.
    Mirrors table_html() grid semantics (spans drawn wide, data 1-col)."""
    headers, rows = spec["headers"], spec["rows"]
    ncols = len(headers)
    span = spec.get("header_span", 1)
    lang = spec.get("lang", "en")
    leading = int(getattr(fnt, "size", 26)) + 7

    def cell_lines(text, width):
        return wrap_zh(draw, str(text), fnt, width) if lang == "zh" else wrap(draw, str(text), fnt, width)

    def draw_cell(cx, cy, w, text, fill_rect=None):
        lines = cell_lines(text, w - 16)
        h = max(row_h, len(lines) * leading + 10)
        if ruled:
            draw.rectangle([cx, cy, cx + w, cy + h], fill=fill_rect, outline="black")
        elif fill_rect:
            draw.rectangle([cx, cy, cx + w, cy + h], fill=fill_rect)
        for li, line in enumerate(lines):
            draw.text((cx + 8, cy + 6 + li * leading), line, font=fnt, fill="black")
        return h

    # header row (height = tallest wrapped header cell)
    cx, i = x, 0
    header_cells = []
    while i < ncols:
        w = col_w * (span if (i == 0 and span > 1) else 1)
        header_cells.append((cx, w, headers[i]))
        cx += w
        i = span if (i == 0 and span > 1) else i + 1
    hh = max((draw_cell(cx0, y, w0, t0, fill_rect=(225, 225, 225) if ruled else None)
              for cx0, w0, t0 in header_cells), default=row_h)
    y += hh
    for ri, row in enumerate(rows):
        if ri in spec.get("span_rows", []):
            total_w = col_w * ncols
            y += draw_cell(x, y, total_w, row[0])
            continue
        rh = 0
        cx = x
        for j, val in enumerate(row):
            rh = max(rh, draw_cell(cx, y, col_w, val))
            cx += col_w
        y += rh
    return y


# ----------------------------------------------------------------------
# Page builders
# ----------------------------------------------------------------------

def build_text_page(rng, lang, columns=1, dense=False):
    img, draw = new_page()
    size = 20 if dense else 29
    leading = 34 if dense else 46
    pat = "Noto Serif CJK SC" if lang == "zh" else "DejaVu Serif"
    fnt = font(pat, size)
    title_fnt = font(pat, 38 if not dense else 30)
    title = rng.choice(ZH_TITLES if lang == "zh" else EN_TITLES)
    draw.text((MARGIN, MARGIN), title, font=title_fnt, fill="black")
    y = MARGIN + 80
    blocks = [f"# {title}"]
    paras = [paragraph(rng, lang) for _ in range(4 if dense else 3)]
    if columns == 1:
        for p in paras:
            y = draw_paragraph(draw, MARGIN, y, p, fnt, PAGE_W - 2 * MARGIN, leading, lang)
            y += 22
            blocks.append(p)
    else:
        col_w = (PAGE_W - 2 * MARGIN - 40) // 2
        for ci in range(2):
            cy = y
            for p in paras[ci * 2:(ci + 1) * 2]:
                cy = draw_paragraph(draw, MARGIN + ci * (col_w + 40), cy, p, fnt, col_w, leading, lang)
                cy += 22
        blocks.extend(paras)
    return img, "\n\n".join(blocks), [], []


def build_table_page(rng, lang, merged, hard: bool = False):
    img, draw = new_page()
    pat = "Noto Serif CJK SC" if lang == "zh" else "DejaVu Serif"
    fnt = font(pat, 23 if hard else 26)
    title = rng.choice(ZH_TITLES if lang == "zh" else EN_TITLES)
    draw.text((MARGIN, MARGIN), title, font=font(pat, 36), fill="black")
    y = MARGIN + 90
    intro = paragraph(rng, lang, 2)
    y = draw_paragraph(draw, MARGIN, y, intro, fnt, PAGE_W - 2 * MARGIN, 42, lang) + 30
    spec = gen_table_spec(rng, lang, merged, hard=hard)
    col_w = (PAGE_W - 2 * MARGIN) // len(spec["headers"])
    html = table_html(spec)
    y = draw_table(draw, MARGIN, y, spec, fnt, col_w, 52, ruled=rng.random() < 0.8) + 30
    outro = paragraph(rng, lang, 2)
    draw_paragraph(draw, MARGIN, y, outro, fnt, PAGE_W - 2 * MARGIN, 42, lang)
    md = f"# {title}\n\n{intro}\n\n{html}\n\n{outro}"
    return img, md, [], [html]


def build_mixed_page(rng, lang, work_root, tag, n_formulas: int = 1):
    img, draw = new_page()
    pat = "Noto Serif CJK SC" if lang == "zh" else "DejaVu Serif"
    fnt = font(pat, 28)
    title = rng.choice(ZH_TITLES if lang == "zh" else EN_TITLES)
    draw.text((MARGIN, MARGIN), title, font=font(pat, 36), fill="black")
    y = MARGIN + 90
    p1 = paragraph(rng, lang, 3)
    y = draw_paragraph(draw, MARGIN, y, p1, fnt, PAGE_W - 2 * MARGIN, 44, lang) + 26
    formulas = []
    md_parts = [f"# {title}", p1]
    for fi in range(n_formulas):
        if lang == "zh" and rng.random() < 0.55:
            formula = latex_formula_cjk(rng)
        elif rng.random() < 0.5:
            formula = latex_formula_hard(rng)
        else:
            formula = latex_formula(rng)
        strip = render_formula_strip(formula, work_root, f"{tag}-{fi}")
        max_w = PAGE_W - 2 * MARGIN
        if strip.width > max_w:
            strip = strip.resize((max_w, int(strip.height * max_w / strip.width)))
        img.paste(strip, (MARGIN, y))
        y += strip.height + 30
        formulas.append(formula)
        md_parts.append(f"$$ {formula} $$")
    p2 = paragraph(rng, lang, 2)
    draw_paragraph(draw, MARGIN, y, p2, fnt, PAGE_W - 2 * MARGIN, 44, lang)
    md_parts.append(p2)
    return img, "\n\n".join(md_parts), formulas, []


def make_chart_image(rng: random.Random, lang: str) -> tuple[Image.Image, str]:
    """Matplotlib bar/line/scatter chart -> PIL image + category."""
    kind = rng.choice(["bar", "line", "scatter"])
    fig, ax = plt.subplots(figsize=(6.4, 3.9), dpi=200)
    labels = ["A", "B", "C", "D", "E"] if lang == "en" else ["甲", "乙", "丙", "丁", "戊"]
    vals = [rng.uniform(1, 10) for _ in range(5)]
    if kind == "bar":
        ax.bar(labels, vals)
    elif kind == "line":
        ax.plot(labels, vals, marker="o")
    else:
        ax.scatter(range(5), vals, s=70)
    ax.set_title("Figure 1" if lang == "en" else "图 1")
    ax.set_xlabel("Group" if lang == "en" else "组别")
    ax.set_ylabel("Value" if lang == "en" else "数值")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB").copy(), "chart"


def make_art_image(rng: random.Random) -> Image.Image:
    """Abstract shapes image (category=image figure)."""
    img = Image.new("RGB", (900, 540), (238, 240, 244))
    d = ImageDraw.Draw(img)
    for _ in range(26):
        x0, y0 = rng.randint(0, 800), rng.randint(0, 440)
        w, h = rng.randint(40, 220), rng.randint(30, 160)
        color = tuple(rng.randint(90, 215) for _ in range(3))
        if rng.random() < 0.5:
            d.rectangle([x0, y0, x0 + w, y0 + h], fill=color, outline=(60, 60, 60))
        else:
            d.ellipse([x0, y0, x0 + w, y0 + h], fill=color, outline=(60, 60, 60))
    return img


def build_figure_page(rng, lang):
    """Text page with an embedded chart/image at a KNOWN box (G2 supervision).

    GT markdown carries the figure as an img-tag with [0,1000) box; extra
    carries figures[] for structured-task records (assembler uses both).
    """
    img, draw = new_page()
    pat = "Noto Serif CJK SC" if lang == "zh" else "DejaVu Serif"
    fnt = font(pat, 28)
    title = rng.choice(ZH_TITLES if lang == "zh" else EN_TITLES)
    draw.text((MARGIN, MARGIN), title, font=font(pat, 36), fill="black")
    y = MARGIN + 90
    p1 = paragraph(rng, lang, 3)
    y = draw_paragraph(draw, MARGIN, y, p1, fnt, PAGE_W - 2 * MARGIN, 44, lang) + 24
    if rng.random() < 0.7:
        fig_img, category = make_chart_image(rng, lang)
    else:
        fig_img, category = make_art_image(rng), "image"
    max_w = PAGE_W - 2 * MARGIN
    if fig_img.width > max_w:
        fig_img = fig_img.resize((max_w, int(fig_img.height * max_w / fig_img.width)))
    fx, fy = MARGIN, y
    img.paste(fig_img, (fx, fy))
    fw, fh = fig_img.size
    y = fy + fh + 16
    caption = (f"Figure 1: summary of measured values by group." if lang == "en"
               else "图 1：各组测量值汇总。")
    y = draw_paragraph(draw, MARGIN, y, caption, fnt, PAGE_W - 2 * MARGIN, 44, lang) + 24
    p2 = paragraph(rng, lang, 2)
    draw_paragraph(draw, MARGIN, y, p2, fnt, PAGE_W - 2 * MARGIN, 44, lang)
    bbox = [round(fx / PAGE_W * 1000), round(fy / PAGE_H * 1000),
            round((fx + fw) / PAGE_W * 1000), round((fy + fh) / PAGE_H * 1000)]
    img_tag = f'<img src="images/bbox_{bbox[0]}_{bbox[1]}_{bbox[2]}_{bbox[3]}.jpg" />'
    md = f"# {title}\n\n{p1}\n\n{img_tag}\n\n{caption}\n\n{p2}"
    extra = {"figures": [{"bbox": bbox, "category": category, "caption": caption}]}
    return img, md, [], [], extra


def build_dense_full_page(rng, lang, work_root, tag):
    """Dense composite: paras + formula strip + table + para on one page."""
    img, draw = new_page()
    pat = "Noto Serif CJK SC" if lang == "zh" else "DejaVu Serif"
    fnt = font(pat, 25)
    title = rng.choice(ZH_TITLES if lang == "zh" else EN_TITLES)
    draw.text((MARGIN, MARGIN), title, font=font(pat, 34), fill="black")
    y = MARGIN + 76
    p1 = paragraph(rng, lang, 3)
    y = draw_paragraph(draw, MARGIN, y, p1, fnt, PAGE_W - 2 * MARGIN, 40, lang) + 18
    formula = latex_formula_hard(rng) if rng.random() < 0.6 else latex_formula(rng)
    strip = render_formula_strip(formula, work_root, f"df-{tag}")
    max_w = PAGE_W - 2 * MARGIN
    if strip.width > max_w:
        strip = strip.resize((max_w, int(strip.height * max_w / strip.width)))
    img.paste(strip, (MARGIN, y))
    y += strip.height + 18
    spec = gen_table_spec(rng, lang, merged=rng.random() < 0.5)
    col_w = (PAGE_W - 2 * MARGIN) // len(spec["headers"])
    html = table_html(spec)
    y = draw_table(draw, MARGIN, y, spec, font(pat, 23), col_w, 44, ruled=True) + 18
    p2 = paragraph(rng, lang, 2)
    draw_paragraph(draw, MARGIN, y, p2, fnt, PAGE_W - 2 * MARGIN, 40, lang)
    md = f"# {title}\n\n{p1}\n\n$$ {formula} $$\n\n{html}\n\n{p2}"
    return img, md, [formula], [html]


def build_formula_task(task):
    """(page_id, seed, work_root, lang) -> result; runs pdflatex in a worker."""
    page_id, seed, work_root, lang = task
    rng = random.Random(seed)
    if lang == "zh":
        title = rng.choice(ZH_TITLES)
        paras = [paragraph(rng, "zh", 2) for _ in range(2)]
        n_formulas = rng.randint(2, 3)
        pick = lambda: latex_formula_cjk(rng) if rng.random() < 0.55 else (
            latex_formula_hard(rng) if rng.random() < 0.6 else latex_formula(rng))
        formulas = [pick() for _ in range(n_formulas)]
        img = render_latex_page(page_id, title, list(paras), list(formulas), work_root)
        md_parts = [f"# {title}", paras[0]]
        for i, f in enumerate(formulas):
            md_parts.append(f"$$ {f} $$")
            if i + 1 < len(paras):
                md_parts.append(paras[i + 1])
        return page_id, img, "\n\n".join(md_parts), formulas
    title = rng.choice(EN_TITLES)
    paras = [paragraph(rng, "en", 2) for _ in range(2)]
    n_formulas = rng.randint(2, 3)
    pick = lambda: latex_formula_hard(rng) if rng.random() < 0.6 else latex_formula(rng)
    formulas = [pick() for _ in range(n_formulas)]
    img = render_latex_page(page_id, title, list(paras), list(formulas), work_root)
    md_parts = [f"# {title}", paras[0]]
    for i, f in enumerate(formulas):
        md_parts.append(f"$$ {f} $$")
        if i + 1 < len(paras):
            md_parts.append(paras[i + 1])
    return page_id, img, "\n\n".join(md_parts), formulas


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--profile", choices=["pilot", "v1", "v3"], default="pilot")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    work_root = ROOT / ".project-data" / "tmp" / "gen-latex"
    work_root.mkdir(parents=True, exist_ok=True)

    plan: list[tuple[str, str, str]] = []  # (slice, lang, builder-key)
    if args.profile == "v3":
        # Targeted at G4-v2 gate weaknesses: EN tables, ZH formulas.
        plan += [("table_hard", "en", "table_hard")] * 1000
        plan += [("table_hard", "zh", "table_hard")] * 400
        plan += [("formula_zh", "zh", "formula_zh")] * 800
        plan += [("mixed_zhf", "zh", "mixed_zhf")] * 400
        plan += [("formula", "en", "formula")] * 600
        plan += [("dense_full", "en", "dense_full")] * 150 + [("dense_full", "zh", "dense_full")] * 100
        plan += [("figure", "en", "figure")] * 100 + [("figure", "zh", "figure")] * 100
    elif args.profile == "v1":
        plan += [("text_en", "en", "text")] * 100
        plan += [("text_zh", "zh", "text")] * 100
        plan += [("dense", "en", "dense")] * 75 + [("dense", "zh", "dense")] * 75
        plan += [("multicol", "en", "multicol")] * 100
        plan += [("zh_layout", "zh", "text")] * 100
        plan += [("formula", "en", "formula")] * 2200
        plan += [("table_plain", "en", "table")] * 150 + [("table_plain", "zh", "table")] * 150
        plan += [("table_merged", "en", "merged")] * 350 + [("table_merged", "zh", "merged")] * 350
        plan += [("mixed", "en", "mixed")] * 250 + [("mixed", "zh", "mixed")] * 250
        plan += [("figure", "en", "figure")] * 350 + [("figure", "zh", "figure")] * 250
        plan += [("dense_full", "en", "dense_full")] * 200 + [("dense_full", "zh", "dense_full")] * 100
    else:
        plan += [("text_en", "en", "text")] * 40
        plan += [("text_zh", "zh", "text")] * 40
        plan += [("dense", "en", "dense")] * 15 + [("dense", "zh", "dense")] * 15
        plan += [("multicol", "en", "multicol")] * 25
        plan += [("zh_layout", "zh", "text")] * 25
        plan += [("formula", "en", "formula")] * 400
        plan += [("table_plain", "en", "table")] * 25 + [("table_plain", "zh", "table")] * 25
        plan += [("table_merged", "en", "merged")] * 25 + [("table_merged", "zh", "merged")] * 25
        plan += [("mixed", "en", "mixed")] * 25 + [("mixed", "zh", "mixed")] * 25

    records: list[dict] = []

    def emit(page_id, img, md, formulas, tables, slice_name, lang, extra=None):
        rel = f"images/{page_id}.png"
        img.save(out / rel)
        rec = {
            "page_id": page_id,
            "image_path": rel,
            "image_sha256": content_sha256((out / rel).read_bytes()),
            "lang": lang,
            "slice": slice_name,
            "markdown": md,
            "formulas": formulas,
            "tables": tables,
            "tier": "render_verified",
            "source": f"synthetic:{slice_name}",
            "seed": args.seed,
        }
        if extra:
            rec.update(extra)
        records.append(rec)

    formula_tasks = []
    n_failed = 0
    for i, (slice_name, lang, kind) in enumerate(plan):
        page_id = f"syn-{slice_name}-{i:04d}"
        rng = random.Random(args.seed + i)
        try:
            if kind == "formula":
                formula_tasks.append((page_id, args.seed + i, work_root, "en"))
            elif kind == "formula_zh":
                formula_tasks.append((page_id, args.seed + i, work_root, "zh"))
            elif kind == "table_hard":
                img, md, formulas, tables = build_table_page(
                    rng, lang, merged=rng.random() < 0.6, hard=True)
                emit(page_id, img, md, formulas, tables, slice_name, lang)
            elif kind == "mixed_zhf":
                img, md, formulas, tables = build_mixed_page(
                    rng, "zh", work_root, f"{i:04d}", n_formulas=2)
                emit(page_id, img, md, formulas, tables, slice_name, lang)
            elif kind == "mixed":
                img, md, formulas, tables = build_mixed_page(rng, lang, work_root, f"{i:04d}")
                emit(page_id, img, md, formulas, tables, slice_name, lang)
            elif kind == "figure":
                img, md, formulas, tables, extra = build_figure_page(rng, lang)
                emit(page_id, img, md, formulas, tables, slice_name, lang, extra=extra)
            elif kind == "dense_full":
                img, md, formulas, tables = build_dense_full_page(rng, lang, work_root, f"{i:04d}")
                emit(page_id, img, md, formulas, tables, slice_name, lang)
            elif kind == "table":
                img, md, formulas, tables = build_table_page(rng, lang, merged=False)
                emit(page_id, img, md, formulas, tables, slice_name, lang)
            elif kind == "merged":
                img, md, formulas, tables = build_table_page(rng, lang, merged=True)
                emit(page_id, img, md, formulas, tables, slice_name, lang)
            elif kind == "dense":
                img, md, formulas, tables = build_text_page(rng, lang, dense=True)
                emit(page_id, img, md, formulas, tables, slice_name, lang)
            elif kind == "multicol":
                img, md, formulas, tables = build_text_page(rng, lang, columns=2)
                emit(page_id, img, md, formulas, tables, slice_name, lang)
            else:
                img, md, formulas, tables = build_text_page(rng, lang)
                emit(page_id, img, md, formulas, tables, slice_name, lang)
        except Exception as e:
            n_failed += 1
            print(f"SKIP {page_id} ({kind}): {type(e).__name__}: {e}", flush=True)
        if (i + 1) % 500 == 0:
            print(f"pil pages: {i + 1}/{len(plan)} failed={n_failed}", flush=True)

    print(f"rendering {len(formula_tasks)} latex pages with {args.workers} workers...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(build_formula_task, t): (t[0], t[3]) for t in formula_tasks}
        done_count = 0
        for fut in concurrent.futures.as_completed(futures):
            done_count += 1
            try:
                page_id, img, md, formulas = fut.result()
                emit(page_id, img, md, formulas, [], futures[fut][0].split("-")[1], futures[fut][1])
            except Exception as e:
                n_failed += 1
                print(f"SKIP {futures[fut]} (formula): {type(e).__name__}: {e}", flush=True)
            if done_count % 500 == 0:
                print(f"latex pages: {done_count}/{len(formula_tasks)} failed={n_failed}", flush=True)
    print(f"generation done with {n_failed} skipped pages", flush=True)

    records.sort(key=lambda r: r["page_id"])
    with open(out / "gt.jsonl", "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    ledger = {
        "source_id": f"synthetic-{args.profile}",
        "kind": "synthetic_render",
        "license": "generated-in-project (template text by project)",
        "profile": args.profile,
        "seed": args.seed,
        "n_pages": len(records),
        "n_formulas": sum(len(r["formulas"]) for r in records),
        "n_tables": sum(len(r["tables"]) for r in records),
        "slices": {},
    }
    for rec in records:
        ledger["slices"][rec["slice"]] = ledger["slices"].get(rec["slice"], 0) + 1
    (out / "sources.json").write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(ledger, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
