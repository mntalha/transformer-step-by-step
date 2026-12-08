"""Pictures and step-by-step pages for TinyTransformer, rendered as self-contained HTML.

Three pages: one forward pass (`steps_html`), training (`training_html`) and inference with a KV cache
(`inference_html`). No JavaScript: every step is a hidden radio button. The Back/Next buttons and the boxes in the
drawings are <label>s that check one of them, and CSS shows the matching step. The output renders the same in VS Code
and Jupyter notebooks and in a saved .html file. `python transformer_explorer.py "the dog says"` writes all three.
"""

from __future__ import annotations

import copy
import html
import re
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tiny_transformer import (
    EXAMPLES, VOCAB, BlockTrace, ForwardTrace, HeadTrace, TinyTransformer, backward, causal_mask, encode,
    next_token_loss, softmax, train,
)

HEAD_COLORS = ("#bc4c00", "#bf3989", "#1a7f37", "#0969da")
SMALL = (30, 19)
HIDDEN_FILL = "#e1e4e8"
FOCUS = "#e3a008"
_WHITE = np.array([255.0, 255.0, 255.0])
_RED = np.array([178.0, 24.0, 43.0])
_BLUE = np.array([33.0, 102.0, 172.0])
_DARK_BLUE = np.array([8.0, 48.0, 107.0])
_MONO = "ui-monospace,Consolas,monospace"
_SANS = "Segoe UI,Helvetica,Arial,sans-serif"

esc = html.escape

CSS = """<style>
.tx{font:13px/1.5 -apple-system,"Segoe UI",Helvetica,Arial,sans-serif;color:#1f2328;background:#fff;
 border:1px solid #d0d7de;border-radius:10px;padding:12px 16px;max-width:1240px;box-sizing:border-box;overflow-x:auto}
.tx *{box-sizing:border-box}
.tx h2{font-size:18px;margin:0 0 2px;color:#1f2328;border:0;padding:0}
.tx h3{font-size:16px;margin:6px 0 2px;color:#1f2328;border:0;padding:0}
.tx h4{font-size:13.5px;margin:14px 0 4px;color:#1f2328}
.tx p,.tx ul,.tx ol{margin:4px 0 8px;max-width:900px}
.tx li{margin:2px 0}
.tx .lead{color:#57606a;margin:0 0 6px}
.tx code{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12px;background:#f6f8fa;
 border-radius:4px;padding:0 4px;color:#1f2328}
.tx .note{background:#fff8c5;border:1px solid #d4a72c;border-radius:6px;padding:6px 10px;margin:8px 0;max-width:900px}
.tx .py{color:#57606a;font-size:12px;margin:8px 0 0}
.tx .hint{color:#57606a;font-size:12px}
.tx .iot{font-family:ui-monospace,Consolas,monospace;font-size:12px;background:#ddf4ff;color:#0550ae;
 border-radius:6px;padding:1px 7px}
.tx .flow{display:flex;flex-wrap:wrap;align-items:center;gap:8px 10px;margin:8px 0}
.tx .group{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:flex-start;border:1px solid #d0d7de;border-radius:8px;
 padding:4px 8px 6px}
.tx figure.m{margin:0;display:flex;flex-direction:column;align-items:flex-start}
.tx figure.m .mt{font-weight:600;font-size:12px;margin-bottom:2px}
.tx figure.m .ms{font-size:11px;color:#57606a;margin-top:1px;max-width:360px}
.tx figure.m .ms b{font-family:ui-monospace,Consolas,monospace;color:#0550ae;font-weight:600;margin-right:3px}
.tx figure.m svg{display:block;max-width:100%;height:auto}
.tx .op{display:flex;flex-direction:column;align-items:center;min-width:30px;max-width:110px;text-align:center}
.tx .op b{font-size:20px;color:#57606a;line-height:1.1;font-weight:400}
.tx .op b.w{font-size:12.5px;font-weight:600;color:#1f2328;line-height:1.25}
.tx .op span{font-size:11px;color:#57606a;line-height:1.2}
.tx .chips{display:flex;flex-wrap:wrap;gap:4px;align-items:center;margin:4px 0}
.tx .chip{font-family:ui-monospace,Consolas,monospace;font-size:12px;border:1px solid #d0d7de;border-radius:6px;
 padding:1px 7px;background:#f6f8fa;white-space:nowrap}
.tx .chip small{color:#57606a;font-size:10px;margin-right:5px}
.tx .chip.on{background:#fff1e5;border-color:#fb8f44;font-weight:600}
.tx .bars{display:grid;grid-template-columns:max-content 220px max-content;gap:3px 10px;align-items:center;
 font-size:12px;margin:6px 0}
.tx .bars .bar{height:11px;background:#eaeef2;border-radius:3px;overflow:hidden}
.tx .bars .bar i{display:block;height:100%;background:#8c959f}
.tx .bars .on{font-weight:700}
.tx .bars .bar.on i{background:#1a7f37}
.tx .compare{display:flex;flex-wrap:wrap;gap:8px 36px}
.tx table.t{border-collapse:collapse;font-size:12px;margin:6px 0}
.tx table.t tr,.tx table.mix tr{background:transparent}
.tx table.t th{background:#f6f8fa;text-align:left;font-weight:600}
.tx table.t th,.tx table.t td{border:1px solid #d8dee4;padding:3px 8px;vertical-align:middle;text-align:left}
.tx table.mix{border-collapse:collapse;margin:6px 0}
.tx table.mix td{padding:2px 6px;vertical-align:middle;font-size:12px;border:0;text-align:left}
.tx table.mix td.r{text-align:right;font-family:ui-monospace,Consolas,monospace;font-weight:600}
.tx table.mix tr.dim{opacity:.5}
.tx table.mix tr.sum td{border-top:2px solid #1f2328;padding-top:5px}
.tx .calc{font-family:ui-monospace,Consolas,monospace;font-size:12px;background:#f6f8fa;border:1px solid #d8dee4;
 border-radius:6px;padding:6px 10px;margin:6px 0;line-height:1.7;max-width:980px;overflow-x:auto;white-space:nowrap}
.tx .calc .hint{font-family:-apple-system,"Segoe UI",Helvetica,Arial,sans-serif}
.tx .par{display:flex;flex-direction:column;align-items:center;gap:4px;margin:8px 0;max-width:900px}
.tx .par .lanes{display:flex;gap:18px;align-items:flex-start;justify-content:center;flex-wrap:wrap}
.tx .par .lane{border:1px solid var(--hc);border-top-width:5px;border-radius:8px;padding:4px 10px 8px;
 display:flex;flex-direction:column;align-items:center;gap:2px;background:#fff}
.tx .par .lt{font-weight:700;color:var(--hc)}
.tx .par .arrow{color:#57606a;font-size:12px;text-align:center}
.tx .legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:11.5px;color:#57606a;margin:4px 0 8px;align-items:center}
.tx .sw{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:-2px;margin-right:4px;
 border:1px solid #d0d7de}
.tx .stepper>input{display:none}
.tx .prog{display:flex;flex-wrap:wrap;align-items:flex-end;gap:4px 12px;margin:6px 0 2px}
.tx .pg{display:flex;flex-direction:column;gap:1px}
.tx .pg small{font-size:10px;color:#57606a;padding-left:2px}
.tx .pg>span{display:flex;gap:2px}
.tx label.ps{min-width:21px;height:21px;border-radius:11px;border:1px solid #d0d7de;background:#fff;color:#57606a;
 font-size:10.5px;line-height:19px;text-align:center;cursor:pointer;padding:0 5px}
.tx label.ps:hover{box-shadow:0 0 0 2px #54aeff}
.tx .arch{display:flex;flex-wrap:wrap;gap:10px;align-items:flex-start;margin:8px 0 4px}
.tx .az{width:196px;border:1px solid #d0d7de;border-radius:10px;padding:6px 7px 8px;background:#fafbfc}
.tx .az.wide{width:244px}
.tx .az h5{margin:0;font-size:12.5px;display:flex;align-items:center;gap:6px;color:#1f2328}
.tx .az .sub{font-size:10.5px;color:#57606a;margin:1px 0 5px;line-height:1.25}
.tx i.zl{font-style:normal;display:inline-block;min-width:17px;height:17px;border-radius:4px;background:#1f2328;
 color:#fff;font-size:10.5px;font-weight:700;text-align:center;line-height:17px}
.tx label.ab{display:flex;justify-content:space-between;align-items:center;gap:4px;border:1px solid #d0d7de;
 border-radius:6px;padding:2px 6px;font-size:11px;background:#fff;cursor:pointer;line-height:1.3;color:#1f2328;
 min-height:22px}
.tx label.ab:hover{box-shadow:0 0 0 2px #54aeff}
.tx label.ab .ak{font-size:9.5px;color:#8c959f;white-space:nowrap}
.tx label.ab i.zl{min-width:14px;height:14px;line-height:14px;font-size:9.5px;margin-left:4px}
.tx label.ab.blk{border:2px dashed #8250df}
.tx label.ab.mini{justify-content:center;padding:2px 0;font-weight:700}
.tx .dn{text-align:center;color:#8c959f;font-size:10px;line-height:13px;height:13px;white-space:nowrap}
.tx .pill{text-align:center;font-size:10.5px;color:#57606a;line-height:1.25}
.tx .bgrid{display:grid;grid-template-columns:minmax(0,1fr) 18px}
.tx .bgrid>*{grid-column:1}
.tx .bgrid>.rail{grid-column:2;border:2px solid #afb8c1;border-left:0;border-radius:0 8px 8px 0;position:relative}
.tx .bgrid>.rail::after{content:"";position:absolute;left:-8px;bottom:-6px;border:5px solid transparent;
 border-right-color:#afb8c1}
.tx .lanes3{display:flex;gap:6px}
.tx .hl{flex:1;min-width:0;border:1px solid var(--hc);border-top-width:4px;border-radius:7px;padding:2px 4px 4px;
 background:#fff}
.tx .hl .hlt{font-size:10.5px;font-weight:700;color:var(--hc);text-align:center}
.tx .hgrid{display:grid;grid-template-columns:1fr 1fr 22px;column-gap:3px}
.tx .hgrid>.span2{grid-column:1 / 3}
.tx .hgrid>.span3{grid-column:1 / 4}
.tx .hgrid>.vr{grid-column:3;justify-self:center;width:2px;background:#afb8c1;position:relative;margin-bottom:5px}
.tx .hgrid>.vr::after{content:"";position:absolute;left:-4px;bottom:-9px;border:5px solid transparent;
 border-top-color:#afb8c1}
.tx .where{font-size:12px;color:#57606a;margin:0 0 4px}
.tx .where b{color:#0969da}
.tx .fbar{display:flex;align-items:center;gap:6px;flex-wrap:wrap;font-size:12px;color:#57606a;margin:6px 0 8px}
.tx .fbar label{border:1px solid #d0d7de;border-radius:6px;padding:0 8px;cursor:pointer;background:#fff;
 font-family:ui-monospace,Consolas,monospace;color:#1f2328}
.tx .fbar label:hover{box-shadow:0 0 0 2px #54aeff}
.tx .steps>.step{display:none;border:1px solid #d0d7de;border-radius:10px;padding:8px 14px 10px;background:#fff;
 box-shadow:0 1px 4px rgba(31,35,40,.12)}
.tx .nav{display:flex;align-items:center;gap:10px;margin:2px 0 4px}
.tx .nav .at{color:#57606a;font-size:12px;flex:1;text-align:center}
.tx .btn{border:1px solid #d0d7de;border-radius:6px;padding:3px 12px;cursor:pointer;background:#f6f8fa;
 font-weight:600;font-size:12.5px;user-select:none;white-space:nowrap}
.tx .btn:hover{background:#eaeef2}
.tx .btn.next{background:#1f883d;border-color:#1a7f37;color:#fff}
.tx .btn.next:hover{background:#1a7f37}
.tx .btn.off{opacity:.35;cursor:default}
.tx .chg{font-size:12px;color:#57606a;margin:0 0 6px}
.tx svg .fr{display:none}
.tx .fx{display:none}
.tx .lanes2{display:flex;flex-direction:column;gap:6px}
.tx .lane2{border:1px solid var(--hc);border-left-width:5px;border-radius:8px;padding:2px 8px 4px;background:#fff}
.tx .lane2>.lt{font-weight:700;color:var(--hc);font-size:12px}
.tx .lane2 .flow,.tx .lane2 .group{margin:2px 0}
@keyframes txIn{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
.tx .step .flow>*{animation:txIn .45s ease both}
.tx .step .flow>*:nth-child(2){animation-delay:.25s}
.tx .step .flow>*:nth-child(3){animation-delay:.5s}
.tx .step .flow>*:nth-child(4){animation-delay:.75s}
.tx .step .flow>*:nth-child(5){animation-delay:1s}
.tx .step .flow>*:nth-child(n+6){animation-delay:1.25s}
@media (prefers-reduced-motion:reduce){.tx .step *{animation:none!important}}
.tx a{color:#0969da}
.tx .gap{height:4px}
.tx .lp{border:2px dashed #8250df;border-radius:10px;background:#fbf8ff;padding:3px 5px 5px;margin:1px 0}
.tx .lp>.lpt{font-size:10.5px;font-weight:700;color:#8250df;text-align:center;margin-bottom:3px;line-height:1.25}
.tx .az.kvz{width:min-content;min-width:196px}
.tx .kvg{display:grid;gap:3px;align-items:center}
.tx .kvg .kh{font-size:9.5px;color:#57606a;text-align:center;line-height:1.15;white-space:nowrap;overflow:hidden;
 font-family:ui-monospace,Consolas,monospace}
.tx .kvg .kl{font-size:10.5px;color:#57606a;white-space:nowrap;padding-right:3px}
.tx .kvg .kb{grid-column:1 / -1;border-top:1px dashed #d0d7de}
.tx label.kc{height:24px;border:1.5px dashed #c4ccd4;border-radius:5px;background:#fff;color:#afb8c1;font-size:9.5px;
 display:flex;align-items:center;justify-content:center;cursor:pointer;font-family:ui-monospace,Consolas,monospace}
.tx label.kc:hover{box-shadow:0 0 0 2px #54aeff}
.tx .dgrid{display:grid;grid-template-columns:1fr 1fr 1fr;column-gap:3px}
.tx .dgrid>.vr{justify-self:center;width:2px;background:#afb8c1;position:relative;margin-bottom:5px}
.tx .dgrid>.vr::after{content:"";position:absolute;left:-4px;bottom:-9px;border:5px solid transparent;
 border-top-color:#afb8c1}
.tx .tgrid{display:grid;grid-template-columns:minmax(0,1fr) 22px}
.tx .tgrid>*{grid-column:1}
.tx .tgrid>.brail{grid-column:2;justify-self:center;width:3px;background:#fb8f44;position:relative;margin:12px 0 4px}
.tx .tgrid>.brail::before{content:"";position:absolute;left:-5px;top:-9px;border:6px solid transparent;
 border-bottom-color:#fb8f44}
.tx .pb{display:inline-block;width:64px;height:9px;background:#eaeef2;border-radius:3px;overflow:hidden;
 vertical-align:middle;margin-right:5px}
.tx .pb i{display:block;height:100%;background:#1a7f37}
.tx svg.chart{display:block;max-width:100%;height:auto;margin:6px 0}
</style>"""


def _legend(n: int, width: int) -> str:
    return (
        '<div class="legend"><span>Colors:</span>'
        '<span><span class="sw" style="background:#b2182b"></span>positive</span>'
        '<span><span class="sw" style="background:#fff"></span>about 0</span>'
        '<span><span class="sw" style="background:#2166ac"></span>negative</span>'
        '<span><span class="sw" style="background:#08306b"></span>high percentage</span>'
        f'<span><span class="sw" style="background:{HIDDEN_FILL}"></span>hidden (a later word)</span>'
        f'<span><span class="sw" style="border:2px solid {FOCUS}"></span>the word you follow</span>'
        f"<span>· <b>({n}, {width})</b> = {n} rows (words) × {width} columns (numbers per word)</span></div>"
    )


# Small text helpers


def _shape(shape: Sequence[int]) -> str:
    dims = [str(int(s)) for s in shape]
    return "(" + ", ".join(dims) + ("," if len(dims) == 1 else "") + ")"


def _num(value: float, digits: int = 2) -> str:
    text = f"{value:.{digits}f}"
    return text.lstrip("-") if float(text) == 0 else text.replace("-", "−")


def _cell_text(value: float, kind: str) -> str:
    if np.isneginf(value):
        return "−∞"
    return f"{value:.0%}" if kind == "prob" else _num(value)


def _p(text: str, cls: str = "") -> str:
    return f'<p class="{cls}">{text}</p>' if cls else f"<p>{text}</p>"


def _note(text: str) -> str:
    return f'<div class="note">{text}</div>'


def _py(code: str) -> str:
    return f'<p class="py">In Python: <code>{esc(code)}</code></p>'


def _head_color(h: int) -> str:
    return HEAD_COLORS[h % len(HEAD_COLORS)]


def _quote(word: str) -> str:
    return f"“{esc(word)}”"


# Pictures of tables of numbers


def _fill(value: float, kind: str, scale: float) -> tuple[str, bool]:
    """Cell color and whether its text should be white."""
    if kind == "prob":
        t = float(np.clip(value, 0.0, 1.0))
        rgb = _WHITE + (_DARK_BLUE - _WHITE) * t
        light_text = t > 0.5
    else:
        t = float(np.clip(value / scale, -1.0, 1.0))
        rgb = _WHITE + ((_RED if t > 0 else _BLUE) - _WHITE) * abs(t)
        light_text = abs(t) > 0.6
    r, g, b = (int(round(c)) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}", light_text


def matrix_svg(
    values: np.ndarray,
    rows: Sequence[str] | None = None,
    cols: Sequence[str] | None = None,
    *,
    kind: str = "signed",
    scale: float | None = None,
    hidden: np.ndarray | None = None,
    highlight_rows: Iterable[int] = (),
    col_groups: Sequence[tuple[int, int, str, str]] = (),
    border: str | None = None,
    focus: bool = False,
    new_rows: Iterable[int] = (),
    cells: Iterable[tuple[int, int]] = (),
    cell: tuple[int, int] = (34, 20),
) -> str:
    """Draw a table of numbers: red = positive, blue = negative; kind="prob" shades 0-100% in blue.

    -inf entries and `hidden` cells are gray. With `focus`, every row gets an outline that the step-by-step map
    shows only for the word being followed. `new_rows` and `cells` get a green outline.
    """
    a = np.atleast_2d(np.asarray(values, dtype=float))
    n, m = a.shape
    hide = ~np.isfinite(a)
    if hidden is not None:
        hide = hide | np.atleast_2d(np.asarray(hidden, dtype=bool))
    if scale is None:
        visible = np.abs(a[~hide])
        scale = float(visible.max()) if visible.size and visible.max() > 0 else 1.0
    cw, ch = cell
    pad = 4
    left = int(10 + 6.3 * max(len(str(r)) for r in rows)) if rows else pad
    top = (17 if cols is not None else pad) + (15 if col_groups else 0)
    width, height = left + m * cw + pad, top + n * ch + pad
    font = min(9.5, cw / 3.4)
    rects, numbers, labels = [], [], []
    for i in range(n):
        for j in range(m):
            x, y = left + j * cw, top + i * ch
            fill, light_text = (HIDDEN_FILL, False) if hide[i, j] else _fill(a[i, j], kind, scale)
            rects.append(f'<rect x="{x}" y="{y}" width="{cw}" height="{ch}" fill="{fill}"/>')
            color = ' fill="#fff"' if light_text else (' fill="#8c959f"' if hide[i, j] else "")
            numbers.append(
                f'<text x="{x + cw / 2:g}" y="{y + ch / 2 + font * 0.36:.1f}"{color}>{_cell_text(a[i, j], kind)}</text>'
            )
    for i, label in enumerate(rows or []):
        labels.append(
            f'<text x="{left - 6}" y="{top + i * ch + ch / 2 + 4:.1f}" text-anchor="end">{esc(str(label))}</text>'
        )
    for j, label in enumerate(cols or []):
        labels.append(
            f'<text x="{left + j * cw + cw / 2:g}" y="{top - 5}" text-anchor="middle" font-size="10" '
            f'fill="#57606a">{esc(str(label))}</text>'
        )
    marks = []
    for i in highlight_rows:
        marks.append(
            f'<rect x="{left - 1.5}" y="{top + int(i) * ch - 1.5}" width="{m * cw + 3}" height="{ch + 3}" '
            'fill="none" stroke="#1f2328" stroke-width="2.5" rx="3"/>'
        )
    for i in new_rows:
        marks.append(
            f'<rect x="{left - 1.5}" y="{top + int(i) * ch - 1.5}" width="{m * cw + 3}" height="{ch + 3}" '
            'fill="none" stroke="#1a7f37" stroke-width="2.5" rx="3"/>'
        )
    for i, j in cells:
        marks.append(
            f'<rect x="{left + j * cw - 1}" y="{top + i * ch - 1}" width="{cw + 2}" height="{ch + 2}" '
            'fill="none" stroke="#1a7f37" stroke-width="2.5" rx="2"/>'
        )
    for start, stop, label, color in col_groups:
        marks.append(
            f'<rect x="{left + start * cw - 1}" y="{top - 1}" width="{(stop - start) * cw + 2}" '
            f'height="{n * ch + 2}" fill="none" stroke="{color}" stroke-width="2.5" rx="3"/>'
            f'<text x="{left + (start + stop) * cw / 2:g}" y="{top - 19}" text-anchor="middle" font-size="10.5" '
            f'font-weight="600" fill="{color}">{esc(label)}</text>'
        )
    if border:
        marks.append(
            f'<rect x="{left - 1}" y="{top - 1}" width="{m * cw + 2}" height="{n * ch + 2}" fill="none" '
            f'stroke="{border}" stroke-width="2.5" rx="3"/>'
        )
    if focus:
        marks += [
            f'<rect class="fr fr{i}" x="{left - 3.5}" y="{top + i * ch - 3.5}" width="{m * cw + 7}" height="{ch + 7}" '
            f'fill="none" stroke="{FOCUS}" stroke-width="3" rx="4"/>'
            for i in range(n)
        ]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">'
        f'<g stroke="#fff" stroke-width="1">{"".join(rects)}</g>'
        f'<g font-family="{_MONO}" font-size="{font:g}" text-anchor="middle" fill="#1f2328">{"".join(numbers)}</g>'
        f'<g font-family="{_SANS}" font-size="11" fill="#1f2328">{"".join(labels)}</g>{"".join(marks)}</svg>'
    )


@dataclass
class Mat:
    """A titled picture of a table, with its shape written underneath. Create it with `mat(...)`."""

    title: str
    values: np.ndarray
    rows: Sequence[str] | None = None
    cols: Sequence[str] | None = None
    note: str | None = None
    kind: str = "signed"
    hidden: np.ndarray | None = None
    highlight_rows: Iterable[int] = ()
    head: int | None = None
    head_columns: int = 0
    focus: bool = False
    new_rows: Iterable[int] = ()
    cells: Iterable[tuple[int, int]] = ()
    cell: tuple[int, int] = (34, 20)

    def render(self, scale: float | None = None) -> str:
        a = np.asarray(self.values, dtype=float)
        n, m = np.atleast_2d(a).shape
        cols = self.cols if self.cols is not None else [str(j) for j in range(m)]
        groups = []
        if self.head_columns:
            size = m // self.head_columns
            groups = [(h * size, (h + 1) * size, f"head {h}", _head_color(h)) for h in range(self.head_columns)]
        svg = matrix_svg(
            a, self.rows, cols, kind=self.kind, scale=scale, hidden=self.hidden,
            highlight_rows=self.highlight_rows, col_groups=groups,
            border=None if self.head is None else _head_color(self.head), focus=self.focus,
            new_rows=self.new_rows, cells=self.cells, cell=self.cell,
        )
        if self.note is not None:
            note = self.note
        elif self.rows is not None:
            note = f"{n} {'word' if n == 1 else 'words'} × {m} numbers"
        else:
            note = f"{n} rows × {m} columns"
        return (
            f'<figure class="m"><div class="mt">{esc(self.title)}</div>{svg}'
            f'<div class="ms"><b>{_shape(a.shape)}</b>{esc(note)}</div></figure>'
        )


def mat(title: str, values: np.ndarray, rows: Sequence[str] | None = None, cols: Sequence[str] | None = None,
        **options) -> Mat:
    """Picture of a table. Options: note, kind='prob', hidden, highlight_rows, head, head_columns, focus, new_rows,
    cells, cell."""
    return Mat(title, np.asarray(values, dtype=float), rows, cols, **options)


def op(symbol: str, label: str = "") -> str:
    """An operation between two pictures, such as `op('+')` or `op('× W_q', '(8, 4)')`."""
    head = f"<b>{esc(symbol)}</b>" if len(symbol) <= 2 else f'<b class="w">{esc(symbol)}</b><b>→</b>'
    return f'<div class="op">{head}<span>{esc(label)}</span></div>'


def flow(*items: Mat | str, same_scale: bool = False) -> str:
    """Pictures and operations in a row; `same_scale` colors all signed tables on one scale."""
    scale = None
    if same_scale:
        peaks = [
            float(np.abs(i.values[np.isfinite(i.values)]).max())
            for i in items if isinstance(i, Mat) and i.kind == "signed" and np.isfinite(i.values).any()
        ]
        scale = max(peaks) if peaks and max(peaks) > 0 else None
    return '<div class="flow">' + "".join(i.render(scale) if isinstance(i, Mat) else i for i in items) + "</div>"


def group(*mats: Mat) -> str:
    """Several pictures in one box that stays together, e.g. the Q, K and V made from the same input."""
    return '<div class="group">' + "".join(m.render() for m in mats) + "</div>"


def chips(items: Iterable[object]) -> str:
    return '<div class="chips">' + "".join(f'<span class="chip">{esc(str(i))}</span>' for i in items) + "</div>"


def vocab_html(highlight: Iterable[int] = ()) -> str:
    marked = {int(i) for i in highlight}
    return '<div class="chips">' + "".join(
        f'<span class="chip{" on" if i in marked else ""}"><small>ID {i}</small>{esc(word)}</span>'
        for i, word in enumerate(VOCAB)
    ) + "</div>"


def bars_html(probabilities: np.ndarray, labels: Sequence[str] = VOCAB) -> str:
    """Horizontal bars, largest first; the winner is green."""
    p = np.asarray(probabilities, dtype=float)
    best = int(p.argmax())
    out = []
    for i in np.argsort(-p, kind="stable"):
        on = " on" if i == best else ""
        out.append(
            f'<span class="{on.strip()}">{esc(labels[i])}</span>'
            f'<span class="bar{on}"><i style="width:{p[i] * 100:.1f}%"></i></span>'
            f'<span class="{on.strip()}">{p[i]:.1%}</span>'
        )
    return f'<div class="bars">{"".join(out)}</div>'


def mix_html(weights: np.ndarray, v: np.ndarray, words: Sequence[str], reader: int,
             hidden: np.ndarray | None = None) -> str:
    """How one row of a head's output is built: percentage × each V row, then added up.

    `words` name the rows of V. The rows of `weights` belong to the last len(weights) of those words, so with a KV
    cache a single new word can read every cached word.
    """
    n = len(words)
    hidden = ~causal_mask(*weights.shape) if hidden is None else hidden
    reader_word = words[n - len(weights) + reader]
    w = weights[reader]
    parts = w[:, None] * v
    total = parts.sum(axis=0)
    scale = float(np.abs(v).max()) or 1.0
    rows = []
    for j, word in enumerate(words):
        dim = ' class="dim"' if hidden[reader, j] else ""
        why = "a later word: hidden" if hidden[reader, j] else ""
        rows.append(
            f'<tr{dim}><td class="r">{w[j]:.0%}</td><td>×</td>'
            f'<td style="text-align:right">{matrix_svg(v[j], [f"V of {word}"], scale=scale, cell=SMALL)}</td>'
            f'<td>=</td><td>{matrix_svg(parts[j], scale=scale, cell=SMALL)}</td><td class="hint">{why}</td></tr>'
        )
    rows.append(
        '<tr class="sum"><td></td><td></td><td class="hint" style="text-align:right">add the rows up</td>'
        f'<td>=</td><td>{matrix_svg(total, scale=scale, cell=SMALL)}</td>'
        f'<td class="hint">output for {_quote(reader_word)}</td></tr>'
    )
    recipe = " + ".join(f"{w[j]:.0%} of V({esc(words[j])})" for j in range(n))
    return _p(f"{_quote(reader_word)} takes {recipe}.") + f'<table class="mix">{"".join(rows)}</table>'


def parallel_html(block: BlockTrace, words: Sequence[str]) -> str:
    """The heads of one block as side-by-side lanes that share one input and are glued at the end."""
    heads = block.attention.heads
    lanes = "".join(
        f'<div class="lane" style="--hc:{_head_color(h)}"><div class="lt">Head {h}</div>'
        '<div class="hint">its own W_q, W_k, W_v</div>'
        + mat("Who looks at whom", head.weights, words, words, kind="prob", hidden=np.isneginf(head.masked_scores),
              note="row looks at column", cell=SMALL).render()
        + '<div class="arrow">↓ mix the V vectors</div>'
        + mat(f"Head {h} output", head.context, words, head=h, cell=SMALL).render()
        + "</div>"
        for h, head in enumerate(heads)
    )
    return (
        '<div class="par">'
        + mat("Same input for every head", block.normalized, words).render()
        + f'<div class="arrow">↓ the same table goes to all {len(heads)} heads, which work at the same time ↓</div>'
        + f'<div class="lanes">{lanes}</div>'
        + '<div class="arrow">↓ glue the outputs side by side ↓</div>'
        + mat("Glued: the heads side by side", block.attention.joined, words, head_columns=len(heads)).render()
        + "</div>"
    )


def timeline_html(n_heads: int, n_words: int, head_size: int, width: int) -> str:
    """Which steps happen at the same time: one column per head."""
    head_th = "".join(f'<th style="color:{_head_color(h)}">Head {h}</th>' for h in range(n_heads))
    steps = [
        "make its own Q, K, V",
        "compare its Q with its K → scores",
        "hide later words, softmax → %",
        f"mix its V vectors → output ({n_words}, {head_size})",
    ]
    rows = "".join(f"<tr><td>{t}</td>" + f"<td>{s}</td>" * n_heads + "</tr>" for t, s in enumerate(steps, 1))
    rows += (
        f'<tr><td>{len(steps) + 1}</td><td colspan="{n_heads}"><b>glue</b> all outputs side by side → '
        f"({n_words}, {width}), then × W_o. This step needs every head's output, so it waits for all of them.</td></tr>"
    )
    return f'<table class="t"><tr><th>time</th>{head_th}</tr>{rows}</table>'


# Cards for notebook cells


def card(body: str, title: str = "", lead: str = "") -> str:
    heading = f"<h2>{esc(title)}</h2>" if title else ""
    intro = f'<p class="lead">{lead}</p>' if lead else ""
    return f'{CSS}<div class="tx">{heading}{intro}{body}</div>'


def _display(fragment: str) -> None:
    from IPython.display import HTML, display

    display(HTML(fragment))


def show(*items: Mat | str, title: str = "", same_scale: bool = False) -> None:
    """Show pictures and operations in a row, e.g. show(mat('A', a), op('+'), mat('B', b))."""
    _display(card(flow(*items, same_scale=same_scale), title))


def show_vocab(highlight: Iterable[int] = ()) -> None:
    _display(card(vocab_html(highlight), "The vocabulary: every token the model knows, with its ID"))


def show_bars(probabilities: np.ndarray, title: str = "") -> None:
    _display(card(bars_html(probabilities), title))


def show_compare(before: np.ndarray, after: np.ndarray, title: str = "") -> None:
    """Two probability lists next to each other."""
    body = (
        '<div class="compare">'
        f"<div><h4>Before training</h4>{bars_html(before)}</div>"
        f"<div><h4>After training</h4>{bars_html(after)}</div></div>"
    )
    _display(card(body, title))


def show_mix(weights: np.ndarray, v: np.ndarray, words: Sequence[str], reader: int) -> None:
    _display(card(mix_html(weights, v, words, reader), f"How {_quote(words[reader])} collects its message"))


def show_heads(block: BlockTrace, words: Sequence[str], title: str = "The heads work side by side") -> None:
    heads = block.attention.heads
    n, d = heads[0].context.shape
    body = (
        parallel_html(block, words)
        + "<h4>What happens at the same time?</h4>"
        + timeline_html(len(heads), n, d, block.attention.joined.shape[1])
    )
    _display(card(body, title))


# Step-by-step pages


@dataclass
class _Step:
    label: str
    title: str
    where: tuple[str, ...]
    change: str
    body: str


def _ranges(ks: Iterable[int]) -> str:
    """[5, 6, 7, 9] -> '5–7, 9'."""
    spans: list[list[int]] = []
    for k in sorted(set(ks)):
        if spans and spans[-1][1] == k - 1:
            spans[-1][1] = k
        else:
            spans.append([k, k])
    return ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in spans)


def _dn(label: str = "") -> str:
    """A down arrow between two boxes of a drawing, with what flows through it."""
    return f'<div class="dn">↓ {esc(label)}</div>' if label else '<div class="dn">↓</div>'


def _lanes(parts: Iterable[str]) -> str:
    """One colored lane per attention head."""
    return '<div class="lanes2">' + "".join(
        f'<div class="lane2" style="--hc:{_head_color(h)}"><div class="lt">Head {h}</div>{part}</div>'
        for h, part in enumerate(parts)
    ) + "</div>"


def _table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    """A small table; the headers and cells are HTML."""
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<table class="t"><tr>{head}</tr>{body}</table>'


def _pbar(p: float) -> str:
    """A probability as a short green bar and a percentage."""
    return f'<span class="pb"><i style="width:{p * 100:.1f}%"></i></span>{p:.0%}'


def _tiny(x: float) -> str:
    return "0" if x == 0 else f"{x:.0e}"


class _Stepper:
    """Steps shown one at a time, next to drawings that light up where each step happens.

    No JavaScript: hidden radio buttons hold the current step (and the word being followed). The Back and Next
    buttons, the numbered circles and the boxes in the drawings are <label>s that check one of them; CSS rules then
    show the matching step and color the drawings. Blue = the current step, orange = gradients flowing backward,
    green = done, stored or updated.
    """

    def __init__(self) -> None:
        self.name = "tx" + uuid.uuid4().hex[:10]
        self.steps: list[_Step] = []
        self.at: dict[str, int] = {}

    @property
    def count(self) -> int:
        return len(self.steps)

    def add(self, key: str, label: str, where: tuple[str, ...], title: str, change: str, body: str,
            py: str) -> None:
        self.steps.append(_Step(label, title, where, change, body + _py(py)))
        self.at[key] = len(self.steps)

    def sid(self, k: int) -> str:
        return f"{self.name}-s{k}"

    def box(self, name: str, main: Iterable[int], also: Iterable[int] = (), *, cls: str = "", zoom: str = "",
            done: bool = False, numbers: bool = True, tip: str = "", back: Iterable[int] = (),
            green: Iterable[int] = (), target: int | None = None, style: str = "") -> str:
        """A drawing box: blue during its steps, orange during `back` steps, green during `green` steps and, with
        `done`, after its last step. Clicking it opens `target`, by default its first step."""
        own = sorted(set(main))
        backward_steps = set(back)
        classes = ["ab", cls, *(f"c{k}" for k in sorted({*own, *also} - backward_steps)),
                   *(f"bk{k}" for k in sorted(backward_steps)), *(f"in{k}" for k in sorted(set(green)))]
        if done:
            classes += [f"pd{j}" for j in range(max(own) + 1, self.count + 1)]
        badge = f'<i class="zl">{zoom}</i>' if zoom else ""
        number = f'<span class="ak">{_ranges(own)}</span>' if numbers else ""
        style_attr = f' style="{style}"' if style else ""
        opens = min(own) if target is None else target
        return (f'<label class="{" ".join(c for c in classes if c)}" for="{self.sid(opens)}"{style_attr} '
                f'title="{esc(tip or "Step " + _ranges(own))}"><span>{esc(name)}{badge}</span>{number}</label>')

    def cell(self, text: str, added: int, read: Iterable[int] = (), tip: str = "") -> str:
        """A square that is empty until step `added` (blue), stored afterwards (green), outlined while read."""
        classes = ["kc", f"c{added}", *(f"in{j}" for j in range(added + 1, self.count + 1)),
                   *(f"rd{k}" for k in sorted(set(read)))]
        return f'<label class="{" ".join(classes)}" for="{self.sid(added)}" title="{esc(tip)}">{esc(text)}</label>'

    def render(self, *, title: str, lead: str, groups: Sequence[tuple[str, Iterable[int]]], drawings: str,
               overview_title: str, overview: str, legend: str, words: Sequence[str] | None = None) -> str:
        count, sid = self.count, self.sid

        def dot(k: int) -> str:
            done = " ".join(f"pd{j}" for j in range(k + 1, count + 1))
            tip = "Overview" if k == 0 else f"{k}. {self.steps[k - 1].title}"
            return f'<label class="ps {done}" for="{sid(k)}" title="{esc(tip)}">{"Overview" if k == 0 else k}</label>'

        progress = '<div class="prog">' + "".join(
            f'<div class="pg"><small>{esc(label)}</small><span>{"".join(dot(k) for k in ks)}</span></div>'
            for label, ks in groups
        ) + "</div>"
        radios = "".join(f'<input type="radio" name="{self.name}-s" id="{sid(k)}"{" checked" if k == 0 else ""}>'
                         for k in range(count + 1))
        states = {s for s in ("in", "rd", "bk") if re.search(rf"\b{s}\d+\b", drawings)}
        rules = []
        for k in range(count + 1):
            on = f"#{sid(k)}:checked~"
            rules.append(
                f"{on}.steps>.st{k}{{display:block}}"
                f'{on}.prog label[for="{sid(k)}"]{{background:#0969da;border-color:#0969da;color:#fff;font-weight:700}}'
                f"{on}.prog .pd{k},{on}.arch .pd{k}{{background:#dafbe1;border-color:#4ac26b;color:#116329}}"
            )
            if "in" in states:
                rules.append(f"{on}.arch .in{k}{{background:#dafbe1;border-color:#4ac26b;border-style:solid;"
                             "color:#116329}")
            if "rd" in states:
                rules.append(f"{on}.arch .rd{k}{{outline:2px solid #0969da;outline-offset:1px}}")
            rules.append(
                f"{on}.arch .c{k}{{background:#0969da;border-color:#0969da;border-style:solid;color:#fff}}"
                f"{on}.arch .c{k} .ak{{color:#cfe2ff}}{on}.arch .c{k} i.zl{{background:#fff;color:#0969da}}"
                f"{on}.arch .c{k}::after{{border-top-color:#0969da}}"
            )
            if "bk" in states:
                rules.append(
                    f"{on}.arch .bk{k}{{background:#bc4c00;border-color:#bc4c00;border-style:solid;color:#fff}}"
                    f"{on}.arch .bk{k} .ak{{color:#ffd8b5}}{on}.arch .bk{k} i.zl{{background:#fff;color:#bc4c00}}"
                )
        picker = ""
        if words:
            radios += "".join(f'<input type="radio" name="{self.name}-f" id="{self.name}-f{i}"'
                              f'{" checked" if i == len(words) - 1 else ""}>' for i in range(len(words)))
            for i in range(len(words)):
                fid = f"{self.name}-f{i}"
                rules.append(
                    f"#{fid}:checked~.steps .fr{i}{{display:inline}}#{fid}:checked~.steps .fx{i}{{display:block}}"
                    f'#{fid}:checked~.fbar label[for="{fid}"]{{background:#fff8c5;border-color:{FOCUS};font-weight:700}}'
                )
            picker = ('<div class="fbar"><span>Follow one word through every step (yellow outline in the tables):'
                      "</span>" + "".join(f'<label for="{self.name}-f{i}">{esc(w)}</label>'
                                          for i, w in enumerate(words)) + "</div>")

        def nav(k: int) -> str:
            back = (f'<label class="btn" for="{sid(k - 1)}">◀ Back</label>' if k > 0
                    else '<span class="btn off">◀ Back</span>')
            forward = (f'<label class="btn next" for="{sid(k + 1)}">Next: {k + 1} · {esc(self.steps[k].label)} ▶'
                       "</label>" if k < count
                       else f'<label class="btn next" for="{sid(0)}">Back to the overview ↺</label>')
            where = "Overview" if k == 0 else f"Step {k} of {count}"
            return f'<div class="nav">{back}<span class="at">{where}</span>{forward}</div>'

        def breadcrumb(parts: tuple[str, ...]) -> str:
            return ('<div class="where">You are here: '
                    + " › ".join(f"<b>{esc(part)}</b>" if i == len(parts) - 1 else esc(part)
                                 for i, part in enumerate(parts))
                    + "</div>")

        panels = f'<div class="step st0">{nav(0)}<h3>{esc(overview_title)}</h3>{overview}{nav(0)}</div>'
        panels += "".join(
            f'<div class="step st{k}">{nav(k)}<h3>{k}. {esc(s.title)}</h3>{breadcrumb(s.where)}'
            f'<div class="chg">What changes: <span class="iot">{esc(s.change)}</span></div>{s.body}{nav(k)}</div>'
            for k, s in enumerate(self.steps, 1)
        )
        body = (f"<style>{''.join(rules)}</style>"
                f'<div class="stepper">{radios}{progress}{drawings}{picker}{legend}'
                f'<div class="steps">{panels}</div></div>')
        return card(body, title, lead)


def steps_html(model: TinyTransformer, text: str, *, trained_readout: bool = False) -> str:
    """An overview plus every step of one forward pass, with drawings that show where each step happens."""
    ids = encode(text)
    words = [VOCAB[i] for i in ids]
    trace = model.forward(ids)
    n, width = trace.embeddings.shape
    size = _shape((n, width))
    first = trace.blocks[0]
    n_blocks = len(trace.blocks)
    n_heads = len(first.attention.heads)
    d = first.attention.heads[0].q.shape[1]
    root = float(np.sqrt(d))
    vocab = len(VOCAB)
    st = _Stepper()
    add, at = st.add, st.at

    def wm(title: str, values: np.ndarray, cols: Sequence[str] | None = None, **options) -> Mat:
        """A table with one row per word, outlined when that word is followed."""
        rows = options.pop("rows", words)
        return mat(title, values, rows, cols, focus=True, **options)

    def per_word(render: Callable[[int], str]) -> str:
        return "".join(f'<div class="fx fx{i}">{render(i)}</div>' for i in range(n))

    def hidden(head: HeadTrace) -> np.ndarray:
        return np.isneginf(head.masked_scores)

    def weights_mat(head: HeadTrace) -> Mat:
        return wm("Attention weights", head.weights, words, kind="prob", hidden=hidden(head),
                  note="each row adds up to 100%", cell=SMALL)

    def worked(head_index: int, i: int, lines: str) -> str:
        return (f'<div class="calc"><span class="hint">Worked out for head {head_index}, the row of '
                f"{_quote(words[i])} (pick another word above):</span><br>{lines}</div>")

    def dot_lines(i: int) -> str:
        head = first.attention.heads[0]
        rows = []
        for j in range(n):
            terms = " + ".join(f"({_num(a)}×{_num(b)})" for a, b in zip(head.q[i], head.k[j]))
            total = float(head.q[i] @ head.k[j])
            rows.append(f"Q({esc(words[i])})·K({esc(words[j])}) = {terms} ≈ {_num(total, 3)} → ÷ {root:g} = "
                        f"<b>{_num(total / root, 3)}</b>")
        return worked(0, i, "<br>".join(rows))

    def softmax_lines(i: int) -> str:
        row = first.attention.heads[0].masked_scores[i]
        exps = np.exp(row)
        total = float(exps.sum())
        powers = ", ".join(f"e<sup>{_num(s)}</sup> = {e:.2f}" if np.isfinite(s) else "e<sup>−∞</sup> = 0"
                           for s, e in zip(row, exps))
        shares = ", ".join(f"{esc(w)} {e / total:.0%}" for w, e in zip(words, exps))
        return worked(0, i, f"{powers}<br>total = {total:.2f}; divide each one by the total → <b>{shares}</b>")

    def mix_lines(i: int) -> str:
        head = first.attention.heads[0]
        return _p("Worked out for head 0 (pick another word above):", "hint") + mix_html(
            head.weights, head.v, words, i, hidden(head))

    whole = "A · the whole transformer"
    b1 = (whole, "block 1")
    heads_c = (*b1, "B · multi-head attention", "C · every head, at the same time")

    # Words → numbers
    add("split", "Split", (whole, "split, look up IDs"), "Split the sentence into tokens", f"text → {n} tokens",
        _p("A transformer reads a list of <b>tokens</b>. Our tokenizer just makes the text lowercase and splits it at "
           "the spaces, so here every token is a word. Real models use word pieces, like <code>play</code> + "
           "<code>ing</code>.")
        + flow(chips([text]), op("split", "at the spaces"), chips(words)),
        f"{text!r}.split()")
    add("ids", "IDs", (whole, "split, look up IDs"), "Look up each token's ID", f"{n} tokens → {_shape(ids.shape)}",
        _p(f"The <b>vocabulary</b> is the list of every token the model knows; ours has {vocab}. A token's place in "
           f"that list is its <b>ID</b>. <code>{_shape(ids.shape)}</code> means a list of {n} numbers. An ID is only "
           "an address: it says which row of a table to read in the next step.")
        + vocab_html(ids) + flow(chips(words), op("look up"), chips(ids)),
        f"ids = encode({text!r})")
    picked = ", ".join(str(i) for i in ids)
    add("vectors", "Vectors", (whole, "embedding"), f"Each ID picks a row of {width} numbers",
        f"{_shape(ids.shape)} → {size}",
        _p(f"<b>{size}</b> is the size of a table: <b>{n} rows</b>, one per word, and <b>{width} columns</b>, the "
           f"{width} numbers that describe each word. That list of numbers is the word's <b>vector</b> (its "
           f"<i>embedding</i>). The model stores one row for every vocabulary word, a "
           f"{_shape(model.token_embeddings.shape)} table, and we copy rows {picked}.")
        + flow(mat("Embedding table: every word", model.token_embeddings, VOCAB, highlight_rows=list(ids)),
               op("copy rows", picked), wm("Word vectors", trace.token_vectors)),
        "trace.token_vectors   # = model.token_embeddings[ids]")
    add("position", "+ Position", (whole, "+ position"), "Add where each word is", f"{size} + {size} → {size}",
        _p("The word vectors don't say <b>where</b> each word is, so every position adds its own row of numbers. "
           f"The result, <code>x</code>, enters block 1. From here on, the table stays {size} until the very end.")
        + flow(wm("Word vectors", trace.token_vectors), op("+"),
               wm("Position vectors", trace.position_vectors, rows=[f"position {i}" for i in range(n)],
                  note=f"{n} positions × {width} numbers"),
               op("="), wm("x", trace.embeddings), same_scale=True),
        "trace.embeddings   # = token vectors + position vectors")

    # Block 1, every operation
    heads = first.attention.heads
    add("b1_norm1", "Normalize", (*b1, "B · normalize"), "Normalize each row", f"{size} → {size}",
        _p("A block starts by rescaling each row on its own to average 0 and spread 1 (<i>layer normalization</i>). "
           "Nothing moves between words; this only keeps the numbers in a steady range.")
        + flow(wm("Before: x", trace.embeddings), op("normalize", "each row"), wm("After: x_norm", first.normalized)),
        "trace.blocks[0].normalized")
    add("b1_qkv", "Q K V", (*heads_c, "make Q, K, V"), "Every head makes Q, K and V, at the same time",
        f"{size} → each head: Q, K, V {_shape((n, d))}",
        _p(f"<b>Q</b> = what a word is looking for. <b>K</b> = how a word describes itself. <b>V</b> = what a word "
           f"hands over. Every head multiplies the <b>same input</b> by its <b>own</b> three ({width}, {d}) matrices: "
           f"({n}, {width}) × ({width}, {d}) → ({n}, {d}). No head waits for another. In drawing C, Q and K are used "
           "in the very next step, while V waits on the side until the head's last step.")
        + flow(wm("x_norm: the same input for every head", first.normalized), op("→", "to every head"),
               _lanes(group(wm("Q", hd.q, cell=SMALL), wm("K", hd.k, cell=SMALL), wm("V", hd.v, cell=SMALL))
                      for hd in heads)),
        "trace.blocks[0].attention.heads[h].q   # also .k and .v; h = head number")
    add("b1_scores", "Scores", (*heads_c, "Q·Kᵀ ÷ 2"), "Compare every pair of words: Q · K",
        f"Q, K {_shape((n, d))} → scores {_shape((n, n))}",
        _p("For each pair of words, multiply the looking word's Q by the other word's K, number by number, and add "
           f"up: a <b>dot product</b>. A big result means a good match. Divide by √{d} = {root:g} to keep the numbers "
           "moderate. <b>Row</b> = the word that is looking; <b>column</b> = the word being looked at.")
        + per_word(dot_lines)
        + _lanes(flow(wm("Q", hd.q, cell=SMALL), op("·"), wm("K", hd.k, cell=SMALL), op(f"÷ {root:g}", "every pair"),
                      wm("Scores", hd.scores, words, note="row looks at column", cell=SMALL)) for hd in heads),
        "trace.blocks[0].attention.heads[h].scores")
    add("b1_mask", "Hide later", (*heads_c, "mask"), "Hide the later words", f"scores → masked scores {_shape((n, n))}",
        _p("A word may only look at itself and at earlier words. Each row is trained to guess the <b>next</b> word, "
           "so seeing the later words would be cheating. Cells above the diagonal become −∞.")
        + _p("3Blue1Brown's video draws this grid flipped, with the queries along the top: there each <b>column</b> is "
             "one word looking, and the hidden cells sit below the diagonal. The numbers are the same.", "hint")
        + _lanes(flow(wm("Scores", hd.scores, words, note="row looks at column", cell=SMALL),
                      op("hide", "later words"),
                      wm("Masked scores", hd.masked_scores, words, note="−∞ = not allowed", cell=SMALL))
                 for hd in heads),
        "trace.blocks[0].attention.heads[h].masked_scores")
    add("b1_softmax", "Softmax", (*heads_c, "softmax"), "Softmax: turn each row into percentages",
        f"masked scores → weights {_shape((n, n))}",
        _p("Softmax makes every row positive and adding up to 100%: take e to the power of each score, then divide by "
           "the row's total. −∞ becomes exactly 0%. Each row now says how much the word takes from every word it "
           "can see.")
        + per_word(softmax_lines)
        + _lanes(flow(wm("Masked scores", hd.masked_scores, words, note="row looks at column", cell=SMALL),
                      op("softmax", "each row"), weights_mat(hd)) for hd in heads),
        "trace.blocks[0].attention.heads[h].weights")
    add("b1_mix", "Mix V", (*heads_c, "× V"), "Collect: mix the V vectors with the percentages",
        f"weights {_shape((n, n))} × V {_shape((n, d))} → output {_shape((n, d))}",
        _p("Now V is finally used. Each word's output is a mix of the V vectors, using its row of percentages. This is "
           "the moment information actually moves from word to word.")
        + per_word(mix_lines)
        + _lanes(flow(weights_mat(hd), op("×"), wm("V", hd.v, cell=SMALL), op("="),
                      wm(f"Head {h} output", hd.context, head=h, cell=SMALL))
                 for h, hd in enumerate(heads)),
        "trace.blocks[0].attention.heads[h].context")
    glue_items: list[Mat | str] = []
    for h, hd in enumerate(heads):
        if h:
            glue_items.append(op("‖", "side by side"))
        glue_items.append(wm(f"Head {h} output", hd.context, head=h))
    columns = ", ".join(f"columns {h * d}–{(h + 1) * d - 1} come from head {h}" for h in range(n_heads))
    add("b1_glue", "Glue", (*b1, "B · multi-head attention", "C · concat"), "Glue the heads side by side",
        f"{n_heads} × {_shape((n, d))} → {size}",
        _p(f"This is the first moment the heads meet, so it waits until every head is done: {columns}.")
        + flow(*glue_items, op("="), wm("Glued", first.attention.joined, head_columns=n_heads)),
        "trace.blocks[0].attention.joined")
    add("b1_wo", "× W_o", (*b1, "B · multi-head attention", "C · linear W_o"), "Mix the heads' results with W_o",
        f"{size} × ({width}, {width}) → {size}",
        _p("One more matrix mixes what the heads found into one <b>attention update</b> per word: what attention wants "
           "to add to each word. This is the output of the whole attention box.")
        + flow(wm("Glued", first.attention.joined, head_columns=n_heads), op("× W_o", f"({width}, {width})"),
               wm("Attention update", first.attention.output)),
        "trace.blocks[0].attention.output")
    add("b1_add1", "Add back", (*b1, "B · ⊕ add"), "Add the update to the input (residual connection)",
        f"{size} + {size} → {size}",
        _p("The update is <b>added</b>; it does not replace the input. In drawing B, the gray line on the right carries "
           "the block's input around the attention box to this ⊕. Every word keeps what it had and gains information "
           "from the words before it. Compare the yellow row on the left and on the right.")
        + flow(wm("x", trace.embeddings), op("+"), wm("Attention update", first.attention.output), op("="),
               wm("After attention", first.after_attention), same_scale=True),
        "trace.blocks[0].after_attention")
    expanded = first.ff_input @ model.blocks[0].w_in
    ff = expanded.shape[1]
    add("b1_norm2", "Normalize", (*b1, "B · normalize (second)"), "Normalize again", f"{size} → {size}",
        _p("The second half of the block starts like the first: each row is rescaled again to average 0 and spread 1.")
        + flow(wm("After attention", first.after_attention), op("normalize", "each row"),
               wm("Normalized", first.ff_input)),
        "trace.blocks[0].ff_input")
    ffd = (*b1, "B · feed-forward")
    add("b1_expand", "Expand", (*ffd, "D · linear W_in"), f"Feed-forward ①: expand to {ff} numbers",
        f"{size} × ({width}, {ff}) → {_shape((n, ff))}",
        _p(f"Now every word works <b>alone</b>, with the same small network; words don't look at each other here. "
           f"First, more room: {ff} numbers per word.")
        + flow(wm("Normalized", first.ff_input), op("× W_in", f"({width}, {ff})"), wm("Expanded", expanded)),
        "trace.blocks[0].ff_input @ model.blocks[0].w_in")
    add("b1_relu", "ReLU", (*ffd, "D · ReLU"), "Feed-forward ②: ReLU sets negatives to 0",
        f"{_shape((n, ff))} → {_shape((n, ff))}",
        _p("Every negative number becomes 0. This simple bend lets the network learn more than straight-line rules.")
        + flow(wm("Expanded", expanded), op("ReLU", "negatives → 0"), wm("After ReLU", first.ff_hidden)),
        "trace.blocks[0].ff_hidden")
    add("b1_shrink", "Shrink", (*ffd, "D · linear W_out"), f"Feed-forward ③: shrink back to {width} numbers",
        f"{_shape((n, ff))} × ({ff}, {width}) → {size}",
        _p("Back to the usual size. This is the feed-forward <b>update</b> for every word.")
        + flow(wm("After ReLU", first.ff_hidden), op("× W_out", f"({ff}, {width})"),
               wm("Feed-forward update", first.ff_output)),
        "trace.blocks[0].ff_output")
    add("b1_add2", "Add back", (*b1, "B · ⊕ add (second)"), "Add back: block 1 is done", f"{size} + {size} → {size}",
        _p("Add the feed-forward update, using the second shortcut line in drawing B. This is block 1's output: the "
           "same shape as its input, but every row now carries information from the words before it."
           + (" Block 2 takes it from here." if n_blocks > 1 else ""))
        + flow(wm("After attention", first.after_attention), op("+"), wm("Feed-forward update", first.ff_output),
               op("="), wm("Block 1 output", first.output), same_scale=True),
        "trace.blocks[0].output")

    # Later blocks, three steps each
    for b in range(1, n_blocks):
        block, previous = trace.blocks[b], trace.blocks[b - 1].output
        here = (whole, f"block {b + 1}")
        add(f"b{b + 1}_heads", "Heads", (*here, "B · normalize, multi-head attention", "C · every head"),
            f"Block {b + 1}: normalize, then every head looks again", f"{size} → {n_heads} × {_shape((n, d))}",
            _p(f"Block {b + 1} repeats steps {at['b1_norm1']}–{at['b1_add2']} with <b>its own</b> weights. Its heads "
               "look at the updated rows, so their attention patterns differ from block 1's. Again, all heads work at "
               "the same time.")
            + flow(wm(f"Block {b} output", previous), op("normalize"), wm("Normalized", block.normalized),
                   op("→", "to every head"),
                   _lanes(flow(weights_mat(hd), op("× V"), wm(f"Head {h} output", hd.context, head=h, cell=SMALL))
                          for h, hd in enumerate(block.attention.heads))),
            f"trace.blocks[{b}].attention.heads[h].weights")
        add(f"b{b + 1}_glue", "Glue + add", (*here, "B · multi-head attention", "C · concat, linear W_o", "B · ⊕ add"),
            f"Block {b + 1}: glue, mix with W_o, add back", f"{n_heads} × {_shape((n, d))} → {size}",
            flow(wm("Glued", block.attention.joined, head_columns=n_heads), op("× W_o", f"({width}, {width})"),
                 wm("Attention update", block.attention.output))
            + flow(wm(f"Block {b} output", previous), op("+"), wm("Attention update", block.attention.output),
                   op("="), wm("After attention", block.after_attention), same_scale=True),
            f"trace.blocks[{b}].after_attention")
        add(f"b{b + 1}_ff", "Feed-forward", (*here, "B · normalize, feed-forward (D), ⊕ add"),
            f"Block {b + 1}: feed-forward, then add back", f"{size} → {size}",
            _p("Normalize, expand, ReLU and shrink, with every word on its own, then add the update.")
            + flow(wm("Normalized", block.ff_input), op(f"{width} → {ff} → {width}", "expand, ReLU, shrink"),
                   wm("Feed-forward update", block.ff_output))
            + flow(wm("After attention", block.after_attention), op("+"), wm("Feed-forward update", block.ff_output),
                   op("="), wm(f"Block {b + 1} output", block.output), same_scale=True),
            f"trace.blocks[{b}].output")

    # Numbers → next word
    p = trace.probabilities[-1]
    best = int(p.argmax())
    add("final_norm", "Normalize", (whole, "normalize"), "Normalize one last time", f"{size} → {size}",
        _p("Both blocks are done. Before reading out the answer, every row is normalized a final time.")
        + flow(wm(f"Block {n_blocks} output", trace.blocks[-1].output), op("normalize", "each row"),
               wm("Final rows", trace.hidden)),
        "trace.hidden")
    add("logits", "Scores", (whole, "linear W_vocab"), "Score every vocabulary word",
        f"{size} × ({width}, {vocab}) → {_shape((n, vocab))}",
        _p(f"Each row becomes {vocab} scores (<i>logits</i>), one per vocabulary word. Every row scores the word that "
           "comes <b>after</b> it, so the <b>last row</b>, outlined in black, scores what comes after the whole "
           "sentence.")
        + flow(wm("Final rows", trace.hidden), op("× W_vocab", f"({width}, {vocab})"),
               wm("Scores (logits)", trace.logits, VOCAB, highlight_rows=[n - 1],
                  note=f"{n} positions × {vocab} words")),
        "trace.logits")
    add("probs", "Softmax", (whole, "softmax"), "Scores → probabilities", f"{_shape((n, vocab))} → {_shape((n, vocab))}",
        _p("Softmax again, now across the vocabulary: every row becomes percentages that add up to 100%.")
        + flow(wm("Scores (logits)", trace.logits, VOCAB, highlight_rows=[n - 1], note=f"{n} positions × {vocab} words"),
               op("softmax", "each row"),
               wm("Probabilities", trace.probabilities, VOCAB, kind="prob", highlight_rows=[n - 1],
                  note="each row adds up to 100%")),
        "trace.probabilities")
    weights_note = (
        "W_vocab was trained on three tiny example sentences, so this guess is now sensible."
        if trained_readout else
        "All the weights are random (untrained), so this guess means nothing yet: the machinery works, but the "
        'knowledge is missing. <a href="training_steps.html">Training</a> changes the weights until the right word '
        "gets the highest probability."
    )
    add("pick", "Pick", (whole, "pick the next word"), "Pick the next word", f"last row → {VOCAB[best]}",
        _p(f"Take the last row and pick the most likely word: <b>{esc(VOCAB[best])}</b> ({p[best]:.0%}). Always "
           "taking the top word is called <i>greedy</i> decoding; models can also pick at random according to the "
           "percentages.")
        + bars_html(p) + _note(weights_note),
        "VOCAB[trace.probabilities[-1].argmax()]")
    longer = np.append(ids, best)
    longer_words = [VOCAB[i] for i in longer]
    again = model.forward(longer)
    add("repeat", "Repeat", (whole, "append it, run again"), "Append the word and run everything again",
        f"{size} → {_shape(again.embeddings.shape)}",
        _p(f"To keep writing, add {_quote(VOCAB[best])} to the sentence and repeat <b>every</b> step with {n + 1} words. "
           f"The table becomes {_shape(again.embeddings.shape)} and each attention grid ({n + 1}, {n + 1}); the "
           f"{width} never changes. The old rows of the grid stay exactly the same, because no word may look ahead.")
        + flow(chips(words), op("append", VOCAB[best]), chips(longer_words))
        + flow(wm("Block 1, head 0", first.attention.heads[0].weights, words, kind="prob",
                  hidden=hidden(first.attention.heads[0]), note="row looks at column", cell=SMALL),
               op("one more word"),
               wm("Block 1, head 0", again.blocks[0].attention.heads[0].weights, longer_words, rows=longer_words,
                  kind="prob", hidden=np.isneginf(again.blocks[0].attention.heads[0].masked_scores),
                  note="the first rows are unchanged", cell=SMALL))
        + _note("Running everything again gives the right answer, but it repeats work: the old rows come out exactly "
                "the same. Real models keep every word's keys and values in a <b>KV cache</b> and feed in only the "
                'new word. See <a href="inference_steps.html">inference with a KV cache, step by step</a>.'),
        "model.forward(np.append(ids, next_id))")

    # Drawings A-D. A box is blue while one of its steps is shown; boxes in drawing A turn green once done.
    box = st.box
    later = [(at[f"b{b}_heads"], at[f"b{b}_glue"], at[f"b{b}_ff"]) for b in range(2, n_blocks + 1)]
    later_heads, later_glue, later_ff = ([x[i] for x in later] for i in range(3))
    block_steps = [list(range(at["b1_norm1"], at["b1_add2"] + 1)), *([*x] for x in later)]
    logits_shape = _shape(trace.logits.shape)
    drawing_a = (
        '<div class="az"><h5><i class="zl">A</i>The whole transformer</h5><div class="sub">top to bottom</div>'
        f'<div class="pill">“{esc(text)}”</div>{_dn()}'
        + box("Split, look up IDs", [at["split"], at["ids"]], done=True) + _dn(_shape(ids.shape))
        + box("Embedding", [at["vectors"]], done=True) + _dn(size)
        + box("+ Position", [at["position"]], done=True) + _dn(size)
        + "".join(box(f"Transformer block {b + 1}", ks, cls="blk", zoom="B", done=True) + _dn(size)
                  for b, ks in enumerate(block_steps))
        + box("Normalize", [at["final_norm"]], done=True) + _dn(size)
        + box("Linear: W_vocab", [at["logits"]], done=True) + _dn(logits_shape)
        + box("Softmax", [at["probs"]], done=True) + _dn(logits_shape)
        + box("Pick the next word", [at["pick"]], done=True) + _dn()
        + box("↺ Append it, run again", [at["repeat"]], done=True)
        + "</div>"
    )
    later_note = (f" Later blocks: steps {_ranges(x for t in later for x in t)}." if later else "")
    drawing_b = (
        '<div class="az"><h5><i class="zl">B</i>Inside a transformer block</h5>'
        f'<div class="sub">Numbers are block 1\'s steps.{later_note}</div><div class="bgrid">'
        f'<div class="pill">block input {size}</div>{_dn()}'
        + box("Normalize", [at["b1_norm1"]], later_heads) + _dn()
        + box("Multi-head attention", range(at["b1_qkv"], at["b1_wo"] + 1), [*later_heads, *later_glue], zoom="C")
        + _dn()
        + box("⊕ Add", [at["b1_add1"]], later_glue) + _dn()
        + box("Normalize", [at["b1_norm2"]], later_ff) + _dn()
        + box("Feed-forward", range(at["b1_expand"], at["b1_shrink"] + 1), later_ff, zoom="D") + _dn()
        + box("⊕ Add", [at["b1_add2"]], later_ff) + _dn()
        + f'<div class="pill">block output {size}</div>'
        '<div class="rail" style="grid-row:1 / 8;margin:8px 0 11px" title="shortcut: the input is added back"></div>'
        '<div class="rail" style="grid-row:8 / 14;margin:6px 0 11px" title="shortcut: added back again"></div>'
        "</div></div>"
    )
    qkv, sc, mk, sm, mx = (at[k] for k in ("b1_qkv", "b1_scores", "b1_mask", "b1_softmax", "b1_mix"))

    def head_lane(h: int) -> str:
        return (
            f'<div class="hl" style="--hc:{_head_color(h)}"><div class="hlt">Head {h}</div><div class="hgrid">'
            + box("Q", [qkv], [sc, *later_heads], cls="mini", numbers=False, tip=f"Step {qkv}: make Q; used in step {sc}")
            + box("K", [qkv], [sc, *later_heads], cls="mini", numbers=False, tip=f"Step {qkv}: make K; used in step {sc}")
            + box("V", [qkv], [mx, *later_heads], cls="mini", numbers=False,
                  tip=f"Step {qkv}: make V; it waits until step {mx}")
            + f'<div class="dn span2">↓</div><div class="vr c{mx}" style="grid-row:2 / 9" title="V waits"></div>'
            + box(f"Q·Kᵀ ÷ {root:g}", [sc], later_heads, cls="span2") + '<div class="dn span2">↓</div>'
            + box("Mask", [mk], later_heads, cls="span2") + '<div class="dn span2">↓</div>'
            + box("Softmax", [sm], later_heads, cls="span2") + '<div class="dn span2">↓</div>'
            + box("× V", [mx], later_heads, cls="span3")
            + "</div></div>"
        )

    drawing_c = (
        '<div class="az wide"><h5><i class="zl">C</i>Inside multi-head attention</h5>'
        '<div class="sub">Where Q, K and V live. The heads work side by side.</div>'
        f'<div class="pill">normalized input {size}, to every head</div>{_dn()}'
        + '<div class="lanes3">' + "".join(head_lane(h) for h in range(n_heads)) + "</div>"
        + '<div class="dn">↓ glue ↓</div>'
        + box("Concat: glue the heads", [at["b1_glue"]], later_glue) + _dn(size)
        + box("Linear: W_o", [at["b1_wo"]], later_glue) + _dn()
        + f'<div class="pill">attention update {size}</div></div>'
    )
    drawing_d = (
        '<div class="az"><h5><i class="zl">D</i>Inside feed-forward</h5>'
        '<div class="sub">The same small network for every word, on its own.</div>'
        f'<div class="pill">normalized {size}</div>{_dn()}'
        + box(f"Linear: W_in, {width} → {ff}", [at["b1_expand"]], later_ff) + _dn(_shape((n, ff)))
        + box("ReLU: negatives → 0", [at["b1_relu"]], later_ff) + _dn(_shape((n, ff)))
        + box(f"Linear: W_out, {ff} → {width}", [at["b1_shrink"]], later_ff) + _dn()
        + f'<div class="pill">feed-forward update {size}</div></div>'
    )
    arch = f'<div class="arch">{drawing_a}{drawing_b}{drawing_c}{drawing_d}</div>'
    groups: list[tuple[str, Iterable[int]]] = [
        ("start", [0]),
        ("words → numbers", range(1, at["b1_norm1"])),
        ("block 1", range(at["b1_norm1"], at["b1_add2"] + 1)),
        *((f"block {b}", list(t)) for b, t in enumerate(later, start=2)),
        ("next word", range(at["final_norm"], st.count + 1)),
    ]
    last_block = at[f"b{n_blocks}_ff"] if later else at["b1_add2"]
    overview = (
        _p("The four drawings above show the <b>same transformer</b>, from far away (A) to close up (C and D). Read "
           "each one from top to bottom. The small gray numbers are the step numbers.")
        + "<ul>"
        f"<li><b>A · The whole transformer.</b> The sentence becomes numbers (steps 1–{at['position']}), goes through "
        f"{n_blocks} transformer blocks (steps {at['b1_norm1']}–{last_block}), and the last row becomes a guess for "
        f"the next word (steps {at['final_norm']}–{st.count}).</li>"
        "<li><b>B · Inside a block.</b> Every block has the same two halves. First <b>attention</b>: the words look at "
        "each other. Then <b>feed-forward</b>: each word thinks on its own. Each half starts with <i>normalize</i> and "
        "ends with <i>⊕ add</i>; the gray lines on the right are shortcuts that add the half's result to what came "
        "in.</li>"
        f"<li><b>C · Inside attention: this is where Q, K and V live.</b> Every head makes its own Q, K and V (step "
        f"{qkv}). Q and K are compared to get scores ({sc}), later words are hidden ({mk}), and softmax turns the "
        f"scores into percentages ({sm}). <b>V waits on the side</b> (the gray line) until step {mx}, where the "
        f"percentages mix the V vectors. The heads do all this at the same time; then their outputs are glued "
        f"({at['b1_glue']}) and mixed ({at['b1_wo']}).</li>"
        f"<li><b>D · Inside feed-forward.</b> Expand to {ff} numbers, ReLU, shrink back to {width} (steps "
        f"{at['b1_expand']}–{at['b1_shrink']}).</li></ul>"
        + _p(f"<b>The table's size along the way:</b> <code>“{esc(text)}”</code> → <code>{_shape(ids.shape)}</code> → "
             f"<code>{size}</code> → stays <code>{size}</code> through every block → <code>{logits_shape}</code> → "
             "one word.")
        + _p('Afterwards: how these weights are learned in <a href="training_steps.html">training, step by step</a>, '
             'and how the model writes efficiently in <a href="inference_steps.html">inference with a KV cache</a>.')
        + _note("Press <b>Next</b> to start. At every step, the <b>blue boxes</b> show where you are in all four "
                "drawings, finished parts of drawing A turn green, and the Next button names the step that comes next. "
                "You can also click any box in a drawing to jump to its step.")
    )
    lead = (
        "Start with the overview, then press <b>Next ▶</b>. Drawing A is the whole model; B, C and D zoom into a "
        "block, into attention and into feed-forward. The blue boxes show where the current step happens."
    )
    return st.render(title=f"Step by step through a transformer: “{text}”", lead=lead, groups=groups, drawings=arch,
                     overview_title="The whole transformer at a glance", overview=overview,
                     legend=_legend(n, width), words=words)


def _kv_legend() -> str:
    return (
        '<div class="legend"><span>Cache squares:</span>'
        '<span><span class="sw" style="border:1.5px dashed #c4ccd4"></span>empty</span>'
        '<span><span class="sw" style="background:#0969da;border-color:#0969da"></span>added now</span>'
        '<span><span class="sw" style="background:#dafbe1;border-color:#4ac26b"></span>stored</span>'
        '<span><span class="sw" style="outline:2px solid #0969da;outline-offset:1px"></span>read now</span>'
        "<span>· Tables:</span>"
        '<span><span class="sw" style="background:#b2182b"></span>positive</span>'
        '<span><span class="sw" style="background:#2166ac"></span>negative</span>'
        '<span><span class="sw" style="background:#08306b"></span>high percentage</span>'
        '<span><span class="sw" style="border:2px solid #1a7f37"></span>row just added</span></div>'
    )


def inference_html(model: TinyTransformer, text: str, *, max_new_tokens: int = 4, trained: bool = True) -> str:
    """Writing with a KV cache: one prefill pass over the prompt, then one row per new word.

    Uses a fresh cache; `model` itself does not change. `trained` only changes the wording of the overview.
    """
    ids = encode(text)
    words = [VOCAB[i] for i in ids]
    n = len(ids)
    max_length = len(model.position_embeddings)
    if n >= max_length:
        raise ValueError(f"Leave room for a new word: the model has {max_length} positions.")
    cache = model.new_cache()
    prefill = model.forward(ids, cache)
    picks = [int(prefill.probabilities[-1].argmax())]
    runs: list[ForwardTrace] = []
    while not runs or (VOCAB[picks[-1]] != "<eos>" and len(picks) < max_new_tokens and cache.length < max_length):
        runs.append(model.forward(np.array([picks[-1]]), cache))
        picks.append(int(runs[-1].probabilities[-1].argmax()))
    fed = [*words, *(VOCAB[p] for p in picks[:-1])]
    new, first = fed[n], runs[0]
    cached = fed[:n + 1]
    full = model.forward(np.array([*ids, picks[0]]))
    width = model.token_embeddings.shape[1]
    n_blocks = len(model.blocks)
    n_heads, _, d = model.blocks[0].attention.w_k.shape
    ff = model.blocks[0].w_in.shape[1]
    root = float(np.sqrt(d))
    vocab = len(VOCAB)
    per_word = 2 * n_blocks * n_heads * d
    b0, pre0 = first.blocks[0], prefill.blocks[0]
    st = _Stepper()
    add, at = st.add, st.at
    gen = "A · writing, one word per step"
    dec1 = (gen, f"decode 1: “{new}”")
    dec1_b1 = (*dec1, "block 1")
    every = (*dec1_b1, "C · every head")

    add("prefill", "Prefill", (gen, "prefill"), f"Prefill: run the prompt once, all {n} words together",
        f"{_shape((n, width))} through every block · cache: 0 → {n} words",
        _p(f"Writing starts with one ordinary forward pass over the whole prompt, just like the "
           f'<a href="transformer_steps.html">step-by-step page</a>: a ({n}, {width}) table whose {n} rows are '
           "computed at the same time. The one new thing: in every block, every head <b>keeps the K and V it "
           "made</b>. Together they are the <b>KV cache</b>.")
        + flow(mat("x: the prompt", prefill.embeddings, words), op("block 1", "every head makes Q, K, V"),
               _lanes(group(mat("K → cache", hd.k, words, cell=SMALL), mat("V → cache", hd.v, words, cell=SMALL))
                      for hd in pre0.attention.heads))
        + (_p("Every later block does the same with its own weights, starting from the previous block's output.",
              "hint") if n_blocks > 1 else ""),
        f"cache = model.new_cache(); trace = model.forward(encode({text!r}), cache)")
    tables = "".join(
        f"<h4>Block {b + 1}</h4>"
        + _lanes(group(mat("K", hd.k, words, cell=SMALL), mat("V", hd.v, words, cell=SMALL))
                 for hd in prefill.blocks[b].attention.heads)
        for b in range(n_blocks))
    add("cache", "The cache", (gen, "prefill", "B · the KV cache"), "What the KV cache holds now",
        f"{n_blocks} blocks × {n_heads} heads × K and V, each {_shape((n, d))}",
        _p(f"One K table and one V table for every head of every block, with <b>one row per word</b> so far. That is "
           f"{n_blocks} × {n_heads} × 2 × {d} = <b>{per_word} numbers per word</b>, {per_word * n} for the prompt. In "
           "drawing B, these are the green squares.")
        + tables
        + _note("<b>Why not Q?</b> A word's query is only used to work out that word's own row, and that row is "
                "finished. Every future word will compare <i>its own</i> query with these keys and mix these values, "
                "so K and V are all that is worth keeping."),
        "cache.layers[b].keys[h], cache.layers[b].values[h]")
    p0 = prefill.probabilities[-1]
    first_word = VOCAB[picks[0]]
    temperatures = "".join(f"<div><h4>Temperature {t:g}</h4>{bars_html(softmax(prefill.logits[-1] / t))}</div>"
                           for t in (0.5, 1, 2))
    add("first_pick", "Pick", (gen, "prefill", "last row → next word"), "Only the last row is needed to pick a word",
        f"last row of {_shape(prefill.logits.shape)} → {first_word}",
        _p("The prefill gives scores for every row, but writing only needs the <b>last</b> row: what comes after the "
           "whole prompt. (Servers often compute scores for the last row only.)")
        + flow(mat("Scores (logits)", prefill.logits, words, VOCAB, highlight_rows=[n - 1],
                   note=f"{n} positions × {vocab} words"),
               op("softmax", "last row"),
               mat("Probabilities", prefill.probabilities[-1:], words[-1:], VOCAB, kind="prob"))
        + _p(f"Taking the most likely word is <b>greedy</b> decoding: <b>{esc(first_word)}</b> ({p0.max():.0%}). Chat "
             "models usually <b>sample</b> instead: they draw a word at random with these probabilities, often after "
             "dividing the scores by a <b>temperature</b>. Below 1 the top word gets even more likely; above 1 the "
             "choice gets more varied:")
        + f'<div class="compare">{temperatures}</div>'
        + _p(f"This page uses greedy decoding, so the next word is <b>{esc(first_word)}</b>. Now the question of this "
             f"page: to find the word after it, do we run all {n + 1} words again?"),
        "next_id = trace.probabilities[-1].argmax()")
    add("d_embed", "New word in", (*dec1, "embed + position"), f"Only “{new}” goes in, at position {n}",
        f"1 token → {_shape((1, width))}",
        _p(f"Here is the answer: from now on, <b>only the newest word goes into the model</b>. Its table has 1 row "
           f"instead of {n + 1}. It gets the word vector of {_quote(new)} plus the position vector of <b>position "
           f"{n}</b>, because {n} words are already in the cache. Position 0 would tell the model that {_quote(new)} "
           "is the first word.")
        + flow(mat(f"Word vector (row {picks[0]})", first.token_vectors, [new]), op("+"),
               mat(f"Position vector {n}", first.position_vectors, [f"position {n}"]), op("="),
               mat("x: the new row", first.embeddings, [new]), same_scale=True)
        + (_note("The model already chose &lt;eos&gt;, the end of the text, so a real generator would stop here. "
                 "This page feeds it in anyway, to show one decode step.") if first_word == "<eos>" else ""),
        "trace = model.forward(np.array([next_id]), cache)   # positions continue at cache.length")
    add("d_qkv", "q k v", (*every, "make q, k, v"), "Block 1: every head makes q, k and v for this one row",
        f"{_shape((1, width))} → each head: q, k, v {_shape((1, d))}",
        _p(f"Normalize the row, then every head multiplies it by its own W_Q, W_K and W_V, as always, but for a single "
           f"row: (1, {width}) × ({width}, {d}) → (1, {d}). The words in the cache are not processed again.")
        + flow(mat("x_norm: the new row", b0.normalized, [new]), op("→", "to every head"),
               _lanes(group(mat("q", hd.q, [new], cell=SMALL), mat("k", hd.k[-1:], [new], cell=SMALL),
                            mat("v", hd.v[-1:], [new], cell=SMALL)) for hd in b0.attention.heads)),
        "trace.blocks[0].attention.heads[h].q")
    add("d_append", "Add to cache", (*every, "add k, v to the cache"), f"Add k and v to the cache: {n} → {n + 1} rows",
        f"K, V: {_shape((n, d))} → {_shape((n + 1, d))} in every head",
        _p("This is how the cache grows: every head adds its new k as one more row of its K table, and its new v as "
           "one more row of its V table. Nothing already stored changes, and q is not stored.")
        + _lanes(flow(mat("K cache", old.k, words, cell=SMALL), op("+"), mat("k", hd.k[-1:], [new], cell=SMALL),
                      op("="), mat("K cache now", hd.k, cached, new_rows=[n], cell=SMALL), same_scale=True)
                 + flow(mat("V cache", old.v, words, cell=SMALL), op("+"), mat("v", hd.v[-1:], [new], cell=SMALL),
                        op("="), mat("V cache now", hd.v, cached, new_rows=[n], cell=SMALL), same_scale=True)
                 for old, hd in zip(pre0.attention.heads, b0.attention.heads)),
        f"cache.layers[0].keys[h].shape   # ({n + 1}, {d}) now")
    head0 = b0.attention.heads[0]
    dots = "<br>".join(
        f"q({esc(new)})·k({esc(w)}) = " + " + ".join(f"({_num(x)}×{_num(y)})" for x, y in zip(head0.q[0], head0.k[j]))
        + f" ≈ {_num(float(head0.q[0] @ head0.k[j]), 3)} → ÷ {root:g} = <b>{_num(float(head0.scores[0, j]), 3)}</b>"
        for j, w in enumerate(cached))
    add("d_scores", "q · Kᵀ", (*every, "q · Kᵀ"), f"Compare {new}'s q with every key in the cache",
        f"q {_shape((1, d))} · K {_shape((n + 1, d))}ᵀ → scores {_shape((1, n + 1))}",
        _p(f"The new word's query is compared with all {n + 1} keys in the cache, {n} old ones and its own: one row of "
           f"{n + 1} scores. <b>No mask is needed</b>: everything in the cache comes before {_quote(new)}, and it may "
           "look at itself.")
        + f'<div class="calc"><span class="hint">Worked out for head 0:</span><br>{dots}</div>'
        + _lanes(flow(mat("q", hd.q, [new], cell=SMALL), op("·"),
                      mat("K cache", hd.k, cached, new_rows=[n], cell=SMALL), op(f"÷ {root:g}"),
                      mat("Scores", hd.scores, [new], cached, cell=SMALL, note="one row: the new word"))
                 for hd in b0.attention.heads)
        + _p(f"These are exactly the numbers in the <b>last row</b> of the ({n + 1}, {n + 1}) grid you would get by "
             f"running all {n + 1} words again. The other {n} rows of that grid would come out the same as in the "
             "prefill, so they are not computed again.", "hint"),
        "trace.blocks[0].attention.heads[h].scores")
    add("d_mix", "Softmax, × V", (*every, "softmax, × V"), "Softmax, then mix every value in the cache",
        f"scores {_shape((1, n + 1))} → weights → × V {_shape((n + 1, d))} → {_shape((1, d))}",
        _p("Softmax turns the scores into percentages, and they mix all the V rows in the cache, old and new. This is "
           "how the new word collects information from every earlier word without running them again.")
        + mix_html(head0.weights, head0.v, cached, 0)
        + _lanes(flow(mat("Weights", hd.weights, [new], cached, kind="prob", cell=SMALL), op("×"),
                      mat("V cache", hd.v, cached, new_rows=[n], cell=SMALL), op("="),
                      mat(f"Head {h} output", hd.context, [new], head=h, cell=SMALL))
                 for h, hd in enumerate(b0.attention.heads)),
        "trace.blocks[0].attention.heads[h].weights")
    add("d_rest", "Rest of block 1", (*dec1_b1, "glue, W_o, add, feed-forward, add"), "Finish block 1 for this one row",
        f"{n_heads} × {_shape((1, d))} → {_shape((1, width))}",
        _p("Everything after attention works on each row on its own, so a single row is all it needs: glue the heads, "
           "multiply by W_o, add back, normalize, feed-forward, add back.")
        + flow(mat("Glued", b0.attention.joined, [new], head_columns=n_heads), op("× W_o"),
               mat("Attention update", b0.attention.output, [new]), op("+ x"),
               mat("After attention", b0.after_attention, [new]))
        + flow(mat("After attention", b0.after_attention, [new]), op("feed-forward", f"{width} → {ff} → {width}"),
               mat("Feed-forward update", b0.ff_output, [new]), op("+"), mat("Block 1 output", b0.output, [new])),
        "trace.blocks[0].output")
    for b in range(2, n_blocks + 1):
        later_block = first.blocks[b - 1]
        add(f"d_block{b}", f"Block {b}", (*dec1, f"block {b}"), f"Block {b}: the same, with block {b}'s own cache",
            f"{_shape((1, width))} → {_shape((1, width))} · block {b}'s cache: {n} → {n + 1} rows",
            _p(f"Block {b} repeats steps {at['d_qkv']}–{at['d_rest']} with its own weights and <b>its own cache</b>: "
               f"its heads make q, k and v for the new row from block {b - 1}'s output, add k and v to their K and V "
               "tables, and read all of them.")
            + _lanes(flow(mat("K cache now", hd.k, cached, new_rows=[n], cell=SMALL), op("q ·"),
                          mat("Weights", hd.weights, [new], cached, kind="prob", cell=SMALL), op("× V"),
                          mat(f"Head {h} output", hd.context, [new], head=h, cell=SMALL))
                     for h, hd in enumerate(later_block.attention.heads))
            + flow(mat(f"Block {b - 1} output", first.blocks[b - 2].output, [new]), op(f"block {b}"),
                   mat(f"Block {b} output", later_block.output, [new])),
            f"cache.layers[{b - 1}].keys[h]")
    p1 = first.probabilities[0]
    second_word = VOCAB[picks[1]]
    add("d_pick", "Next word", (*dec1, "scores → next word"), "One row of scores, one new word",
        f"{_shape((1, width))} → scores {_shape((1, vocab))} → {second_word}",
        _p(f"Normalize, multiply by W_vocab, softmax: one row of {vocab} probabilities. The most likely word is "
           f"<b>{esc(second_word)}</b> ({p1.max():.0%}).")
        + flow(mat("Final row", first.hidden, [new]), op("× W_vocab"), mat("Scores", first.logits, [new], VOCAB),
               op("softmax"), mat("Probabilities", first.probabilities, [new], VOCAB, kind="prob"))
        + bars_html(p1)
        + (_note("&lt;eos&gt; means the end of the text, so writing stops here.") if second_word == "<eos>" else
           _p(f"{_quote(second_word)} goes in next, at position {n + 1}, and the cache grows to {n + 2} rows.")),
        "VOCAB[trace.probabilities[-1].argmax()]")
    full_head = full.blocks[0].attention.heads[0]
    logit_gap = float(np.abs(full.logits[-1] - first.logits[0]).max())
    row_gap = float(np.abs(full_head.weights[:n, :n] - pre0.attention.heads[0].weights).max())
    add("d_check", "Check", (*dec1, "check"), f"Check: the same as running all {n + 1} words again",
        f"cached {_shape((1, n + 1))} row = last row of the full {_shape((n + 1, n + 1))} grid",
        _p(f"To be sure, run all {n + 1} words again without a cache and compare block 1, head 0:")
        + flow(mat(f"Without a cache: all {n + 1} rows", full_head.weights, cached, cached, kind="prob",
                   hidden=np.isneginf(full_head.masked_scores), highlight_rows=[n], cell=SMALL,
                   note=f"rows 0–{n - 1} repeat the prefill"),
               op("last row"),
               mat("With the cache: 1 row", head0.weights, [new], cached, kind="prob", cell=SMALL))
        + _table(["", "without a cache", "with the KV cache"], [
            ["rows that go through every block", n + 1, 1],
            ["attention scores per head", f"{n + 1} × {n + 1} = {(n + 1) ** 2}", f"1 × {n + 1} = {n + 1}"],
            ["largest difference in the final scores", "", _tiny(logit_gap)],
        ])
        + _p(f"The first {n} rows of the full grid repeat the prefill exactly (largest difference: {_tiny(row_gap)}), "
             "and its last row equals the cached row. Same answer, a fraction of the work."),
        "np.allclose(model.forward(all_ids).logits[-1], trace.logits[-1])   # True")
    for i, run in enumerate(runs[1:], start=2):
        word, position = fed[n + i - 1], n + i - 1
        head = run.blocks[0].attention.heads[0]
        nxt = VOCAB[picks[i]]
        add(f"decode{i}", f"Decode {i}", (gen, f"decode {i}: “{word}”"),
            f"Decode {i}: only “{word}” goes in, at position {position}",
            f"{_shape((1, width))} · cache: {position} → {position + 1} rows · next: {nxt}",
            _p(f"The same steps as decode 1 ({at['d_embed']}–{at['d_pick']}), again for a single row: every head adds one "
               f"row to its K and V and reads all {position + 1}.")
            + flow(mat("x: the new row", run.embeddings, [word]), op("block 1, head 0"),
                   mat("K cache now", head.k, fed[:position + 1], new_rows=[position], cell=SMALL), op("q ·"),
                   mat("Weights", head.weights, [word], fed[:position + 1], kind="prob", cell=SMALL))
            + bars_html(run.probabilities[0]),
            "trace = model.forward(np.array([next_id]), cache)")
    timeline = [["prefill", esc(text), _shape((n, width)), f"0 → {n}", esc(VOCAB[picks[0]])]]
    timeline += [[f"decode {i}", esc(fed[n + i - 1]), _shape((1, width)), f"{n + i - 1} → {n + i}", esc(VOCAB[picks[i]])]
                 for i in range(1, len(runs) + 1)]
    prompt_words, new_words = 100, 100
    rows_without = new_words * prompt_words + new_words * (new_words - 1) // 2
    rows_with = prompt_words + new_words - 1
    add("savings", "Savings", ("summary",), "What the KV cache saves, and what it costs", "less computing, more memory",
        _p("This run, step by step:")
        + _table(["step", "goes in", "table", "cache rows", "next word"], timeline)
        + _p("<b>Computing.</b> Without a cache, every new word needs a pass over all the words so far. With a cache, "
             "every word after the prompt is a single row. For a longer text:")
        + _table(["", "without a cache", "with a KV cache"],
                 [[f"{prompt_words}-word prompt, {new_words} new words: rows through the model", f"{rows_without:,}",
                   f"{rows_with:,}"]])
        + _p("<b>Memory.</b> The price is storage: a k and a v for every word, in every head of every block.")
        + _table(["model", "numbers kept per word", "per word, at 16 bits", "a full context"], [
            ["this tiny model", f"2 × {n_blocks} × {n_heads} × {d} = {per_word}", f"{per_word * 2} bytes",
             f"{max_length} words: {per_word * 2 * max_length:,} bytes"],
            ["GPT-2 small", "2 × 12 × 12 × 64 = 18,432", "36 KB", "1,024 words: 36 MB"],
            ["GPT-3", "2 × 96 × 96 × 128 = 2,359,296", "4.5 MB", "2,048 words: 9 GB"],
        ])
        + _p("That is why long chats need a lot of GPU memory, and why many newer models let several heads share one K "
             "and V (multi-query or grouped-query attention) to shrink the cache.", "hint"),
        "cache.length")

    # Drawings A-C
    width_row = _shape((1, width))
    decode1 = (
        f'<div class="lp"><div class="lpt">Decode 1: only “{esc(new)}” goes in</div>'
        + st.box(f"Embed + position {n}", [at["d_embed"]], done=True) + _dn(width_row)
        + st.box("Block 1: read the cache, add a row", range(at["d_qkv"], at["d_rest"] + 1), zoom="C", done=True)
        + _dn(width_row)
        + "".join(st.box(f"Block {b}: the same, own cache", [at[f"d_block{b}"]], done=True) + _dn(width_row)
                  for b in range(2, n_blocks + 1))
        + st.box("Scores → next word", [at["d_pick"]], done=True) + _dn(f"next: {second_word}")
        + st.box("Check: same as rerunning all", [at["d_check"]], done=True)
        + "</div>"
    )
    stop = ("stop at &lt;eos&gt;" if VOCAB[picks[-1]] == "<eos>" else
            f"next: {esc(VOCAB[picks[-1]])}, and so on")
    drawing_a = (
        '<div class="az"><h5><i class="zl">A</i>Writing, one word per step</h5><div class="sub">top to bottom</div>'
        f'<div class="pill">prompt “{esc(text)}”</div>{_dn()}'
        + st.box(f"Prefill: all {n} words at once", [at["prefill"], at["cache"], at["first_pick"]], done=True)
        + _dn(f"cache: {n} words · next: {first_word}")
        + decode1
        + "".join(_dn() + st.box(f"Decode {i}: only “{fed[n + i - 1]}”", [at[f"decode{i}"]], done=True)
                  for i in range(2, len(runs) + 1))
        + _dn() + f'<div class="pill">{stop}</div>' + '<div class="gap"></div>'
        + st.box("What the cache saves", [at["savings"]], done=True)
        + "</div>"
    )
    columns = n + len(runs)

    def added(b: int, j: int) -> int:
        if j < n:
            return at["prefill"]
        if j == n:
            return at["d_append"] if b == 0 else at[f"d_block{b + 1}"]
        return at[f"decode{j - n + 1}"]

    def read(b: int, j: int) -> list[int]:
        steps = []
        if j <= n:
            steps += [at["d_scores"], at["d_mix"]] if b == 0 else [at[f"d_block{b + 1}"]]
        return steps + [at[f"decode{i}"] for i in range(2, len(runs) + 1) if j <= n + i - 1]

    grid = '<div></div>' + "".join(f'<div class="kh">{j}<br>{esc(fed[j])}</div>' for j in range(columns))
    for b in range(n_blocks):
        if b:
            grid += '<div class="kb"></div>'
        for h in range(n_heads):
            grid += f'<div class="kl">block {b + 1} · head {h}</div>' + "".join(
                st.cell("K V", added(b, j), read(b, j),
                        tip=f"k and v of “{fed[j]}” in block {b + 1}, head {h}: stored in step {added(b, j)}")
                for j in range(columns))
    drawing_b = (
        '<div class="az kvz"><h5><i class="zl">B</i>The KV cache</h5>'
        f'<div class="sub">One column per word, one row per head. A square holds that word\'s k and v ({d} + {d} '
        "numbers). The empty squares fill up as you press Next.</div>"
        f'<div class="kvg" style="grid-template-columns:auto repeat({columns}, 30px)">{grid}</div></div>'
    )
    dq, da, ds, dm, dr = (at[k] for k in ("d_qkv", "d_append", "d_scores", "d_mix", "d_rest"))
    later = [at[f"d_block{b}"] for b in range(2, n_blocks + 1)]

    def place(row: int, column: int, span: int = 1) -> str:
        return f"grid-row:{row};grid-column:{column} / span {span}"

    drawing_c = (
        '<div class="az wide"><h5><i class="zl">C</i>One head, one new word</h5>'
        '<div class="sub">What every head does in a decode step, all at the same time.</div>'
        f'<div class="pill">the new row, normalized {width_row}</div>{_dn()}<div class="dgrid">'
        + st.box("q", [dq], [ds, *later], cls="mini", numbers=False, style=place(1, 1),
                 tip=f"Step {dq}: make q; it is used in step {ds} and never stored")
        + st.box("k", [dq], [da, *later], cls="mini", numbers=False, style=place(1, 2),
                 tip=f"Step {dq}: make k; it goes into the cache in step {da}")
        + st.box("v", [dq], [da, *later], cls="mini", numbers=False, style=place(1, 3),
                 tip=f"Step {dq}: make v; it goes into the cache in step {da}")
        + f'<div class="vr c{ds}" style="grid-row:2 / 4;grid-column:1" title="q goes straight to the scores"></div>'
        + f'<div class="dn" style="{place(2, 2)}">↓ add</div><div class="dn" style="{place(2, 3)}">↓ add</div>'
        + st.box(f"K {n}→{n + 1}", [da], [ds, *later], numbers=False, style=place(3, 2),
                 tip=f"Step {da}: the K cache grows to {n + 1} rows; read in step {ds}")
        + st.box(f"V {n}→{n + 1}", [da], [dm, *later], numbers=False, style=place(3, 3),
                 tip=f"Step {da}: the V cache grows to {n + 1} rows; read in step {dm}")
        + f'<div class="vr c{dm}" style="grid-row:4 / 8;grid-column:3" title="V waits"></div>'
        + st.box(f"q·Kᵀ ÷ {root:g}", [ds], later, style=place(4, 1, 2))
        + f'<div class="dn" style="{place(5, 1, 2)}">↓ {_shape((1, n + 1))}</div>'
        + st.box("Softmax", [dm], later, style=place(6, 1, 2))
        + f'<div class="dn" style="{place(7, 1, 2)}">↓</div>'
        + st.box("× V", [dm], later, style=place(8, 1, 3))
        + "</div>" + _dn(_shape((1, d)))
        + st.box("Glue, W_o, feed-forward", [dr], later) + _dn()
        + f'<div class="pill">block output {width_row}</div></div>'
    )
    arch = f'<div class="arch">{drawing_a}{drawing_b}{drawing_c}</div>'
    generated = " ".join(VOCAB[p] for p in picks)
    weights_line = (
        'Its weights come from <a href="training_steps.html">training</a>, so the words make sense.' if trained else
        "Its weights are random, so the words make no sense yet; the cache works exactly the same way."
    )
    overview = (
        _note("<b>Do we feed all the words again, or only the last one?</b> Only the last one, as long as we keep a "
              "<b>KV cache</b>. The new word still needs every earlier word: its query is compared with their keys, "
              "and their values are mixed into its row. But those keys and values never change, because no word may "
              "look at later words. So the model stores them once and, at every step, feeds in only the newest word. "
              "The prediction is exactly the same as running everything again. Without the cache, the newest word "
              "alone would not be enough: it would have nothing to look at.")
        + "<ul>"
        f"<li><b>A · Writing, one word per step.</b> <b>Prefill</b> runs the whole prompt in one pass, all rows at "
        f"once; it fills the cache and picks the first new word (steps {at['prefill']}–{at['first_pick']}). Then "
        "every <b>decode</b> step sends a single row through the model.</li>"
        f"<li><b>B · The KV cache.</b> One column per word, one row per head. A square holds that word's k and v for "
        f"that head. The prefill fills the first {n} columns at once; every decode step adds one column.</li>"
        "<li><b>C · One head during a decode step.</b> Only the new word makes q, k and v. Its k and v go into the "
        "cache; its q is compared with every key in the cache, and the percentages mix every value in the cache.</li>"
        "</ul>"
        + _p(f"<b>Shapes during a decode step:</b> the table is (1, {width}) instead of ({n + 1}, {width}), and each "
             f"attention row is (1, {n + 1}) instead of a ({n + 1}, {n + 1}) grid.")
        + _p(f"Here the model writes <code>{esc(text)}</code> → <b>{esc(generated)}</b>. {weights_line}")
        + _note("Press <b>Next</b> to start. Blue = the current step; green = stored or done; a blue outline = being "
                "read. You can also click any box or square in the drawings to jump to its step.")
    )
    groups: list[tuple[str, Iterable[int]]] = [
        ("start", [0]),
        ("prefill", range(at["prefill"], at["first_pick"] + 1)),
        (f"decode 1 · “{new}”", range(at["d_embed"], at["d_check"] + 1)),
        *((f"decode {i}", [at[f"decode{i}"]]) for i in range(2, len(runs) + 1)),
        ("summary", [at["savings"]]),
    ]
    lead = ("How a trained transformer writes: one pass over the prompt, then one row per new word, reusing every "
            "earlier word's keys and values from the KV cache. Start with the overview, then press <b>Next ▶</b>.")
    return st.render(title=f"Inference with a KV cache: “{text}”", lead=lead, groups=groups, drawings=arch,
                     overview_title="Do we feed all the words again, or only the last one?", overview=overview,
                     legend=_kv_legend())


def _train_legend() -> str:
    return (
        '<div class="legend"><span>Drawings:</span>'
        '<span><span class="sw" style="background:#0969da;border-color:#0969da"></span>forward / current step</span>'
        '<span><span class="sw" style="background:#bc4c00;border-color:#bc4c00"></span>backward: gradients</span>'
        '<span><span class="sw" style="background:#dafbe1;border-color:#4ac26b"></span>done or updated</span>'
        "<span>· Tables:</span>"
        '<span><span class="sw" style="background:#b2182b"></span>positive</span>'
        '<span><span class="sw" style="background:#2166ac"></span>negative</span>'
        '<span><span class="sw" style="background:#08306b"></span>high percentage</span>'
        '<span><span class="sw" style="border:2px solid #1a7f37"></span>the right answer</span></div>'
    )


def _answer_counts(sentences: Sequence[str]) -> tuple[list[tuple[tuple[int, ...], int]], Counter, Counter]:
    """Every (prefix, next token) lesson in the sentences, and how often each prefix and pair occurs."""
    lessons: list[tuple[tuple[int, ...], int]] = []
    prefixes: Counter[tuple[int, ...]] = Counter()
    pairs: Counter[tuple[tuple[int, ...], int]] = Counter()
    for sentence in sentences:
        ids = [int(i) for i in encode(sentence)]
        for t in range(1, len(ids)):
            prefix = tuple(ids[:t])
            lessons.append((prefix, ids[t]))
            prefixes[prefix] += 1
            pairs[prefix, ids[t]] += 1
    return lessons, prefixes, pairs


def _loss_chart(history: Sequence[float], floor: float, width: int = 480, height: int = 200) -> str:
    """The loss before every training step, as a small SVG line chart."""
    left, right, top, bottom = 44, 14, 12, 34
    w, h = width - left - right, height - top - bottom
    hi = float(np.ceil(max(history) * 2) / 2)
    last = max(len(history) - 1, 1)

    def px(i: float) -> float:
        return left + i * w / last

    def py(v: float) -> float:
        return top + (1 - v / hi) * h

    grid = "".join(
        f'<line x1="{left}" y1="{py(t):.1f}" x2="{left + w}" y2="{py(t):.1f}" stroke="#eaeef2"/>'
        f'<text x="{left - 6}" y="{py(t) + 3.5:.1f}" text-anchor="end">{t:g}</text>'
        for t in np.arange(0, hi + 1e-9, 0.5))
    ticks = "".join(f'<text x="{px(i):.1f}" y="{top + h + 15}" text-anchor="middle">{i}</text>'
                    for i in sorted({0, last // 2, last}))
    points = " ".join(f"{px(i):.1f},{py(v):.1f}" for i, v in enumerate(history))
    return (
        f'<svg class="chart" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
        f'height="{height}" font-family="{_SANS}" font-size="10.5" fill="#57606a">{grid}{ticks}'
        f'<line x1="{left}" y1="{py(floor):.1f}" x2="{left + w}" y2="{py(floor):.1f}" stroke="#bc4c00" '
        f'stroke-dasharray="4 3"/><text x="{left + w}" y="{py(floor) - 5:.1f}" text-anchor="end" fill="#bc4c00">'
        f"lowest possible: {floor:.3f}</text>"
        f'<polyline points="{points}" fill="none" stroke="#0969da" stroke-width="2"/>'
        f'<text x="{left + w / 2:.1f}" y="{height - 4}" text-anchor="middle">training step</text>'
        f'<text x="12" y="{top + h / 2:.1f}" text-anchor="middle" transform="rotate(-90 12 {top + h / 2:.1f})">'
        "loss</text></svg>"
    )


def training_html(model: TinyTransformer, sentence: str = EXAMPLES[0], *, sentences: Sequence[str] = EXAMPLES,
                  steps: int = 200, learning_rate: float = 0.5) -> str:
    """One training step in detail (forward, loss, backward, update), then the training loop and what it changed.

    Works on copies, so `model` itself does not change.
    """
    ids = encode(sentence)
    if len(ids) < 2:
        raise ValueError("A training sentence needs at least two tokens.")
    inputs, targets = ids[:-1], ids[1:]
    in_words, out_words = [VOCAB[i] for i in inputs], [VOCAB[i] for i in targets]
    t_rows = len(inputs)
    before = copy.deepcopy(model)
    trace = before.forward(inputs)
    losses = next_token_loss(trace, targets)
    grads = backward(before, trace, targets)
    stepped = copy.deepcopy(before)
    for name, w in stepped.parameters().items():
        w -= learning_rate * grads.weights[name]
    stepped_p = stepped.forward(inputs).probabilities
    trained = copy.deepcopy(model)
    history = train(trained, tuple(sentences), steps, learning_rate)
    lessons, prefixes, pairs = _answer_counts(sentences)
    floor = float(np.mean([-np.log(pairs[lesson] / prefixes[lesson[0]]) for lesson in lessons]))
    width = model.token_embeddings.shape[1]
    n_blocks = len(model.blocks)
    n_heads, _, d = model.blocks[0].attention.w_k.shape
    vocab = len(VOCAB)
    n_params = sum(w.size for w in model.parameters().values())
    right = [(i, int(t)) for i, t in enumerate(targets)]
    numbers = iter("①②③④⑤⑥⑦⑧⑨⑩")
    st = _Stepper()
    add, at = st.add, st.at
    loop = "A · the training loop"
    back = (loop, "backward pass")

    rows = [[str(i), esc(" ".join(in_words[:i + 1])), f"<b>{esc(w)}</b>"] for i, w in enumerate(out_words)]
    add("shift", "Shift", (loop, "questions and answers"), "Questions and answers: shift the sentence by one",
        f"{len(ids)} tokens → input {_shape(inputs.shape)} + targets {_shape(targets.shape)}",
        _p("Training needs examples with the right answers. For a language model, <b>the text is its own answer "
           "key</b>: every word is the right answer for the words before it. So shift the sentence by one. The "
           "<b>input</b> is every token but the last; the <b>targets</b> are every token but the first.")
        + flow(chips(VOCAB[i] for i in ids), op("shift by one"), chips(in_words), op("must predict"), chips(out_words))
        + _table(["row", "the row sees", "right answer (target)"], rows)
        + _p(f"One sentence is {t_rows} lessons at once, and nobody had to label anything. That is why language "
             "models can learn from huge amounts of plain text.", "hint"),
        "inputs, targets = ids[:-1], ids[1:]")
    add("forward", "Forward", (loop, "forward pass", "B · top to bottom"), f"Forward pass: all {t_rows} rows at once",
        f"{_shape(inputs.shape)} → probabilities {_shape(trace.probabilities.shape)}",
        _p('Run the input through the model, exactly as on the <a href="transformer_steps.html">step-by-step '
           "page</a>. Every row gets the <b>true</b> earlier words, never the model's own guesses; this is called "
           f"<b>teacher forcing</b>. Because of the mask, row i sees only words 0…i, so all {t_rows} lessons are "
           "computed together, in one pass.")
        + flow(mat("x: the input rows", trace.embeddings, in_words), op("blocks, W_vocab, softmax"),
               mat("Probabilities", trace.probabilities, in_words, VOCAB, kind="prob", cells=right,
                   note="green box = the right answer"))
        + _p("The weights are still random, so the right answers get low probabilities.", "hint"),
        "trace = model.forward(inputs)")
    loss_rows = [[str(i), esc(" ".join(in_words[:i + 1])), esc(w), _pbar(float(trace.probabilities[i, t])),
                  f"{losses[i]:.2f}"] for i, (w, t) in enumerate(zip(out_words, targets))]
    loss_rows.append(["", "", "", "<b>average = the loss</b>", f"<b>{losses.mean():.2f}</b>"])
    add("loss", "Loss", (loop, "loss"), "Loss: how wrong is each row?",
        f"{_shape(trace.probabilities.shape)} → one number: {losses.mean():.2f}",
        _p("For each row, look up the probability p it gave to the right answer. The row's loss is <b>−log p</b>: 0 "
           "when p is 100%, and the bigger, the more surprised the model is. The training loss is the average over "
           "all rows. It is called <b>cross-entropy</b>.")
        + _table(["row", "sees", "right answer", "p", "−log p"], loss_rows)
        + _p(f"Guessing evenly among all {vocab} words would give −log(1/{vocab}) = {np.log(vocab):.2f}. Training "
             "pushes this number down.", "hint"),
        "losses = next_token_loss(trace, targets); losses.mean()")
    add("d_scores", "Gradient at scores", (*back, "B · loss → softmax"), f"Backward {next(numbers)}: start at the scores",
        f"gradient at the scores {_shape(grads.logits.shape)}",
        _p("Now the real question: <b>how should each weight change to make the loss smaller?</b> The answer is its "
           "<b>gradient</b>: how much the loss goes up when that weight goes up a little. <b>Backpropagation</b> "
           "finds the gradient of every weight in one pass that walks <b>backward</b> through the model, applying "
           "the chain rule of calculus at every box.")
        + _p("It starts at the scores. For softmax followed by cross-entropy the gradient is simply <b>probabilities − "
             f"right answers</b>, divided by the {t_rows} rows: negative at the right word (push its score up), "
             "positive at every other word (push those down).")
        + flow(mat("Probabilities", trace.probabilities, in_words, VOCAB, kind="prob", cells=right, cell=SMALL),
               op("−"), mat("Right answers", np.eye(vocab)[targets], in_words, VOCAB, kind="prob", cells=right,
                            cell=SMALL),
               op(f"÷ {t_rows}"), mat("Gradient at the scores", grads.logits, in_words, VOCAB, cells=right, cell=SMALL)),
        "grads = backward(model, trace, targets); grads.logits")
    features = [str(i) for i in range(width)]
    add("d_vocab", "W_vocab", (*back, "B · W_vocab, normalize"), f"Backward {next(numbers)}: W_vocab and the final rows",
        f"W_vocab's gradient {_shape(model.w_vocab.shape)}, then the gradient at block {n_blocks}'s output "
        f"{_shape((t_rows, width))}",
        _p("The scores were made by <code>scores = rows · W_vocab</code>. The chain rule splits the gradient two ways:")
        + f"<ul><li><b>W_vocab's gradient</b> = rowsᵀ · (gradient at the scores): one number for each of its "
          f"{model.w_vocab.size} weights.</li><li>The <b>gradient at the rows</b> = (gradient at the scores) · "
          "W_vocabᵀ. It keeps flowing backward, first through the final normalization.</li></ul>"
        + flow(mat("Final rows (forward pass)", trace.hidden, in_words, cell=SMALL), op("ᵀ ·"),
               mat("Gradient at the scores", grads.logits, in_words, VOCAB, cell=SMALL), op("="),
               mat("W_vocab's gradient", grads.weights["w_vocab"], features, VOCAB, cell=SMALL,
                   note=f"{width} × {vocab} weights"))
        + flow(mat("Gradient at the final rows", grads.hidden, in_words), op("back through", "normalize"),
               mat(f"Gradient at block {n_blocks}'s output", grads.block_outputs[-1], in_words)),
        "grads.weights['w_vocab'], grads.block_outputs[-1]")
    for b in range(n_blocks, 0, -1):
        g_in = grads.block_outputs[b - 2] if b > 1 else grads.embeddings
        name = f"block{b}."
        block_weights = sum(grads.weights[name + w].size for w in ("w_q", "w_k", "w_v", "w_o", "w_in", "w_out"))
        add(f"d_block{b}", f"Block {b}", (*back, f"B · block {b}, bottom to top"),
            f"Backward {next(numbers)}: back through block {b}",
            f"gradient at block {b}'s output → at its input, and one for each of its {block_weights} weights",
            _p(f"The gradient goes through block {b} in <b>reverse order</b>: the second ⊕ add, the feed-forward "
               "network (W_out, ReLU, W_in), normalize, the first ⊕ add, attention (W_o, then in every head softmax, "
               "Q·Kᵀ and the Q, K and V projections), normalize. At every box, the chain rule turns the gradient at the "
               "box's output into the gradient at its input, and gives every weight inside it a gradient of the same "
               "shape.")
            + _p("The ⊕ add shortcuts also pass the gradient straight through. That is why gradients don't fade away "
                 "in deep stacks of blocks.", "hint")
            + flow(mat(f"Gradient at block {b}'s output", grads.block_outputs[b - 1], in_words),
                   op(f"back through block {b}"), mat(f"Gradient at block {b}'s input", g_in, in_words))
            + f"<h4>The gradients of block {b}'s weights</h4>"
            + _lanes(group(*(mat(f"{w.upper()}'s gradient", grads.weights[name + w][h], cell=SMALL,
                                 note=f"{width} × {d}") for w in ("w_q", "w_k", "w_v")))
                     for h in range(n_heads))
            + flow(mat("W_O's gradient", grads.weights[name + "w_o"], cell=SMALL),
                   mat("W_in's gradient", grads.weights[name + "w_in"], cell=SMALL),
                   mat("W_out's gradient", grads.weights[name + "w_out"], cell=SMALL)),
            f"grads.block_outputs[{b - 1}], grads.weights['block{b}.w_q']")
    seen = sorted({int(i) for i in inputs})
    add("d_embed", "Embeddings", (*back, "B · embedding + position"), f"Backward {next(numbers)}: into the embedding tables",
        f"gradient at the input rows {_shape((t_rows, width))} → rows {', '.join(map(str, seen))} of the embedding table",
        _p(f"The input rows were made by copying rows of the embedding table and adding position rows: x = E[ids] + "
           f"P[0:{t_rows}]. So each row's gradient flows back into the row it was copied from, and into its position "
           f"row. Only the words of this sentence ({', '.join(esc(VOCAB[i]) for i in seen)}) get a gradient; the other "
           f"{vocab - len(seen)} rows of E stay 0. Every word's vector is learned this way, a little each time the word "
           "appears.")
        + flow(mat("Gradient at the input rows", grads.embeddings, in_words), op("add into", "the rows they came from"),
               mat("Embedding table's gradient", grads.weights["token_embeddings"], VOCAB, highlight_rows=seen,
                   cell=SMALL))
        + flow(mat("Position table's gradient (first rows)", grads.weights["position_embeddings"][:t_rows + 2],
                   [f"position {i}" for i in range(t_rows + 2)], cell=SMALL,
                   note=f"rows {t_rows} and up stay 0: this sentence has {t_rows} positions")),
        "grads.weights['token_embeddings'], grads.weights['position_embeddings']")
    after_one = next_token_loss(stepped.forward(inputs), targets)
    update_rows = [[esc(" ".join(in_words[:i + 1])), esc(w), _pbar(float(trace.probabilities[i, t])),
                    _pbar(float(stepped_p[i, t]))] for i, (w, t) in enumerate(zip(out_words, targets))]
    add("update", "Update", (loop, "update"), "Update: every weight takes a small step downhill",
        f"all {n_params:,} weights change a little · loss {losses.mean():.2f} → {after_one.mean():.2f}",
        _p(f"Now change every weight at once: <b>new weight = old weight − learning rate × gradient</b>, here with a "
           f"learning rate of {learning_rate:g}. A weight with a positive gradient goes down a little, one with a "
           f"negative gradient goes up. This is <b>gradient descent</b>: every step moves all {n_params:,} numbers a "
           "little downhill on the loss.")
        + flow(mat("W_vocab before", before.w_vocab, features, VOCAB, cell=SMALL), op(f"− {learning_rate:g} ×"),
               mat("its gradient", grads.weights["w_vocab"], features, VOCAB, cell=SMALL), op("="),
               mat("W_vocab after", stepped.w_vocab, features, VOCAB, cell=SMALL))
        + _p(f"The same happens to the embeddings and to W_Q, W_K, W_V, W_O, W_in and W_out of every block. After this "
             f"single step, the loss of this sentence drops from {losses.mean():.3f} to {after_one.mean():.3f}:")
        + _table(["after", "right answer", "p before", "p after one step"], update_rows),
        "for name, w in model.parameters().items(): w -= learning_rate * grads.weights[name]")
    unsure = {}
    for prefix, count in prefixes.items():
        nexts = sorted({t for (p, t) in pairs if p == prefix})
        if len(nexts) > 1:
            unsure[prefix] = nexts
    if unsure:
        examples = "; ".join(f"after “{esc(' '.join(VOCAB[i] for i in p))}” the sentences continue with "
                             f"{', '.join(esc(VOCAB[t]) for t in nexts)}" for p, nexts in unsure.items())
        floor_text = (f"Some rows can't be sure: {examples}. The best possible guess there is how often each one "
                      f"follows, so the lowest possible loss on these sentences is <b>{floor:.3f}</b>, not 0. Training "
                      f"gets to {history[-1]:.3f}.")
    else:
        floor_text = f"Every prefix here has exactly one right answer, so the loss can get close to 0: {history[-1]:.3f}."
    add("loop", "Repeat", (loop, "repeat"), "Repeat: the training loop",
        f"loss {history[0]:.2f} → {history[-1]:.2f} in {steps} steps",
        _p(f"One step helps a little. Training repeats <b>forward → loss → backward → update</b>, here {steps} times, "
           f"starting again from the same random weights. Every step uses all {len(sentences)} sentences together, a "
           "<b>batch</b>, and adds up their gradients:")
        + chips(sentences)
        + _loss_chart(history, floor)
        + _p(floor_text)
        + _note("Real models are trained exactly like this, only much bigger: trillions of words of text, batches of "
                "millions of words, an optimizer such as Adam instead of plain gradient descent, and weeks on thousands "
                "of GPUs."),
        f"history = train(model, EXAMPLES, steps={steps}, learning_rate={learning_rate:g})")
    table_rows = []
    for s in sentences:
        sid_ = encode(s)
        p_before = model.forward(sid_[:-1]).probabilities
        p_after = trained.forward(sid_[:-1]).probabilities
        table_rows += [[esc(" ".join(VOCAB[x] for x in sid_[:i + 1])), esc(VOCAB[sid_[i + 1]]),
                        _pbar(float(p_before[i, sid_[i + 1]])), _pbar(float(p_after[i, sid_[i + 1]]))]
                       for i in range(len(sid_) - 1)]
    row = max(t_rows - 2, 0)
    detail = (f'<div class="compare"><div><h4>Before training</h4>{bars_html(model.forward(inputs).probabilities[row])}'
              f"</div><div><h4>After training</h4>{bars_html(trained.forward(inputs).probabilities[row])}</div></div>")
    add("predictions", "Predictions", ("results", "predictions"), "What it learned: the next word",
        "probability of the right next word: before → after training",
        _p(f"After “{esc(' '.join(in_words[:row + 1]))}”:") + detail
        + _p("And every lesson in the training sentences:")
        + _table(["after", "right answer", "before training", "after training"], table_rows),
        "trained.forward(inputs).probabilities")
    reader, source = 2, 1
    if all(len(encode(s)) > reader + 1 for s in sentences):
        def looks(m: TinyTransformer, b: int, h: int) -> float:
            return float(np.mean([m.forward(encode(s)[:-1]).blocks[b].attention.heads[h].weights[reader, source]
                                  for s in sentences]))

        b_best, h_best = max(((b, h) for b in range(n_blocks) for h in range(n_heads)),
                             key=lambda bh: looks(trained, *bh))
        w_before, w_after = looks(model, b_best, h_best), looks(trained, b_best, h_best)
        grids = "".join(
            flow(mat(f"Before training: “{esc(' '.join(VOCAB[x] for x in sid_[:-1]))}”",
                     model.forward(sid_[:-1]).blocks[b_best].attention.heads[h_best].weights,
                     [VOCAB[x] for x in sid_[:-1]], [VOCAB[x] for x in sid_[:-1]], kind="prob", highlight_rows=[reader],
                     hidden=~causal_mask(len(sid_) - 1), cell=SMALL),
                 op("training"),
                 mat("After training", trained.forward(sid_[:-1]).blocks[b_best].attention.heads[h_best].weights,
                     [VOCAB[x] for x in sid_[:-1]], [VOCAB[x] for x in sid_[:-1]], kind="prob", highlight_rows=[reader],
                     hidden=~causal_mask(len(sid_) - 1), cell=SMALL))
            for sid_ in (encode(s) for s in sentences))
        if w_after > w_before:
            add("attention", "Attention", ("results", "attention"), "What it learned: where a head looks",
                f"block {b_best + 1}, head {h_best}: row {reader} → word {source}: {w_before:.0%} → {w_after:.0%}",
                _p(f"To pick the word after “{esc(in_words[reader])}”, its row must find out which word came at position "
                   f"{source} (“{esc(in_words[source])}” here). Attention is the only way information moves between "
                   f"words, so some head has to look from row {reader} back to position {source}. Training made <b>block "
                   f"{b_best + 1}, head {h_best}</b> do it: averaged over the sentences, row {reader} now takes "
                   f"<b>{w_after:.0%}</b> from position {source} (before training: {w_before:.0%}).")
                + grids
                + _p("Nobody programmed this. The gradients nudged this head's W_Q and W_K until the query of row "
                     f"{reader} matched the key of position {source}, because that lowered the loss.", "hint"),
                f"trained.forward(inputs).blocks[{b_best}].attention.heads[{h_best}].weights")
    add("compare", "Training vs inference", ("results", "training vs inference"),
        "Training vs inference: the same model, used two ways", "same forward pass; training adds backward + update",
        _table(["", "Training", "Inference (writing)"], [
            ["Goal", "change the weights until the right next words get high probabilities",
             "use the finished weights to write new text"],
            ["Input", "real sentences, so the right answers are known", "a prompt, then the model's own words"],
            ["Rows per pass", "every position at once (teacher forcing)",
             "prefill: the whole prompt; then 1 new row per step"],
            ["Predictions used", "every row: one lesson per row", "only the last row"],
            ["After the forward pass", "loss → backward pass → update every weight", "pick a word → append it → repeat"],
            ["Weights", "change at every step", "never change"],
            ["KV cache", "not needed: the whole sentence is there at once",
             "keeps K and V, so each step needs a single row"],
        ])
        + _p('The forward pass is the same in both: the 26 steps of the <a href="transformer_steps.html">step-by-step '
             "page</a>. Training adds the backward pass and the update; inference adds the writing loop and the KV "
             'cache. <a href="inference_steps.html">See inference step by step →</a>'),
        "trained.forward(encode('the cat says')).probabilities[-1]")

    # Drawings
    backward_steps = [at["d_scores"], at["d_vocab"], *(at[f"d_block{b}"] for b in range(n_blocks, 0, -1)),
                      at["d_embed"]]
    results = [(k, label) for k, label in (("predictions", "Better predictions"),
                                           ("attention", "A head that learned where to look"),
                                           ("compare", "Training vs inference")) if k in at]
    drawing_a = (
        '<div class="az"><h5><i class="zl">A</i>The training loop</h5><div class="sub">top to bottom, then around '
        f'again</div><div class="pill">{len(sentences)} training sentences</div>{_dn()}'
        + st.box("Shift by one", [at["shift"]], done=True) + _dn("inputs + targets")
        + st.box("Forward pass", [at["forward"]], zoom="B", done=True) + _dn("probabilities")
        + st.box("Loss: −log p", [at["loss"]], done=True) + _dn("one number")
        + st.box("Backward pass", backward_steps, zoom="B", done=True) + _dn("a gradient per weight")
        + st.box("Update every weight", [at["update"]], done=True) + _dn()
        + st.box(f"↺ Repeat {steps} times", [at["loop"]], done=True)
        + '<div class="dn">after training</div>'
        + "".join(st.box(label, [at[k]], done=True) + '<div class="gap"></div>' for k, label in results)
        + "</div>"
    )
    fw, upd, ls, ds = at["forward"], at["update"], at["loss"], at["d_scores"]
    items = [f'<div class="pill">inputs “{esc(" ".join(in_words))}”</div>', _dn(),
             st.box("Embedding + position", [fw, at["d_embed"]], back=[at["d_embed"]], green=[upd],
                    target=at["d_embed"]),
             _dn(_shape((t_rows, width)))]
    for b in range(1, n_blocks + 1):
        items += [st.box(f"Block {b}", [fw, at[f"d_block{b}"]], back=[at[f"d_block{b}"]], green=[upd],
                         target=at[f"d_block{b}"]), _dn(_shape((t_rows, width)))]
    items += [st.box("Normalize + W_vocab", [fw, at["d_vocab"]], back=[at["d_vocab"]], green=[upd],
                     target=at["d_vocab"]),
              _dn(_shape((t_rows, vocab))),
              st.box("Softmax", [fw, ds], back=[ds], target=ds), _dn("vs. targets"),
              st.box("Loss", [ls, ds], back=[ds], target=ls)]
    drawing_b = (
        '<div class="az"><h5><i class="zl">B</i>Forward ↓, backward ↑</h5>'
        '<div class="sub">Forward: top to bottom (blue). Backward: the same boxes, bottom to top (orange). Update: '
        "every box with weights (green).</div>"
        f'<div class="tgrid">{"".join(items)}<div class="brail" style="grid-row:1 / {len(items) + 1}" '
        'title="the gradients flow back up"></div></div></div>'
    )
    arch = f'<div class="arch">{drawing_a}{drawing_b}</div>'
    overview = (
        _p("A transformer is used in two ways. <b>Training</b> changes its weights until it predicts real text well. "
           "<b>Inference</b> uses the finished weights to write new text. This page is about training; "
           '<a href="inference_steps.html">inference with a KV cache</a> has its own page.')
        + "<ul>"
        f"<li><b>A · The training loop.</b> Shift sentences by one to get questions and answers, run the forward pass, "
        f"measure the loss, run the backward pass, update every weight, and repeat (steps 1–{at['loop']}).</li>"
        f"<li><b>B · Forward ↓, backward ↑.</b> The forward pass goes top to bottom through the same boxes as on the "
        f'<a href="transformer_steps.html">step-by-step page</a> (blue). The backward pass goes bottom to top through '
        f"the same boxes in reverse (orange) and gives each of the model's <b>{n_params:,} weights</b> its gradient. "
        "Then every box with weights is updated (green).</li></ul>"
        + _note(f"Steps 1–{at['update']} do one training step on “{esc(sentence)}” in detail. Step {at['loop']} "
                f"repeats it {steps} times on all {len(sentences)} sentences. Steps {at['predictions']}–{st.count} show "
                "what changed. Press <b>Next</b> to start.")
    )
    groups: list[tuple[str, Iterable[int]]] = [
        ("start", [0]),
        ("one training step", range(at["shift"], at["update"] + 1)),
        ("repeat", [at["loop"]]),
        ("results", [at[k] for k, _ in results]),
    ]
    lead = ("How the weights are learned: forward pass, loss, backward pass, update, repeat. Start with the overview, "
            "then press <b>Next ▶</b>.")
    return st.render(title=f"Training a transformer, step by step: “{sentence}”", lead=lead, groups=groups,
                     drawings=arch, overview_title="Training at a glance", overview=overview, legend=_train_legend())


def _page(fragment: str, title: str) -> str:
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{esc(title)}</title></head>"
        f'<body style="margin:16px;background:#f6f8fa">{fragment}</body></html>'
    )


def save_page(fragment: str, path: str | Path, title: str) -> Path:
    """Write one of the HTML fragments above as a standalone page."""
    path = Path(path)
    path.write_text(_page(fragment, title), encoding="utf-8")
    return path


def save_steps(model: TinyTransformer, text: str, path: str | Path = "transformer_steps.html", *,
               trained_readout: bool = False) -> Path:
    """Write the forward-pass page as a standalone .html file; works without Jupyter."""
    return save_page(steps_html(model, text, trained_readout=trained_readout), path,
                     f"Transformer, step by step: {text}")


def show_steps(model: TinyTransformer, text: str, *, trained_readout: bool = False,
               save_to: str | Path | None = None) -> None:
    """Show the forward-pass page in a notebook; optionally also save it as a standalone .html page."""
    fragment = steps_html(model, text, trained_readout=trained_readout)
    if save_to is not None:
        save_page(fragment, save_to, f"Transformer, step by step: {text}")
    _display(fragment)


def show_training(model: TinyTransformer, sentence: str = EXAMPLES[0], *, save_to: str | Path | None = None,
                  **options) -> None:
    """Show the training page in a notebook (`model` does not change); optionally also save it."""
    fragment = training_html(model, sentence, **options)
    if save_to is not None:
        save_page(fragment, save_to, f"Training, step by step: {sentence}")
    _display(fragment)


def show_inference(model: TinyTransformer, text: str, *, save_to: str | Path | None = None, **options) -> None:
    """Show the KV-cache inference page in a notebook; optionally also save it."""
    fragment = inference_html(model, text, **options)
    if save_to is not None:
        save_page(fragment, save_to, f"Inference with a KV cache: {text}")
    _display(fragment)


def build_pages(text: str = "the cat says", folder: str | Path = ".") -> list[Path]:
    """Write all three pages: one forward pass with random weights, training, and inference with the trained model."""
    folder = Path(folder)
    sentence = next((s for s in EXAMPLES if s.startswith(text + " ")), EXAMPLES[0])
    trained = TinyTransformer()
    train(trained)
    return [
        save_page(steps_html(TinyTransformer(), text), folder / "transformer_steps.html",
                  f"Transformer, step by step: {text}"),
        save_page(training_html(TinyTransformer(), sentence), folder / "training_steps.html",
                  f"Training, step by step: {sentence}"),
        save_page(inference_html(trained, text), folder / "inference_steps.html", f"Inference with a KV cache: {text}"),
    ]


if __name__ == "__main__":
    import sys

    for page in build_pages(" ".join(sys.argv[1:]) or "the cat says"):
        print(f"Wrote {page}")
