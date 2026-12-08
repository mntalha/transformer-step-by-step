"""Pictures and a step-by-step map of TinyTransformer, rendered as self-contained HTML.

No JavaScript: every step is a hidden radio button. The Back/Next buttons and the numbered boxes on the map are
<label>s that check one of them, and CSS shows the matching step. The output renders the same in VS Code and Jupyter
notebooks and in a saved .html file.
"""

from __future__ import annotations

import html
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tiny_transformer import VOCAB, BlockTrace, HeadTrace, TinyTransformer, encode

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
    cell: tuple[int, int] = (34, 20),
) -> str:
    """Draw a table of numbers: red = positive, blue = negative; kind="prob" shades 0-100% in blue.

    -inf entries and `hidden` cells are gray. With `focus`, every row gets an outline that the step-by-step map
    shows only for the word being followed.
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
    cells, numbers, labels = [], [], []
    for i in range(n):
        for j in range(m):
            x, y = left + j * cw, top + i * ch
            fill, light_text = (HIDDEN_FILL, False) if hide[i, j] else _fill(a[i, j], kind, scale)
            cells.append(f'<rect x="{x}" y="{y}" width="{cw}" height="{ch}" fill="{fill}"/>')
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
        f'<g stroke="#fff" stroke-width="1">{"".join(cells)}</g>'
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
            border=None if self.head is None else _head_color(self.head), focus=self.focus, cell=self.cell,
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
    """Picture of a table. Options: note, kind='prob', hidden, highlight_rows, head, head_columns, focus, cell."""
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
    """How one word's head output is built: percentage × each V row, then added up."""
    n = len(words)
    hidden = ~np.tri(n, dtype=bool) if hidden is None else hidden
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
        f'<td class="hint">output for {_quote(words[reader])}</td></tr>'
    )
    recipe = " + ".join(f"{w[j]:.0%} of V({esc(words[j])})" for j in range(n))
    return _p(f"{_quote(words[reader])} takes {recipe}.") + f'<table class="mix">{"".join(rows)}</table>'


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


# The step-by-step map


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
    steps: list[_Step] = []
    at: dict[str, int] = {}

    def add(key: str, label: str, where: tuple[str, ...], title: str, change: str, body: str, py: str) -> None:
        steps.append(_Step(label, title, where, change, body + _py(py)))
        at[key] = len(steps)

    def wm(title: str, values: np.ndarray, cols: Sequence[str] | None = None, **options) -> Mat:
        """A table with one row per word, outlined when that word is followed."""
        rows = options.pop("rows", words)
        return mat(title, values, rows, cols, focus=True, **options)

    def lanes(parts: Iterable[str]) -> str:
        return '<div class="lanes2">' + "".join(
            f'<div class="lane2" style="--hc:{_head_color(h)}"><div class="lt">Head {h}</div>{part}</div>'
            for h, part in enumerate(parts)
        ) + "</div>"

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
               lanes(group(wm("Q", hd.q, cell=SMALL), wm("K", hd.k, cell=SMALL), wm("V", hd.v, cell=SMALL))
                     for hd in heads)),
        "trace.blocks[0].attention.heads[h].q   # also .k and .v; h = head number")
    add("b1_scores", "Scores", (*heads_c, "Q·Kᵀ ÷ 2"), "Compare every pair of words: Q · K",
        f"Q, K {_shape((n, d))} → scores {_shape((n, n))}",
        _p("For each pair of words, multiply the looking word's Q by the other word's K, number by number, and add "
           f"up: a <b>dot product</b>. A big result means a good match. Divide by √{d} = {root:g} to keep the numbers "
           "moderate. <b>Row</b> = the word that is looking; <b>column</b> = the word being looked at.")
        + per_word(dot_lines)
        + lanes(flow(wm("Q", hd.q, cell=SMALL), op("·"), wm("K", hd.k, cell=SMALL), op(f"÷ {root:g}", "every pair"),
                     wm("Scores", hd.scores, words, note="row looks at column", cell=SMALL)) for hd in heads),
        "trace.blocks[0].attention.heads[h].scores")
    add("b1_mask", "Hide later", (*heads_c, "mask"), "Hide the later words", f"scores → masked scores {_shape((n, n))}",
        _p("A word may only look at itself and at earlier words. Each row is trained to guess the <b>next</b> word, "
           "so seeing the later words would be cheating. Cells above the diagonal become −∞.")
        + _p("3Blue1Brown's video draws this grid flipped, with the queries along the top: there each <b>column</b> is "
             "one word looking, and the hidden cells sit below the diagonal. The numbers are the same.", "hint")
        + lanes(flow(wm("Scores", hd.scores, words, note="row looks at column", cell=SMALL), op("hide", "later words"),
                     wm("Masked scores", hd.masked_scores, words, note="−∞ = not allowed", cell=SMALL))
                for hd in heads),
        "trace.blocks[0].attention.heads[h].masked_scores")
    add("b1_softmax", "Softmax", (*heads_c, "softmax"), "Softmax: turn each row into percentages",
        f"masked scores → weights {_shape((n, n))}",
        _p("Softmax makes every row positive and adding up to 100%: take e to the power of each score, then divide by "
           "the row's total. −∞ becomes exactly 0%. Each row now says how much the word takes from every word it "
           "can see.")
        + per_word(softmax_lines)
        + lanes(flow(wm("Masked scores", hd.masked_scores, words, note="row looks at column", cell=SMALL),
                     op("softmax", "each row"), weights_mat(hd)) for hd in heads),
        "trace.blocks[0].attention.heads[h].weights")
    add("b1_mix", "Mix V", (*heads_c, "× V"), "Collect: mix the V vectors with the percentages",
        f"weights {_shape((n, n))} × V {_shape((n, d))} → output {_shape((n, d))}",
        _p("Now V is finally used. Each word's output is a mix of the V vectors, using its row of percentages. This is "
           "the moment information actually moves from word to word.")
        + per_word(mix_lines)
        + lanes(flow(weights_mat(hd), op("×"), wm("V", hd.v, cell=SMALL), op("="),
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
                   lanes(flow(weights_mat(hd), op("× V"), wm(f"Head {h} output", hd.context, head=h, cell=SMALL))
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
        "knowledge is missing. Training changes the weights until the right word gets the highest probability."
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
        + _p("Then the whole journey starts again from step 1, one new word per full run.", "hint"),
        "model.forward(np.append(ids, next_id))")

    name = "tx" + uuid.uuid4().hex[:10]
    count = len(steps)

    def sid(k: int) -> str:
        return f"{name}-s{k}"

    # Drawings A-D. A box is blue while one of its steps is shown; boxes in drawing A turn green once done.
    def dn(label: str = "") -> str:
        return f'<div class="dn">↓ {esc(label)}</div>' if label else '<div class="dn">↓</div>'

    def box(name_: str, main: Sequence[int], also: Iterable[int] = (), *, cls: str = "", zoom: str = "",
            done: bool = False, numbers: bool = True, tip: str = "") -> str:
        classes = ["ab", cls, *(f"c{k}" for k in sorted({*main, *also}))]
        if done:
            classes += [f"pd{j}" for j in range(max(main) + 1, count + 1)]
        badge = f'<i class="zl">{zoom}</i>' if zoom else ""
        number = f'<span class="ak">{_ranges(main)}</span>' if numbers else ""
        return (f'<label class="{" ".join(c for c in classes if c)}" for="{sid(min(main))}" '
                f'title="{esc(tip or "Step " + _ranges(main))}"><span>{esc(name_)}{badge}</span>{number}</label>')

    later = [(at[f"b{b}_heads"], at[f"b{b}_glue"], at[f"b{b}_ff"]) for b in range(2, n_blocks + 1)]
    later_heads, later_glue, later_ff = ([x[i] for x in later] for i in range(3))
    block_steps = [list(range(at["b1_norm1"], at["b1_add2"] + 1)), *([*x] for x in later)]
    logits_shape = _shape(trace.logits.shape)
    drawing_a = (
        '<div class="az"><h5><i class="zl">A</i>The whole transformer</h5><div class="sub">top to bottom</div>'
        f'<div class="pill">“{esc(text)}”</div>{dn()}'
        + box("Split, look up IDs", [at["split"], at["ids"]], done=True) + dn(_shape(ids.shape))
        + box("Embedding", [at["vectors"]], done=True) + dn(size)
        + box("+ Position", [at["position"]], done=True) + dn(size)
        + "".join(box(f"Transformer block {b + 1}", ks, cls="blk", zoom="B", done=True) + dn(size)
                  for b, ks in enumerate(block_steps))
        + box("Normalize", [at["final_norm"]], done=True) + dn(size)
        + box("Linear: W_vocab", [at["logits"]], done=True) + dn(logits_shape)
        + box("Softmax", [at["probs"]], done=True) + dn(logits_shape)
        + box("Pick the next word", [at["pick"]], done=True) + dn()
        + box("↺ Append it, run again", [at["repeat"]], done=True)
        + "</div>"
    )
    later_note = (f" Later blocks: steps {_ranges(x for t in later for x in t)}." if later else "")
    drawing_b = (
        '<div class="az"><h5><i class="zl">B</i>Inside a transformer block</h5>'
        f'<div class="sub">Numbers are block 1\'s steps.{later_note}</div><div class="bgrid">'
        f'<div class="pill">block input {size}</div>{dn()}'
        + box("Normalize", [at["b1_norm1"]], later_heads) + dn()
        + box("Multi-head attention", range(at["b1_qkv"], at["b1_wo"] + 1), [*later_heads, *later_glue], zoom="C")
        + dn()
        + box("⊕ Add", [at["b1_add1"]], later_glue) + dn()
        + box("Normalize", [at["b1_norm2"]], later_ff) + dn()
        + box("Feed-forward", range(at["b1_expand"], at["b1_shrink"] + 1), later_ff, zoom="D") + dn()
        + box("⊕ Add", [at["b1_add2"]], later_ff) + dn()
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
        f'<div class="pill">normalized input {size}, to every head</div>{dn()}'
        + '<div class="lanes3">' + "".join(head_lane(h) for h in range(n_heads)) + "</div>"
        + '<div class="dn">↓ glue ↓</div>'
        + box("Concat: glue the heads", [at["b1_glue"]], later_glue) + dn(size)
        + box("Linear: W_o", [at["b1_wo"]], later_glue) + dn()
        + f'<div class="pill">attention update {size}</div></div>'
    )
    drawing_d = (
        '<div class="az"><h5><i class="zl">D</i>Inside feed-forward</h5>'
        '<div class="sub">The same small network for every word, on its own.</div>'
        f'<div class="pill">normalized {size}</div>{dn()}'
        + box(f"Linear: W_in, {width} → {ff}", [at["b1_expand"]], later_ff) + dn(_shape((n, ff)))
        + box("ReLU: negatives → 0", [at["b1_relu"]], later_ff) + dn(_shape((n, ff)))
        + box(f"Linear: W_out, {ff} → {width}", [at["b1_shrink"]], later_ff) + dn()
        + f'<div class="pill">feed-forward update {size}</div></div>'
    )
    arch = f'<div class="arch">{drawing_a}{drawing_b}{drawing_c}{drawing_d}</div>'

    def dot(k: int) -> str:
        done = " ".join(f"pd{j}" for j in range(k + 1, count + 1))
        tip = "Overview" if k == 0 else f"{k}. {steps[k - 1].title}"
        return f'<label class="ps {done}" for="{sid(k)}" title="{esc(tip)}">{"Overview" if k == 0 else k}</label>'

    groups: list[tuple[str, Iterable[int]]] = [
        ("start", [0]),
        ("words → numbers", range(1, at["b1_norm1"])),
        ("block 1", range(at["b1_norm1"], at["b1_add2"] + 1)),
        *((f"block {b}", list(t)) for b, t in enumerate(later, start=2)),
        ("next word", range(at["final_norm"], count + 1)),
    ]
    progress = '<div class="prog">' + "".join(
        f'<div class="pg"><small>{esc(label)}</small><span>{"".join(dot(k) for k in ks)}</span></div>'
        for label, ks in groups
    ) + "</div>"

    radios = "".join(f'<input type="radio" name="{name}-s" id="{sid(k)}"{" checked" if k == 0 else ""}>'
                     for k in range(count + 1))
    radios += "".join(f'<input type="radio" name="{name}-f" id="{name}-f{i}"{" checked" if i == n - 1 else ""}>'
                      for i in range(n))
    rules = []
    for k in range(count + 1):
        on = f"#{sid(k)}:checked~"
        rules.append(
            f"{on}.steps>.st{k}{{display:block}}"
            f'{on}.prog label[for="{sid(k)}"]{{background:#0969da;border-color:#0969da;color:#fff;font-weight:700}}'
            f"{on}.prog .pd{k},{on}.arch .pd{k}{{background:#dafbe1;border-color:#4ac26b;color:#116329}}"
            f"{on}.arch .c{k}{{background:#0969da;border-color:#0969da;color:#fff}}"
            f"{on}.arch .c{k} .ak{{color:#cfe2ff}}{on}.arch .c{k} i.zl{{background:#fff;color:#0969da}}"
            f"{on}.arch .c{k}::after{{border-top-color:#0969da}}"
        )
    for i in range(n):
        fid = f"{name}-f{i}"
        rules.append(
            f"#{fid}:checked~.steps .fr{i}{{display:inline}}#{fid}:checked~.steps .fx{i}{{display:block}}"
            f'#{fid}:checked~.fbar label[for="{fid}"]{{background:#fff8c5;border-color:{FOCUS};font-weight:700}}'
        )
    picker = (
        '<div class="fbar"><span>Follow one word through every step (yellow outline in the tables):</span>'
        + "".join(f'<label for="{name}-f{i}">{esc(w)}</label>' for i, w in enumerate(words))
        + "</div>"
    )

    def nav(k: int) -> str:
        back = (f'<label class="btn" for="{sid(k - 1)}">◀ Back</label>' if k > 0
                else '<span class="btn off">◀ Back</span>')
        forward = (f'<label class="btn next" for="{sid(k + 1)}">Next: {k + 1} · {esc(steps[k].label)} ▶</label>'
                   if k < count else f'<label class="btn next" for="{sid(0)}">Back to the overview ↺</label>')
        where = "Overview" if k == 0 else f"Step {k} of {count}"
        return f'<div class="nav">{back}<span class="at">{where}</span>{forward}</div>'

    def breadcrumb(parts: tuple[str, ...]) -> str:
        return ('<div class="where">You are here: '
                + " › ".join(f"<b>{esc(part)}</b>" if i == len(parts) - 1 else esc(part)
                             for i, part in enumerate(parts))
                + "</div>")

    last_block = at[f"b{n_blocks}_ff"] if later else at["b1_add2"]
    overview = (
        _p("The four drawings above show the <b>same transformer</b>, from far away (A) to close up (C and D). Read "
           "each one from top to bottom. The small gray numbers are the step numbers.")
        + "<ul>"
        f"<li><b>A · The whole transformer.</b> The sentence becomes numbers (steps 1–{at['position']}), goes through "
        f"{n_blocks} transformer blocks (steps {at['b1_norm1']}–{last_block}), and the last row becomes a guess for "
        f"the next word (steps {at['final_norm']}–{count}).</li>"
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
        + _note("Press <b>Next</b> to start. At every step, the <b>blue boxes</b> show where you are in all four "
                "drawings, finished parts of drawing A turn green, and the Next button names the step that comes next. "
                "You can also click any box in a drawing to jump to its step.")
    )
    panels = f'<div class="step st0">{nav(0)}<h3>The whole transformer at a glance</h3>{overview}{nav(0)}</div>'
    panels += "".join(
        f'<div class="step st{k}">{nav(k)}<h3>{k}. {esc(s.title)}</h3>{breadcrumb(s.where)}'
        f'<div class="chg">What changes: <span class="iot">{esc(s.change)}</span></div>{s.body}{nav(k)}</div>'
        for k, s in enumerate(steps, 1)
    )
    lead = (
        "Start with the overview, then press <b>Next ▶</b>. Drawing A is the whole model; B, C and D zoom into a "
        "block, into attention and into feed-forward. The blue boxes show where the current step happens."
    )
    body = (
        f"<style>{''.join(rules)}</style>"
        f'<div class="stepper">{radios}{progress}{arch}{picker}{_legend(n, width)}'
        f'<div class="steps">{panels}</div></div>'
    )
    return card(body, f"Step by step through a transformer: “{text}”", lead)


def _page(fragment: str, text: str) -> str:
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Transformer, step by step: {esc(text)}</title></head>"
        f'<body style="margin:16px;background:#f6f8fa">{fragment}</body></html>'
    )


def save_steps(model: TinyTransformer, text: str, path: str | Path = "transformer_steps.html", *,
               trained_readout: bool = False) -> Path:
    """Write the step-by-step page as a standalone .html file; works without Jupyter."""
    path = Path(path)
    path.write_text(_page(steps_html(model, text, trained_readout=trained_readout), text), encoding="utf-8")
    return path


def show_steps(model: TinyTransformer, text: str, *, trained_readout: bool = False,
               save_to: str | Path | None = None) -> None:
    """Show the step-by-step map in a notebook; optionally also save it as a standalone .html page."""
    fragment = steps_html(model, text, trained_readout=trained_readout)
    if save_to is not None:
        Path(save_to).write_text(_page(fragment, text), encoding="utf-8")
    _display(fragment)


if __name__ == "__main__":
    import sys

    sentence = " ".join(sys.argv[1:]) or "the cat says"
    print(f"Wrote {save_steps(TinyTransformer(), sentence)} for {sentence!r}")
