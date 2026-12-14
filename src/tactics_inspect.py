"""
tactics_inspect.py

Tools to LOOK at what the detectors in tactics.py do:

  run_cases(cases)       hand-made positions with the expected answer ->
                         PASS/FAIL table + a board with arrows for each case
  check_see(cases)       expected values of the static exchange evaluation
  inspect_move(fen, uci) every detector on ANY position (e.g. a row of
                         critical_positions.csv) with arrows

Arrow colours: blue = the move, red = opponent reply (pv), green = what the
detector found (or the 2nd move of a pv).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import chess
import chess.svg
import pandas as pd
from IPython.display import HTML, display

import tactics as T

BLUE, RED, GREEN = "#2060e0cc", "#d03030cc", "#20a040cc"


@dataclass
class Case:
    name: str
    tactic: str
    fen: str
    uci: str
    expect: bool
    pv: Optional[list] = None            # list of UCI moves, pv[0] == uci
    ctx: dict = field(default_factory=dict)
    note: str = ""
    expect_kind: str = ""                # optional: expected details["kind"] of the detection
    engine: object = False               # True: scores/line from Stockfish and the move MUST be its best move; "info": engine shown only


def _label(d) -> str:
    """tactic name + its sub-type (details['how'] / ['role']) in brackets"""
    sub = d.details.get("how") or d.details.get("role") or ""
    if sub and d.details.get("kind") and d.details.get("how"):
        sub = f"{sub}/{d.details['kind']}"
    return f"{d.tactic} [{sub}]" if sub else d.tactic


ENGINE = None
LIMIT = None
_SETTINGS = None          # (path, depth, threads, hash) of the last use_engine call


def use_engine(path: str, depth: int = 18, threads: int = 2, hash_mb: int = 256) -> None:
    """Start Stockfish for the cases with engine=True. Call close_engine() at the end."""
    global ENGINE, LIMIT, _SETTINGS
    _SETTINGS = (path, depth, threads, hash_mb)
    import asyncio, sys
    import chess.engine
    if sys.platform == "win32":                       # Jupyter's default loop cannot start subprocesses
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    close_engine()
    ENGINE = chess.engine.SimpleEngine.popen_uci(path)
    try:
        ENGINE.configure({"Threads": threads, "Hash": hash_mb})
    except Exception:
        pass
    LIMIT = chess.engine.Limit(depth=depth)


def _ensure_engine() -> None:
    """Restart Stockfish if it was closed (e.g. a single cell is re-run after the summary cell)."""
    if ENGINE is None and _SETTINGS is not None:
        use_engine(*_SETTINGS)


def close_engine() -> None:
    global ENGINE
    if ENGINE is not None:
        try:
            ENGINE.quit()
        except Exception:
            pass
        ENGINE = None


def engine_ctx(board: chess.Board, move: chess.Move, infos=None) -> tuple:
    """Analyse `board` with MultiPV=2 and return (ctx, engine_best_move, engine_line).
    If `move` IS the engine's best move: ctx = best_cp, second_cp (same convention
    as the CSVs: from the mover's point of view, mate in n = +-(10000 - n)) and the
    first plies of the engine line as pv. Otherwise ctx is empty - the scores
    belong to another move, so they must not be used for this one."""
    if infos is None:
        infos = ENGINE.analyse(board, LIMIT, multipv=2)
    best = infos[0]["pv"][0]
    if best != move:
        return {}, best, infos[0]["pv"][:3]
    ctx = {"best_cp": infos[0]["score"].pov(board.turn).score(mate_score=T.MATE_SCORE),
           "pv": list(infos[0]["pv"][:3]), "pv_long": list(infos[0]["pv"][:16])}
    if len(infos) > 1:
        ctx["second_cp"] = infos[1]["score"].pov(board.turn).score(mate_score=T.MATE_SCORE)
        ctx["second_pv"] = list(infos[1]["pv"][:16])
    return ctx, best, infos[0]["pv"][:3]


def _arrows(move, detection=None, pv=None):
    arrows = []
    if pv:
        for m, col in zip(pv, (BLUE, RED, GREEN)):
            arrows.append(chess.svg.Arrow(m.from_square, m.to_square, color=col))
    else:
        arrows.append(chess.svg.Arrow(move.from_square, move.to_square, color=BLUE))
        if detection is not None:
            for a, b in detection.arrows:
                if (a, b) != (move.from_square, move.to_square):
                    arrows.append(chess.svg.Arrow(a, b, color=GREEN))
    return arrows


def _cell(board, arrows, caption, color, size, top="", img=False):
    """top = text ABOVE the board (e.g. the names of the detected tactics).
    img=True: the board is a base64 <img> inside a table cell (no inline <svg>, no style
    attributes) - this is what survives the HTML sanitiser of Jupyter markdown cells."""
    svg = chess.svg.board(board, arrows=arrows, size=size)
    if img:
        import base64
        b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
        return (f"<td align='center' valign='top'><b>{top}</b><br>"
                f"<img src='data:image/svg+xml;base64,{b64}' width='{size}'><br>{caption}</td>")
    head = f"<div style='font-size:13px;font-weight:bold;color:#1a4fa0'>{top}</div>" if top else ""
    return (f"<div style='margin:6px;text-align:center;max-width:{size + 20}px'>{head}{svg}"
            f"<div style='font-size:12px;color:{color}'>{caption}</div></div>")


def run_cases(cases: list, show: bool = True, size: int = 240) -> pd.DataFrame:
    rows, cells = [], []
    for c in cases:
        board = chess.Board(c.fen)
        _infos = None
        if c.uci in ("best", "engine"):                  # "play whatever Stockfish plays here"
            _ensure_engine()
            if ENGINE is None:
                rows.append({"case": c.name, "tactic": c.tactic, "expected": c.expect, "detected": None,
                             "result": "BAD CASE (uci='best' needs the engine)", "details": "", "also detected": ""})
                continue
            _infos = ENGINE.analyse(board, LIMIT, multipv=2)       # ONE analysis: the move AND its scores/lines
            _best = _infos[0]["pv"][0]
            c = replace(c, uci=_best.uci(), name=f"{c.name} [engine's best move: {board.san(_best)}]")
        move = chess.Move.from_uci(c.uci)
        if move not in board.legal_moves:
            rows.append({"case": c.name, "tactic": c.tactic, "expected": c.expect,
                         "detected": None, "result": "BAD CASE (illegal move)", "details": "", "also detected": ""})
            continue
        ctx = dict(c.ctx)
        for _k in ("pv_long", "second_pv"):              # long lines may be typed as UCI strings
            if ctx.get(_k):
                ctx[_k] = [chess.Move.from_uci(u) if isinstance(u, str) else u for u in ctx[_k]]
        pv = [chess.Move.from_uci(u) for u in c.pv] if c.pv else None
        eng_note, eng_best = "", None
        if c.engine:
            _ensure_engine()
        if c.engine and ENGINE is not None:
            ectx, eng_best, eng_line = engine_ctx(board, move, infos=_infos)
            if c.engine == "info":
                ectx.pop("pv", None)                     # info mode keeps the hand-typed line
                for _k in ("pv_long", "second_pv"):
                    if _k in ctx:
                        ectx.pop(_k, None)
            ctx.update(ectx)
            pv = ectx["pv"] if "pv" in ectx else pv
            eng_note = ("engine agrees: best move" if eng_best == move
                        else f"engine prefers {board.san(eng_best)}" + (" (scores not used)" if c.engine is True else ""))
            _b = board.copy(stack=False)
            _san = []
            for _m in eng_line:
                _san.append(_b.san(_m)); _b.push(_m)
            eng_note += " | engine line: " + " ".join(_san)
        elif c.engine:
            eng_note = "NO ENGINE STARTED - typed values used (call use_engine first)"
        if pv:
            ctx["pv"] = pv
        det = T.DETECTORS[c.tactic](board, move, **ctx)
        ok = (det is not None) == c.expect
        if c.engine is True and eng_best is not None and c.expect and eng_best != move:
            ok = False                                   # a positive case must be the engine's best move
        if ok and det is not None and c.expect_kind:
            ok = det.details.get("kind") == c.expect_kind
        others = [d.tactic for d in T.detect_all(board, move, **ctx) if d.tactic != c.tactic]
        rows.append({"case": c.name, "tactic": c.tactic, "expected": c.expect, "detected": det is not None,
                     "result": "PASS" if ok else "FAIL", "details": (det.note if det else "") + (f" | {eng_note}" if eng_note else ""),
                     "also detected": ", ".join(others)})
        caption = (f"<b>{c.name}</b>: expected {'YES' if c.expect else 'NO'}, "
                   f"detected {'YES' if det else 'NO'} - <b>{'PASS' if ok else 'FAIL'}</b>"
                   + (f"<br>{det.note}" if det else "") + (f"<br>expected kind: {c.expect_kind}" if c.expect_kind else "") + (f"<br><i>{c.note}</i>" if c.note else "")
                   + (f"<br><i>{eng_note + ': ' if eng_note else ''}best_cp={ctx['best_cp']}"
                      + (f", second_cp={ctx['second_cp']}" if "second_cp" in ctx else "") + "</i>" if "best_cp" in ctx else ""))
        top = ", ".join([_label(d) for d in T.detect_all(board, move, **ctx)]) or "no tactic recognised"
        cells.append(_cell(board, _arrows(move, det, pv), caption, "#2a7a2a" if ok else "#c02020", size,
                           top="detected: " + top))
    df = pd.DataFrame(rows)
    n_ok = int((df["result"] == "PASS").sum())
    print(f"{n_ok}/{len(df)} cases passed")
    if show and cells:
        display(HTML("<div style='display:flex;flex-wrap:wrap'>" + "".join(cells) + "</div>"))
    return df


def check_see(cases: list) -> pd.DataFrame:
    """cases: (name, fen, uci, expected_see)"""
    rows = []
    for name, fen, uci, expected in cases:
        board = chess.Board(fen)
        move = chess.Move.from_uci(uci)
        got = T.see(board, move) if move in board.legal_moves else None
        rows.append({"case": name, "move": uci, "expected SEE": expected, "SEE": got,
                     "result": "PASS" if got == expected else "FAIL"})
    df = pd.DataFrame(rows)
    print(f"{int((df['result'] == 'PASS').sum())}/{len(df)} SEE cases passed")
    return df


def inspect_move(fen: str, uci: str, size: int = 300, html_only: bool = False, number=None, img: bool = False, **ctx):
    """Run ALL detectors for `uci` on `fen` and draw the board. ctx may
    hold pv (list of UCI strings), best_cp, second_cp, opp_reply (UCI).
    html_only=True: do not display, return (found, html_of_the_board) so that
    several boards can be put side by side."""
    board = chess.Board(fen)
    move = chess.Move.from_uci(uci)
    c = dict(ctx)
    for _k in ("pv", "pv_long", "second_pv"):
        if c.get(_k):
            c[_k] = [chess.Move.from_uci(u) if isinstance(u, str) else u for u in c[_k]]
    if isinstance(c.get("opp_reply"), str):
        c["opp_reply"] = chess.Move.from_uci(c["opp_reply"])
    found = T.detect_all(board, move, **c)
    arrows = [chess.svg.Arrow(move.from_square, move.to_square, color=BLUE)]
    for d in found:
        for a, b in d.arrows:
            if (a, b) != (move.from_square, move.to_square):
                arrows.append(chess.svg.Arrow(a, b, color=GREEN))
    names = "; ".join(f"<b>{d.tactic}</b> ({d.note})" for d in found) or "no tactic recognised"
    san = board.san(move) if move in board.legal_moves else uci
    top = ", ".join(_label(d) for d in found) or "no tactic recognised"
    if number is not None:
        top = f"#{number}: {top}"
    cell = _cell(board, arrows, f"best move {san}: {names}", "#222222", size, top=top, img=img)
    if html_only:
        return found, cell
    display(HTML(cell))
    return found
