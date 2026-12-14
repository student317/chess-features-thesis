"""Build a review notebook for the supervisor: classified positions grouped by
tactic, with a clickable table of contents at the top and a "Notes" line under
every position.

The notebook is STATIC (boards are inline SVG in markdown cells), so it opens
without Stockfish or python-chess. Notes are typed into the markdown cells
(double-click, type, Shift+Enter, save).

Usage (from the notebooks/ folder, or from anywhere with the paths adjusted):

    import sys; sys.path.append('../src')
    import make_review_notebook as R
    R.build('../data/critical_positions.csv', '../data/critical_tacticsnew.csv',
            '../data/analysed_games.csv', 'review_for_bart.ipynb',
            n_per_tactic=8, seed=1)

n_per_tactic = positions shown per class (random sample, fixed seed); the
heading of every class shows how many positions the data holds in total.
"""
import json
import re

import chess
import chess.svg
import pandas as pd

import tactic_stats as S
import tactics_inspect as TI


def _md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(True)}


def _flat(html: str) -> str:
    """No blank lines / indentation inside an HTML block, otherwise markdown cuts it."""
    return re.sub(r"\s*\n\s*", " ", html).strip()


def TI_split(x):
    return x.split() if isinstance(x, str) and x.strip() else None


def _board_html(r, kind: str, size: int, number: int) -> str:
    if kind == "missed":
        _, cell = TI.inspect_move(r.fen, r.best_move, size=size, html_only=True, number=number, img=True,
                                  pv=r.pv_best.split() if r.pv_best else None,
                                  best_cp=r.best_cp, second_cp=r.second_cp,
                                  pv_long=TI_split(getattr(r, "pv_long", None)), second_pv=TI_split(getattr(r, "second_pv", None)))
        return _flat("<table><tr>" + cell + "</tr></table>")
    b0 = chess.Board(r.fen)
    best, played = chess.Move.from_uci(r.best_move), chess.Move.from_uci(r.played_move)
    cap = f"<b>1) the mistake</b>: played {b0.san(played)} (red), best was {b0.san(best)} (blue)"
    arrows = [chess.svg.Arrow(best.from_square, best.to_square, color=TI.BLUE),
              chess.svg.Arrow(played.from_square, played.to_square, color=TI.RED)]
    cells = [TI._cell(b0, arrows, cap, "#c02020", size, top=f"#{number}: the mistake", img=True)]
    if r.opp_reply:
        b = b0.copy(stack=False)
        b.push(played)
        _, cell2 = TI.inspect_move(b.fen(), r.opp_reply, size=size, html_only=True, number=number, img=True,
                                   pv=r.opp_pv.split() if r.opp_pv else None,
                                   best_cp=None if pd.isna(r.opp_cp) else r.opp_cp)
        cells.append(cell2)
    return _flat("<table><tr>" + "".join(cells) + "</tr></table>")


def _san_line(fen: str, uci_line: str, limit: int = 6) -> str:
    if not uci_line:
        return ""
    b = chess.Board(fen)
    out = []
    for u in uci_line.split()[:limit]:
        try:
            m = chess.Move.from_uci(u)
            if m not in b.legal_moves:
                break
            out.append(b.san(m))
            b.push(m)
        except Exception:
            break
    return " ".join(out)


def _engine_line(r) -> str:
    """The long engine line (pv_long, all stored plies (up to 16) - needed to judge perpetual / stalemate / K+P
    cases) when the data has it, otherwise the short pv_best line."""
    long_ = getattr(r, "pv_long", "") or ""
    if isinstance(long_, str) and long_.strip():
        return _san_line(r.fen, long_, limit=16)
    return _san_line(r.fen, r.pv_best)


def _s(x) -> str:
    """Printable value: '-' for empty / NaN, integers without '.0'."""
    if x is None or (isinstance(x, float) and pd.isna(x)) or x == "":
        return "-"
    if isinstance(x, float) and x == int(x):
        return str(int(x))
    return str(x)


def _position_cell(r, kind: str, tactic: str, k: int, size: int) -> list:
    anchor = f"{kind}-{tactic}-{k}"      # = the id Jupyter gives to the heading "{kind} {tactic} {k}"
    link = getattr(r, "lichess_link", "") or ""
    link_md = f" - [open on Lichess]({link})" if link else ""
    b = chess.Board(r.fen)
    played = b.san(chess.Move.from_uci(r.played_move)) if r.played_move else "?"
    best = b.san(chess.Move.from_uci(r.best_move)) if r.best_move else "?"
    lines = [
        f"#### {kind} {tactic} {k}",
        "",
        f"game_id {r.game_id}, ply {r.ply}, Elo {r.player_elo}{link_md}",
        "",
        _board_html(r, kind, size, k),
        "",
        f"- best move **{best}**, played **{played}**; engine line: `{_engine_line(r)}`",
        f"- labels: missed = `{r.missed_tactics or '-'}`, allowed = `{r.allowed_tactics or '-'}`"
        f", owner = `{_s(getattr(r, 'tactic_owner', ''))}`, length = `{_s(getattr(r, 'tactic_length', ''))}`",
        f"- sub-types: missed = `{_s(getattr(r, 'missed_kinds', ''))}`, allowed = `{_s(getattr(r, 'allowed_kinds', ''))}`",
        f"- FEN: `{r.fen}`",
    ]
    # the notes live in their OWN small cell, so nobody has to edit the cell with the base64 boards
    notes = ["**Notes:** ", "", f"[back to contents](#Contents) - [section {kind} {tactic}](#{kind}-{tactic})"]
    return [_md("\n".join(lines)), _md("\n".join(notes))]


def build(main_csv: str, enriched_csv: str, registry_csv: str, out_path: str,
          n_per_tactic: int = 8, seed: int = 1, size: int = 240, kinds=("missed", "allowed")) -> str:
    data = S.load_tactic_data(main_csv, enriched_csv, registry_csv)
    data = data[~data["found_best"]]                      # mistakes only (as in review_sample)
    for c in ("tactic_owner", "tactic_length"):
        if c not in data.columns:
            data[c] = ""
    cells, toc = [], []
    total_shown = 0
    sections = []                                         # (kind, tactic, total, sample)
    for kind in kinds:
        col = f"{kind}_primary"
        d = data.copy()
        d["_cls"] = d[col].fillna("").replace("", "none")
        order = d["_cls"].value_counts()
        order = pd.concat([order[order.index != "none"], order[order.index == "none"]])   # 'none' (no tactic found) last
        for tactic, total in order.items():
            sample = d[d["_cls"] == tactic].sample(n=min(n_per_tactic, total), random_state=seed)
            sections.append((kind, tactic, int(total), sample))

    toc.append("# Contents")
    toc.append("")
    toc.append("Review of classified positions")
    toc.append("")
    toc.append("Every position below was classified by our detectors. "
               "Boards: **blue arrow** = best move, **green arrows** = what the detected tactic uses, "
               "**red** (allowed part) = the move that was played. The blue heading above a board lists "
               "ALL tactics detected for that move. Under every position there is a small **Notes:** cell: "
               "double-click it, type after `Notes:`, `Shift+Enter`, save the notebook.")
    toc.append("")
    toc.append(f"Per class a random sample of up to {n_per_tactic} mistakes (seed {seed}); the number in brackets "
               "is how many positions of that class the data holds in total. Mistakes only "
               "(the player did not find the best move).")
    toc.append("")
    for kind in kinds:
        title = {"missed": "A. Missed tactics (the best move realises the tactic)",
                 "allowed": "B. Allowed tactics (the opponent's reply after the mistake; two boards)"}[kind]
        toc.append(f"## {title}")
        toc.append("")
        for kk, tactic, total, sample in sections:
            if kk != kind:
                continue
            nums = " ".join(f"[{i}](#{kind}-{tactic}-{i})" for i in range(1, len(sample) + 1))
            toc.append(f"- **[{tactic}](#{kind}-{tactic})** ({total}) - positions: {nums}")
        toc.append("")
    cells.append(_md("\n".join(toc)))

    for kind, tactic, total, sample in sections:
        cells.append(_md(f"## {kind} {tactic}\n\n"
                         f"{total} positions in the data, {len(sample)} shown. [back to contents](#Contents)"))
        for k, r in enumerate(sample.itertuples(), 1):
            cells.extend(_position_cell(r, kind, tactic, k, size))
            total_shown += 1

    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"c{i:05d}"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f"{total_shown} positions in {len(sections)} sections -> {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# One notebook per class (ALL positions of the class) + an index + notes export
# ---------------------------------------------------------------------------

def _fname(kind: str, tactic: str) -> str:
    return f"{'A' if kind == 'missed' else 'B'}_{kind}_{tactic}.ipynb"


def _write_nb(cells: list, path: str) -> None:
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"c{i:05d}"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)


def build_all(main_csv: str, enriched_csv: str, registry_csv: str, out_dir: str,
              max_per_class: int = None, seed: int = 1, size: int = 240, kinds=("missed", "allowed")) -> list:
    """index.ipynb + one notebook per (kind, class) with ALL its mistakes (or at most
    `max_per_class`, random with `seed`). Every notebook has a navigation bar
    (index / previous / next class) and numbered buttons that jump to a position.
    Returns the list of written files."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    data = S.load_tactic_data(main_csv, enriched_csv, registry_csv)
    data = data[~data["found_best"]]
    for c in ("tactic_owner", "tactic_length"):
        if c not in data.columns:
            data[c] = ""
    classes = []                                           # (kind, tactic, total, rows)
    for kind in kinds:
        d = data.copy()
        d["_cls"] = d[f"{kind}_primary"].fillna("").replace("", "none")
        order = d["_cls"].value_counts()
        order = pd.concat([order[order.index != "none"], order[order.index == "none"]])
        for tactic, total in order.items():
            rows = d[d["_cls"] == tactic]
            if max_per_class and len(rows) > max_per_class:
                rows = rows.sample(n=max_per_class, random_state=seed)
            classes.append((kind, tactic, int(total), rows))
    files = [_fname(k, t) for k, t, _, _ in classes]
    written = []
    for i, (kind, tactic, total, rows) in enumerate(classes):
        prev_l = f"[< previous: {classes[i-1][0]} {classes[i-1][1]}]({files[i-1]})" if i > 0 else "(first)"
        next_l = f"[next: {classes[i+1][0]} {classes[i+1][1]} >]({files[i+1]})" if i + 1 < len(classes) else "(last)"
        nav = f"[INDEX](00_index.ipynb) | {prev_l} | {next_l}"
        n = len(rows)
        buttons = []
        for start in range(1, n + 1, 25):
            buttons.append(" ".join(f"[{j}](#{kind}-{tactic}-{j})" for j in range(start, min(start + 24, n) + 1)))
        head = [nav, "",
                f"## {kind} {tactic}", "",
                f"**{total}** mistakes in the data; this notebook shows {n}"
                + ("" if n == total else f" (random sample, seed {seed})") + ".",
                "", "Jump to a position: " ,"", "<br>".join(buttons), "",
                "Boards: blue arrow = best move, green = what the tactic uses, red (part B) = the move played. "
                "Under every position there is a small **Notes:** cell - double-click it, type after `Notes:`, "
                "Shift+Enter, save. Notes from all notebooks can be collected with `collect_notes()`."]
        cells = [_md("\n".join(head))]
        for k, r in enumerate(rows.itertuples(), 1):
            pc = _position_cell(r, kind, tactic, k, size)
            pc[1] = _md("**Notes:** \n\n" + f"[back to the top](#{kind}-{tactic}) - [INDEX](00_index.ipynb) - {next_l}")
            cells.extend(pc)
        _write_nb(cells, os.path.join(out_dir, files[i]))
        written.append(files[i])
    idx = ["# Review of classified positions - INDEX", "",
           f"All **{len(data)} mistakes** (critical positions in which the player did not find the best move; "
           "games with +3 s increment). Every mistake appears once in part A (by the tactic it MISSED) and once in "
           "part B (by the tactic it ALLOWED), so the two parts are two views of the same positions - do not add them up.", ""]
    for kind, title in (("missed", "A. Missed tactics (the best move realises the tactic)"),
                        ("allowed", "B. Allowed tactics (the opponent's reply after the mistake; two boards)")):
        idx += [f"## {title}", "", "| class | mistakes | notebook |", "|---|---|---|"]
        for (k, t, total, rows), f in zip(classes, files):
            if k == kind:
                idx.append(f"| {t} | {total} | [{f}]({f}) |")
        idx.append("")
    _write_nb([_md("\n".join(idx))], os.path.join(out_dir, "00_index.ipynb"))
    print(f"{sum(len(c[3]) for c in classes)} positions in {len(classes)} notebooks -> {out_dir}")
    return ["00_index.ipynb"] + written


def collect_notes(out_dir: str) -> pd.DataFrame:
    """Read every class notebook in `out_dir` and return one row per position that has a note
    (text after 'Notes:'): kind, tactic, number, game_id, ply, note."""
    import glob
    import os
    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "[AB]_*.ipynb"))):
        nb = json.load(open(path, encoding="utf-8"))
        cur = None
        for c in nb["cells"]:
            if c["cell_type"] != "markdown":
                continue
            src = "".join(c["source"])
            m = re.match(r"#### (\w+) (\S+) (\d+)\n\ngame_id (\d+), ply (\d+)", src)
            if m:
                cur = dict(kind=m.group(1), tactic=m.group(2), number=int(m.group(3)),
                           game_id=int(m.group(4)), ply=int(m.group(5)))
            elif src.startswith("**Notes:**") and cur:
                note = src[len("**Notes:**"):].split("\n\n[back to contents]")[0].strip()
                if note:
                    rows.append({**cur, "note": note})
    return pd.DataFrame(rows)
