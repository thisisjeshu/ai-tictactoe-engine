"""TicTac AI — an adversarial-search laboratory.

Run with: python -m streamlit run app.py
Dependencies: streamlit>=1.54,<2
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from html import escape
from typing import Optional

import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# 1. GAME ENGINE — independent of the interface
# ─────────────────────────────────────────────────────────────────────────────

EMPTY = ""
WIN_LINES = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),
    (0, 3, 6), (1, 4, 7), (2, 5, 8),
    (0, 4, 8), (2, 4, 6),
)
# Deterministic ordering: center, corners, then edges.
MOVE_ORDER = (4, 0, 2, 6, 8, 1, 3, 5, 7)
CELL_NAMES = ("A1", "B1", "C1", "A2", "B2", "C2", "A3", "B3", "C3")
ALGORITHMS = ("Alpha-beta pruning", "Minimax")
DIFFICULTIES = ("Easy", "Intermediate", "Expert")
MODES = ("Human vs AI", "AI vs AI", "Human vs Human")


def opponent(player: str) -> str:
    return "O" if player == "X" else "X"


def outcome(board: tuple[str, ...]) -> tuple[Optional[str], tuple[int, ...]]:
    for line in WIN_LINES:
        a, b, c = line
        if board[a] and board[a] == board[b] == board[c]:
            return board[a], line
    return ("Draw", ()) if all(board) else (None, ())


def legal_moves(board: tuple[str, ...]) -> tuple[int, ...]:
    return tuple(i for i in MOVE_ORDER if not board[i])


def play(board: tuple[str, ...], index: int, player: str) -> tuple[str, ...]:
    if not 0 <= index < 9 or board[index] or outcome(board)[0] is not None:
        raise ValueError("Illegal move.")
    return board[:index] + (player,) + board[index + 1:]


def heuristic(board: tuple[str, ...], root: str) -> int:
    """Score open winning lines when a limited-depth search stops early."""
    score = 0
    for line in WIN_LINES:
        values = [board[i] for i in line]
        own = values.count(root)
        other = values.count(opponent(root))
        if not other:
            score += (0, 2, 10, 0)[own]
        if not own:
            score -= (0, 2, 10, 0)[other]
    return score


@dataclass
class SearchStats:
    nodes: int = 0
    cutoffs: int = 0
    skipped: int = 0


@dataclass(frozen=True)
class Candidate:
    move: int
    score: int
    nodes: int
    variation: tuple[int, ...]


@dataclass(frozen=True)
class SearchReport:
    board: tuple[str, ...]
    player: str
    algorithm: str
    depth: int
    chosen: int
    score: Optional[int]
    nodes: int
    cutoffs: int
    skipped: int
    elapsed_ms: float
    candidates: tuple[Candidate, ...]
    random_move: bool = False


def search(board: tuple[str, ...], turn: str, root: str, depth: int,
           ply: int, alpha: float, beta: float, prune: bool,
           stats: SearchStats) -> tuple[int, tuple[int, ...]]:
    """Minimax, optionally using alpha-beta bounds to skip branches.

    Terminal values favor faster wins and delay forced losses. All values
    are measured from the perspective of the player at the search root.
    """
    stats.nodes += 1
    result, _ = outcome(board)
    if result == root:
        return 100 - ply, ()
    if result == opponent(root):
        return -100 + ply, ()
    if result == "Draw":
        return 0, ()
    if depth == 0:
        return heuristic(board, root), ()

    maximizing = turn == root
    best = -1000 if maximizing else 1000
    best_line: tuple[int, ...] = ()
    moves = legal_moves(board)
    for pos, move in enumerate(moves):
        child = board[:move] + (turn,) + board[move + 1:]
        value, line = search(child, opponent(turn), root, depth - 1,
                             ply + 1, alpha, beta, prune, stats)
        if (maximizing and value > best) or (not maximizing and value < best):
            best, best_line = value, (move,) + line
        if prune:
            if maximizing:
                alpha = max(alpha, best)
            else:
                beta = min(beta, best)
            if alpha >= beta and pos + 1 < len(moves):
                stats.cutoffs += 1
                stats.skipped += len(moves) - pos - 1
                break
    return best, best_line


def analyze(board: tuple[str, ...], player: str, algorithm: str,
            difficulty: str = "Expert") -> SearchReport:
    moves = legal_moves(board)
    if not moves or outcome(board)[0] is not None:
        raise ValueError("No move is available in a finished game.")
    start = time.perf_counter()
    if difficulty == "Easy":
        chosen = random.choice(moves)
        return SearchReport(board, player, "Random selection", 0, chosen,
                            None, 0, 0, 0, (time.perf_counter()-start)*1000,
                            (), True)

    depth = len(moves) if difficulty == "Expert" else min(3, len(moves))
    stats = SearchStats(nodes=1)  # Count the shared root once.
    candidates = []
    # Each root child uses a full window. This produces an exact score for
    # every displayed legal move, even when pruning is enabled.
    for move in moves:
        before = stats.nodes
        child = board[:move] + (player,) + board[move+1:]
        score, line = search(child, opponent(player), player, depth - 1,
                             1, -1000, 1000, algorithm == ALGORITHMS[0], stats)
        candidates.append(Candidate(move, score, stats.nodes-before, (move,)+line))
    chosen = max(candidates, key=lambda item: item.score)
    return SearchReport(board, player, algorithm, depth, chosen.move,
                        chosen.score, stats.nodes, stats.cutoffs, stats.skipped,
                        (time.perf_counter()-start)*1000, tuple(candidates))


# ─────────────────────────────────────────────────────────────────────────────
# 2. STATE & GAME CONTROLLER
# ─────────────────────────────────────────────────────────────────────────────

ss = st.session_state


def initialize():
    defaults = dict(board=(EMPTY,)*9, turn="X", result=None, win_line=(),
                    history=[], report=None, scores={"X": 0, "O": 0, "Draw": 0},
                    mode=MODES[0], algorithm=ALGORITHMS[0], difficulty="Expert",
                    side="X", appearance="Dark", auto=False, benchmark=None,
                    round_id=0)
    for key, value in defaults.items():
        if key not in ss:
            ss[key] = value


def reset_round():
    ss.board = (EMPTY,)*9
    ss.turn = "X"
    ss.result = None
    ss.win_line = ()
    ss.history = []
    ss.report = None
    ss.benchmark = None
    ss.auto = False
    ss.round_id += 1


def clear_scores():
    ss.scores = {"X": 0, "O": 0, "Draw": 0}
    reset_round()


def commit_move(index: int, report: Optional[SearchReport] = None):
    player = ss.turn
    ss.board = play(ss.board, index, player)
    ss.history = ss.history + [(player, index, report)]
    if report:
        ss.report = report
    ss.result, ss.win_line = outcome(ss.board)
    if ss.result:
        ss.scores = {**ss.scores, ss.result: ss.scores[ss.result]+1}
        ss.auto = False
    else:
        ss.turn = opponent(player)


def ai_move():
    if ss.result:
        return
    report = analyze(ss.board, ss.turn, ss.algorithm, ss.difficulty)
    commit_move(report.chosen, report)


def human_allowed():
    return (not ss.result and
            (ss.mode == MODES[2] or
             (ss.mode == MODES[0] and ss.turn == ss.side)))


def human_move(index: int):
    if not human_allowed() or ss.board[index]:
        return
    commit_move(index)
    if not ss.result and ss.mode == MODES[0]:
        ai_move()


def toggle_auto():
    if ss.mode == MODES[1] and not ss.result:
        ss.auto = not ss.auto


def benchmark():
    # Compare exactly the same initial board, player, move ordering and
    # full search horizon. Never compare two different game positions.
    board = ss.report.board if ss.report else ss.board
    player = ss.report.player if ss.report else ss.turn
    if outcome(board)[0] is None:
        plain = analyze(board, player, "Minimax", "Expert")
        pruned = analyze(board, player, "Alpha-beta pruning", "Expert")
        ss.benchmark = (plain, pruned)


# ─────────────────────────────────────────────────────────────────────────────
# 3. VISUAL SYSTEM — custom Streamlit design, responsive & two themes
# ─────────────────────────────────────────────────────────────────────────────

STYLE = """
<style>
:root {
  --bg:#0e1011; --panel:#171a1c; --panel2:#202426; --text:#f1f3f0;
  --muted:#a6aca9; --line:#303638; --x:#79e2bf; --o:#c7b5ff;
  --accent:#d8f67d; --accent-ink:#182005; --win:#d8f67d;
  --shadow:0 14px 38px #0003; color-scheme:dark;
}
@media(prefers-color-scheme:light){
 :root[data-ai-theme="system"] {color-scheme:light}
}
.stApp {
  background:radial-gradient(ellipse at 10% 0%,#242a26 0%,transparent 45%),var(--bg);
  color:var(--text);
}
.stApp [data-testid="stHeader"] {background:transparent}
[data-testid="stToolbar"], #MainMenu, footer {visibility:hidden}
[data-testid="stAppViewBlockContainer"] {max-width:1250px;padding:1.15rem 2.5rem 3rem}
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label,
.stApp [data-testid="stMarkdownContainer"] {color:var(--text)}
.stApp [data-testid="stWidgetLabel"] p {color:var(--muted);font-size:.77rem;font-weight:600}
.stApp [data-testid="stMarkdownContainer"] a {color:var(--x)}
.stApp [data-testid="stCaptionContainer"] p {color:var(--muted)}
.stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div,
.stApp [data-testid="stRadio"] [role="radiogroup"] {
 background:var(--panel);color:var(--text);border:1px solid var(--line);
 border-radius:12px;
}
.stApp [data-baseweb="select"] input,.stApp [data-baseweb="select"] span,
.stApp [data-baseweb="select"] svg {color:var(--text);fill:var(--text)}
.stApp [data-testid="stRadio"] [role="radiogroup"] {padding:5px 12px}
[data-baseweb="popover"] [role="listbox"],[data-baseweb="popover"] [role="option"] {
 background:var(--panel);color:var(--text);
}
[data-baseweb="popover"] [role="option"]:hover,[data-baseweb="popover"] [aria-selected="true"] {
 background:var(--panel2);color:var(--text);
}
.stApp [data-testid="stButton"] button[kind] {
 border:1px solid var(--line);background:var(--panel2);color:var(--text);
 min-height:42px;border-radius:11px;font-weight:650;transition:background .18s,transform .18s,border-color .18s;
}
.stApp [data-testid="stButton"] button[kind]:hover:not(:disabled) {
 border-color:var(--muted);transform:translateY(-1px);background:var(--panel);
}
.stApp [data-testid="stButton"] button[kind]:active:not(:disabled) {transform:scale(.985)}
.stApp [data-testid="stButton"] button[kind="primary"] {
 background:var(--accent);color:var(--accent-ink);border-color:var(--accent);
}
.stApp [data-testid="stButton"] button[kind="primary"] p {color:var(--accent-ink)}
.stApp [data-testid="stButton"] button[kind]:disabled {opacity:.55}
.stApp [data-testid="stVerticalBlockBorderWrapper"] > div,
.stApp [data-testid="stVerticalBlock"][border="true"] {border-color:var(--line)}
.st-key-gameboard {
 padding:16px 18px 12px;background:var(--panel);border:1px solid var(--line);
 border-radius:24px;box-shadow:var(--shadow);max-width:470px;margin-inline:auto;width:100%;
}
.st-key-gameboard [data-testid="stVerticalBlock"] {gap:8px}
.st-key-gameboard [data-testid="stHorizontalBlock"] {gap:8px;flex-wrap:nowrap!important}
.st-key-gameboard [data-testid="stColumn"] {min-width:0!important;flex:1 1 0!important}
.st-key-gameboard [data-testid="stButton"] button[kind] {
 aspect-ratio:1.12;width:100%;min-height:0;padding:0;border-radius:15px;
 border:1px solid var(--line);background:var(--panel2);box-shadow:inset 0 1px 0 #ffffff08;
}
.st-key-gameboard [data-testid="stButton"] button[kind] p {
 font-size:clamp(2.2rem,5.3vw,4rem);line-height:1.05;font-weight:700;
 letter-spacing:-.07em;color:var(--muted);
}
.st-key-gameboard [data-testid="stButton"] button[kind]:disabled {opacity:1}
.st-key-gameboard [class*="_x_"] button[kind] p {color:var(--x)!important}
.st-key-gameboard [class*="_o_"] button[kind] p {color:var(--o)!important}
.st-key-gameboard [class*="_winning_"] button[kind] {border-color:var(--win);background:color-mix(in srgb,var(--win) 12%,var(--panel2))}
.st-key-gameboard [class*="_latest_"] button[kind] p {animation:mark-in .3s cubic-bezier(.2,.8,.2,1) both}
.st-key-gameboard [class*="_blank_"] button[kind]:not(:disabled):hover {background:color-mix(in srgb,var(--accent) 10%,var(--panel2));border-color:var(--accent)}
@keyframes mark-in {from {transform:scale(.45);opacity:0} to {transform:scale(1);opacity:1}}
@keyframes enter {from {opacity:0;transform:translateY(8px)} to {opacity:1;transform:translateY(0)}}
.headline {display:flex;align-items:center;gap:13px;margin:0 0 9px;padding:5px 0 12px;border-bottom:1px solid var(--line)}
.brandmark {width:44px;height:44px;display:grid;place-items:center;background:var(--accent);color:var(--accent-ink);border-radius:13px;font-weight:850;font-size:26px;flex:none;letter-spacing:-.07em}
.headline h1 {font-size:1.35rem;margin:0;line-height:1.15;letter-spacing:-.035em}
.headline .sub {font-size:.75rem;color:var(--muted);margin-top:5px}
.hero {display:flex;align-items:flex-end;justify-content:space-between;padding:13px 0 5px}
.hero h2 {font-size:clamp(1.8rem,4vw,2.35rem);line-height:1.07;letter-spacing:-.05em;margin:0}
.hero p {margin:7px 0 0;color:var(--muted);font-size:.9rem}
.status {display:flex;align-items:center;justify-content:space-between;gap:10px;padding:15px 16px;margin-bottom:2px;border-radius:14px;border:1px solid var(--line);background:var(--panel)}
.status strong {font-size:1rem}
.status small {color:var(--muted);font-size:.76rem}
.turn-dot {display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:9px}
.status .turn-dot.x {background:var(--x);box-shadow:0 0 12px var(--x)}
.status .turn-dot.o {background:var(--o);box-shadow:0 0 12px var(--o)}
.status .turn-dot.done {background:var(--accent)}
.cardgrid {display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:5px}
.statcard,.insight {background:var(--panel);border:1px solid var(--line);border-radius:15px;padding:15px}
.statcard span {display:block;color:var(--muted);font-size:.76rem}
.statcard strong {display:block;font-size:1.65rem;letter-spacing:-.04em;margin-top:5px;font-variant-numeric:tabular-nums}
.statcard .x {color:var(--x)} .statcard .o {color:var(--o)}
.insight {margin-bottom:12px;animation:enter .22s ease-out}
.insight h3 {font-size:1.04rem;margin:0 0 8px;letter-spacing:-.02em}
.insight p {font-size:.87rem;color:var(--muted);margin:0;line-height:1.55}
.insight b {color:var(--text)}
.section-label {font-weight:700;font-size:1rem;color:var(--text);margin:9px 0 3px}
.root-node {padding:10px 12px;text-align:center;border:1px solid var(--line);background:var(--panel2);border-radius:12px;font-size:.82rem;font-weight:650}
.tree-stem {height:18px;width:1px;margin:auto;background:var(--line)}
.candidates {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}
.candidate {border:1px solid var(--line);background:var(--panel2);border-radius:10px;padding:9px 10px;min-width:0}
.candidate.best {border-color:var(--accent);background:color-mix(in srgb,var(--accent) 7%,var(--panel2))}
.candidate header {display:flex;align-items:center;justify-content:space-between;gap:3px;font-size:.8rem;font-weight:700}
.candidate small {display:block;color:var(--muted);font-size:.67rem;margin-top:5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.score-pos {color:var(--x)} .score-neg {color:#f69a9a}
.variation {display:flex;gap:7px;flex-wrap:wrap;align-items:center;padding-top:6px}
.move-token {padding:6px 8px;border-radius:7px;border:1px solid var(--line);font-size:.74rem;background:var(--panel2);font-variant-numeric:tabular-nums}
.move-token.x {color:var(--x)} .move-token.o {color:var(--o)}
.arrow {color:var(--muted);font-size:.72rem}
.history {display:flex;gap:7px;flex-wrap:wrap;padding:9px 0}
.history .move-token {min-width:64px;text-align:center}
.barline {display:grid;grid-template-columns:90px 1fr 80px;gap:10px;align-items:center;margin:12px 0;font-size:.79rem}
.track {height:8px;border-radius:999px;background:var(--panel2);overflow:hidden}
.track span {display:block;height:100%;border-radius:999px;background:var(--accent);animation:enter .25s ease}
.barvalue {text-align:right;font-variant-numeric:tabular-nums}
.comparetable {display:grid;grid-template-columns:1.25fr 1fr 1fr;gap:8px;font-size:.77rem;margin-top:15px}
.comparetable div {padding:8px;border-bottom:1px solid var(--line)}
.comparetable .tblhead {color:var(--muted);font-weight:700}
.footer-note {color:var(--muted);font-size:.76rem;border-top:1px solid var(--line);padding-top:14px;margin-top:15px}
@media(max-width:700px){
 [data-testid="stAppViewBlockContainer"] {padding:1.1rem 1rem 2rem}
 .headline {padding-top:4px}
 .hero {display:block}
 .hero h2 {font-size:2rem}
 .st-key-gameboard {padding:11px;border-radius:18px}
 .st-key-gameboard [data-testid="stButton"] button[kind] p {font-size:clamp(1.9rem,11vw,4rem)}
 .statcard,.insight {padding:12px}
 .statcard strong {font-size:1.35rem}
 .barline {grid-template-columns:76px 1fr 64px;gap:6px}
}
@media(prefers-reduced-motion:reduce){
 *,*::before,*::after {animation:none!important;transition:none!important}
}
</style>
"""

LIGHT = """
<style>
:root {--bg:#f4f5f1;--panel:#fff;--panel2:#edf0eb;--text:#202622;
 --muted:#58635d;--line:#d9ded7;--x:#087d5a;--o:#6750b5;--accent:#274b30;
 --accent-ink:#fff;--win:#3a8150;--shadow:0 12px 30px #263b2110;color-scheme:light}
.stApp {background:radial-gradient(ellipse at 10% 0%,#dce9d5 0%,transparent 45%),var(--bg)}
.score-neg {color:#a73b48}
</style>
"""
SYSTEM = LIGHT.replace("<style>", "<style>@media(prefers-color-scheme:light){").replace("</style>", "}</style>")


def show_style():
    st.html(STYLE + (LIGHT if ss.appearance == "Light" else SYSTEM if ss.appearance == "System" else ""))


def stat(label: str, value: str, color: str = "") -> str:
    return f'<div class="statcard"><span>{escape(label)}</span><strong class="{color}">{escape(str(value))}</strong></div>'


def title(text: str):
    st.html(f'<div class="section-label">{escape(text)}</div>')


def insight(heading: str, body: str):
    st.html(f'<div class="insight"><h3>{escape(heading)}</h3><p>{body}</p></div>')


def player_name(player: str) -> str:
    if ss.mode == MODES[1]:
        return "AI"
    if ss.mode == MODES[2]:
        return "Player"
    return "You" if player == ss.side else "AI"


def render_board():
    if ss.result == "Draw":
        status, detail, dot = "Draw", "Neither player could force a win.", "done"
    elif ss.result:
        status, detail, dot = f"{ss.result} wins", f"{player_name(ss.result)} completed a winning line.", "done"
    else:
        status, detail, dot = f"{ss.turn} to move", player_name(ss.turn), ss.turn.lower()
    st.html(f'<div class="status"><strong><span class="turn-dot {dot}"></span>{status}</strong><small>{escape(detail)} · {len(ss.history)}/9</small></div>')
    latest = ss.history[-1][1] if ss.history else -1
    allowed = human_allowed()
    with st.container(key="gameboard"):
        for row in range(3):
            cols = st.columns(3, gap="small")
            for col, index in zip(cols, range(row*3, row*3+3)):
                mark = ss.board[index]
                state = mark.lower() if mark else "blank"
                extra = "winning_" if index in ss.win_line else "latest_" if index == latest else "normal_"
                with col:
                    st.button({"X": "×", "O": "○", EMPTY: "·"}[mark],
                              key=f"cell_{state}_{extra}{ss.round_id}_{index}",
                              help=f"{CELL_NAMES[index]}: {mark or 'empty'}",
                              disabled=bool(mark) or not allowed,
                              on_click=human_move, args=(index,), use_container_width=True)
    if ss.mode == MODES[1]:
        a, b, c = st.columns(3)
        a.button("Pause" if ss.auto else "Auto play", type="primary",
                 disabled=bool(ss.result), on_click=toggle_auto, use_container_width=True)
        b.button("Step", disabled=bool(ss.result) or ss.auto, on_click=ai_move,
                 use_container_width=True)
        c.button("New round", on_click=reset_round, use_container_width=True)
    else:
        a, b = st.columns(2)
        a.button("New round", type="primary", on_click=reset_round, use_container_width=True)
        b.button("Reset scores", on_click=clear_scores, use_container_width=True)
    st.html('<div class="cardgrid">'+stat("X wins",ss.scores["X"],"x")+
            stat("O wins",ss.scores["O"],"o")+stat("Draws",ss.scores["Draw"])+'</div>')
    if ss.mode == MODES[1]:
        st.button("Reset scores", on_click=clear_scores, use_container_width=True)
    title("Move history")
    if ss.history:
        tokens = "".join(f'<span class="move-token {p.lower()}">{n+1}. {p} · {CELL_NAMES[i]}</span>'
                         for n,(p,i,_) in enumerate(ss.history))
        st.html('<div class="history">'+tokens+'</div>')
    else:
        st.caption("Moves will appear here as the game progresses.")


def explanation(report: SearchReport) -> str:
    loc = CELL_NAMES[report.chosen]
    if report.random_move:
        return f"AI selected <b>{loc}</b> randomly from the available cells. No search tree was evaluated."
    if report.depth < sum(not v for v in report.board):
        return f"AI chose <b>{loc}</b> using a {report.depth}-ply lookahead and a heuristic for unfinished positions."
    if report.score > 0:
        result = f"a forced win in {100-report.score} plies against optimal opposition"
    elif report.score < 0:
        result = "a forced loss against optimal opposition; this choice delays defeat"
    else:
        result = "a draw against optimal opposition"
    return f"AI chose <b>{loc}</b>. Full-depth search predicts {result}."


def render_analysis():
    title("AI decision lab")
    report = ss.report
    if report is None:
        insight("Waiting for an AI move", "Play a move against the AI, or choose AI vs AI and press Step. The engine will explain its evaluated positions here.")
        return
    insight(f"{report.player} chose {CELL_NAMES[report.chosen]}", explanation(report))
    st.html('<div class="cardgrid">'+stat("Nodes",f"{report.nodes:,}")+
            stat("Cutoffs",f"{report.cutoffs:,}")+stat("Search time",f"{report.elapsed_ms:.1f} ms")+'</div>')
    if report.random_move:
        st.caption("Easy mode intentionally uses random moves instead of search.")
        return
    title("Search tree · candidate moves")
    cards = []
    for c in report.candidates:
        color = "score-pos" if c.score > 0 else "score-neg" if c.score < 0 else ""
        chosen = "best" if c.move == report.chosen else ""
        cards.append(f'<div class="candidate {chosen}"><header><span>{CELL_NAMES[c.move]}</span><span class="{color}">{c.score:+d}</span></header><small>{c.nodes:,} nodes{" · chosen" if chosen else ""}</small></div>')
    st.html(f'<div class="insight"><div class="root-node">{report.player} to move · {escape(report.algorithm)} · depth {report.depth}</div><div class="tree-stem"></div><div class="candidates">{"".join(cards)}</div></div>')
    st.caption("Scores are from the AI’s perspective. Positive favors the AI; negative favors its opponent. Zero is neutral. Each candidate uses a full search window.")
    options = [c.move for c in report.candidates]
    chosen = st.selectbox("Explore a candidate", options,
                          index=options.index(report.chosen),
                          format_func=lambda i: CELL_NAMES[i],
                          key=f"candidate_{ss.round_id}_{len(ss.history)}", disabled=ss.auto)
    candidate = next(c for c in report.candidates if c.move == chosen)
    marks = []
    p = report.player
    for idx in candidate.variation:
        marks.append(f'<span class="move-token {p.lower()}">{p} · {CELL_NAMES[idx]}</span>')
        p = opponent(p)
    st.html(f'<div class="insight"><h3>Principal variation</h3><p>One predicted continuation under optimal play within the search horizon.</p><div class="variation">{"<span class=arrow>→</span>".join(marks)}</div></div>')
    st.caption(f"{report.skipped:,} immediate sibling branches skipped by cutoffs; descendant positions within those branches are not counted as visited.")


def render_benchmark():
    title("Algorithm comparison")
    st.caption("Measure both algorithms on the same position at full depth. Uses the last AI decision, or the current board before the first decision.")
    st.button("Run benchmark", on_click=benchmark, disabled=ss.auto or bool(ss.result and ss.report is None), use_container_width=True)
    if not ss.benchmark:
        return
    plain, pruned = ss.benchmark
    saved = 100*(1-pruned.nodes/max(1,plain.nodes))
    max_nodes = max(plain.nodes,pruned.nodes,1)
    bars = "".join(
        f'<div class="barline"><span>{label}</span><div class="track"><span style="width:{100*r.nodes/max_nodes:.2f}%"></span></div><span class="barvalue">{r.nodes:,}</span></div>'
        for label,r in (("Minimax",plain),("Alpha-beta",pruned))
    )
    rows = [("Metric","Minimax","Alpha-beta"), ("Nodes",f"{plain.nodes:,}",f"{pruned.nodes:,}"),
            ("Cutoffs",str(plain.cutoffs),str(pruned.cutoffs)), ("Search time",f"{plain.elapsed_ms:.2f} ms",f"{pruned.elapsed_ms:.2f} ms"),
            ("Best move",CELL_NAMES[plain.chosen],CELL_NAMES[pruned.chosen]), ("Score",str(plain.score),str(pruned.score))]
    cells = "".join(f'<div class="{"tblhead" if i == 0 else ""}">{escape(str(value))}</div>' for i,row in enumerate(rows) for value in row)
    st.html(f'<div class="insight"><h3>{saved:.1f}% fewer visited nodes</h3><p>Position: {plain.player} to move · {sum(bool(x) for x in plain.board)} occupied cells · depth {plain.depth}</p>{bars}<div class="comparetable">{cells}</div></div>')
    st.caption("Node counts include the root and all visited positions, including repeated positions reached by different move sequences. Timings are measured locally and may vary.")


def render_settings():
    a,b,c,d,e = st.columns([1.15,1.35,1,0.8,0.7],gap="small")
    a.selectbox("Game mode",MODES,key="mode",on_change=reset_round)
    b.selectbox("AI algorithm",ALGORITHMS,key="algorithm",on_change=reset_round,
                disabled=ss.mode == MODES[2])
    c.selectbox("Difficulty",DIFFICULTIES,key="difficulty",on_change=reset_round,
                disabled=ss.mode == MODES[2])
    d.selectbox("Appearance",("Dark","Light","System"),key="appearance")
    e.selectbox("Play as",("X","O"),key="side",on_change=reset_round,disabled=ss.mode != MODES[0])
    st.caption("Expert: full search · Intermediate: three-ply lookahead · Easy: random moves. Changing game settings starts a new round.")


def main():
    st.set_page_config(page_title="TicTac AI | Search Lab",page_icon="◉",layout="wide",
                       initial_sidebar_state="collapsed")
    initialize()
    show_style()
    st.html('<div class="headline"><div class="brandmark">×○</div><div><h1>TicTac AI</h1><div class="sub">Adversarial search laboratory</div></div></div>')
    render_settings()

    # A full rerun updates the interval when autoplay is toggled.
    ss.auto_schedule = ss.auto

    @st.fragment(run_every=0.9 if ss.auto else None)
    def game_workspace():
        if ss.auto != ss.auto_schedule:
            st.rerun()
        # Also handle new rounds triggered from a fragment button.
        if ss.mode == MODES[0] and not ss.result and ss.turn != ss.side:
            ai_move()
        # One AI move per timed fragment tick, without blocking the app.
        was_auto = ss.auto
        if was_auto and ss.mode == MODES[1] and not ss.result:
            ai_move()
        if was_auto and not ss.auto:
            st.rerun()
        left,right = st.columns([1.1,1],gap="large")
        with left:
            title("Game board")
            render_board()
        with right:
            render_analysis()
            render_benchmark()
        st.html('<div class="footer-note">TicTac AI · Python search engine · Minimax / Alpha-beta pruning · No API key required</div>')
    game_workspace()


if __name__ == "__main__":
    main()
