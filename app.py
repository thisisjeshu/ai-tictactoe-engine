"""TicTac AI 2.0 — interactive adversarial search and learning laboratory.
Run: python -m streamlit run app.py
Requires Streamlit 1.54; all AI algorithms are original pure-Python implementations.
"""
from __future__ import annotations
import csv
import io
import json
import math
import random
import time
from dataclasses import dataclass, field
from functools import lru_cache
from html import escape
from typing import Optional
import streamlit as st

EMPTY = ""
WIN_LINES = ((0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6))
MOVE_ORDER = (4,0,2,6,8,1,3,5,7)
CELL_NAMES = ("A1","B1","C1","A2","B2","C2","A3","B3","C3")
AB, MM, MEMO, SYM, MCTS, RANDOM, QLEARN = ("Alpha-beta pruning", "Minimax", "Memoized minimax", "Symmetry minimax", "Monte Carlo tree search", "Random", "Q-learning")
EXACT = (AB, MM, MEMO, SYM)
BASE_ALGOS = EXACT + (MCTS, RANDOM)
ALGORITHMS = BASE_ALGOS + (QLEARN,)
DIFFICULTIES = ("Easy","Intermediate","Expert")
MODES = ("Human vs AI","AI vs AI","Human vs Human")
ORDERINGS = ("Center first","Tactical","Row major","Reverse")
VIEWS = ("Play","Position lab","Arena","Learning lab","Guide")
Board = tuple[str,...]
QTable = dict[tuple[Board,str,int],float]
BLANK: Board = (EMPTY,)*9

def opponent(player): return "O" if player=="X" else "X"

def outcome(board):
    for line in WIN_LINES:
        a,b,c=line
        if board[a] and board[a]==board[b]==board[c]:
            return board[a],line
    return ("Draw",()) if all(board) else (None,())

def legal_moves(board): return tuple(i for i in MOVE_ORDER if not board[i])

def raw_play(board,i,p): return board[:i]+(p,)+board[i+1:]

def play(board,i,p):
    if p not in ("X","O") or not 0<=i<9 or board[i] or outcome(board)[0]:
        raise ValueError("Illegal move.")
    return raw_play(board,i,p)

def heuristic(board,root):
    score=0
    for line in WIN_LINES:
        own=sum(board[i]==root for i in line)
        other=sum(board[i]==opponent(root) for i in line)
        if not other: score+=(0,2,10,0)[own]
        if not own: score-=(0,2,10,0)[other]
    return score

def ordered_moves(board,turn,ordering="Center first"):
    moves=legal_moves(board)
    if ordering=="Row major": return tuple(sorted(moves))
    if ordering=="Reverse": return moves[::-1]
    if ordering=="Tactical":
        def priority(i):
            if outcome(raw_play(board,i,turn))[0]==turn: return 0
            if outcome(raw_play(board,i,opponent(turn)))[0]==opponent(turn): return 1
            return 2
        return tuple(sorted(moves,key=priority))
    return moves

def transforms():
    result=[]
    for reflection in (False,True):
        for rotations in range(4):
            indices=[]
            for idx in range(9):
                r,c=divmod(idx,3)
                if reflection: c=2-c
                for _ in range(rotations): r,c=c,2-r
                indices.append(3*r+c)
            result.append(tuple(indices))
    return tuple(result)
TRANSFORMS=transforms()

@lru_cache(maxsize=30000)
def canonical(board):
    return min(tuple(board[i] for i in idxs) for idxs in TRANSFORMS)

@dataclass
class SearchStats:
    nodes:int=0
    cutoffs:int=0
    skipped:int=0
    cache_hits:int=0
    trace:list=field(default_factory=list)
    trace_limit:int=0
    trace_depth:int=3
    trace_omitted:int=0

    def event(self, board, turn, ply, event, alpha=None, beta=None, score=None, move=None):
        if not self.trace_limit or ply>self.trace_depth: return
        if len(self.trace)>=self.trace_limit:
            self.trace_omitted+=1
            return
        self.trace.append(dict(board=board,turn=turn,ply=ply,event=event,alpha=alpha,beta=beta,score=score,move=move))

@dataclass(frozen=True)
class Candidate:
    move:int
    score:float
    nodes:int=0
    variation:tuple[int,...]=()
    visits:int=0
    wins:int=0
    draws:int=0
    losses:int=0

@dataclass(frozen=True)
class SearchReport:
    board:Board
    player:str
    algorithm:str
    depth:int
    chosen:int
    score:Optional[float]
    nodes:int
    cutoffs:int
    skipped:int
    elapsed_ms:float
    candidates:tuple[Candidate,...]
    kind:str="exact"
    cache_hits:int=0
    rollouts:int=0
    ordering:str="Center first"
    trace:tuple=()
    trace_omitted:int=0

def terminal_value(board,root,ply):
    result,_=outcome(board)
    if result==root: return 100-ply
    if result==opponent(root): return -100+ply
    if result=="Draw": return 0
    return None

def search(board,turn,root,depth,ply,alpha,beta,prune,stats,ordering):
    stats.nodes+=1
    stats.event(board,turn,ply,"Enter",alpha,beta)
    result=terminal_value(board,root,ply)
    if result is not None or depth==0:
        result=heuristic(board,root) if result is None else result
        stats.event(board,turn,ply,"Evaluate",alpha,beta,result)
        return result,()
    maximizing=turn==root
    best=-1000 if maximizing else 1000
    line=()
    moves=ordered_moves(board,turn,ordering)
    for j,i in enumerate(moves):
        value,child_line=search(raw_play(board,i,turn),opponent(turn),root,depth-1,ply+1,alpha,beta,prune,stats,ordering)
        if (maximizing and value>best) or (not maximizing and value<best):
            best,line=value,(i,)+child_line
        if prune:
            if maximizing: alpha=max(alpha,best)
            else: beta=min(beta,best)
            if alpha>=beta and j+1<len(moves):
                stats.cutoffs+=1
                stats.skipped+=len(moves)-j-1
                stats.event(board,turn,ply,"Cutoff",alpha,beta,best,i)
                break
    stats.event(board,turn,ply,"Return",alpha,beta,best)
    return best,line

def memo_value(board,turn,root,depth,ply,stats,memo,symmetry,ordering):
    stats.nodes+=1
    key=(canonical(board) if symmetry else board,turn,depth)
    if key in memo:
        stats.cache_hits+=1
        return memo[key]
    value=terminal_value(board,root,ply)
    if value is None:
        if depth==0: value=heuristic(board,root)
        else:
            scores=[memo_value(raw_play(board,i,turn),opponent(turn),root,depth-1,ply+1,stats,memo,symmetry,ordering) for i in ordered_moves(board,turn,ordering)]
            value=(max if turn==root else min)(scores)
    memo[key]=value
    return value

def memo_line(board,turn,root,depth,memo,symmetry,ordering):
    """Recover a legal optimal continuation from exact cached scalar values.
    Cache keys do not store coordinates, so rotations/reflections remain safe.
    """
    result=[]
    while depth>0 and not outcome(board)[0]:
        moves=ordered_moves(board,turn,ordering)
        def value(i):
            child=raw_play(board,i,turn)
            return memo[(canonical(child) if symmetry else child,opponent(turn),depth-1)]
        i=(max if turn==root else min)(moves,key=value)
        result.append(i)
        board=raw_play(board,i,turn)
        turn=opponent(turn)
        depth-=1
    return tuple(result)

@dataclass
class MCNode:
    board:Board
    turn:str
    move:int=-1
    children:list=field(default_factory=list)
    untried:list=field(default_factory=list)
    visits:int=0
    reward:float=0.
    wins:int=0
    draws:int=0
    losses:int=0

def mc_node(board,turn,move=-1):
    return MCNode(board,turn,move,untried=list(legal_moves(board)) if not outcome(board)[0] else [])

def mcts(board,player,budget,rng):
    root=mc_node(board,player)
    created=1
    for _ in range(budget):
        node=root
        path=[node]
        # UCT: the opponent is also seeking its own success, not the root's.
        while not node.untried and node.children:
            def uct(c):
                mean=c.reward/c.visits
                exploitation=mean if node.turn==player else 1-mean
                return exploitation+math.sqrt(2*math.log(max(1,node.visits))/c.visits)
            node=max(node.children,key=uct)
            path.append(node)
        if node.untried:
            i=rng.choice(node.untried)
            node.untried.remove(i)
            child=mc_node(raw_play(node.board,i,node.turn),opponent(node.turn),i)
            node.children.append(child)
            node=child
            path.append(node)
            created+=1
        b,p=node.board,node.turn
        result=outcome(b)[0]
        while not result:
            b=raw_play(b,rng.choice(legal_moves(b)),p)
            p=opponent(p)
            result=outcome(b)[0]
        reward=1. if result==player else .5 if result=="Draw" else 0.
        for visited in path:
            visited.visits+=1
            visited.reward+=reward
            if result==player: visited.wins+=1
            elif result=="Draw": visited.draws+=1
            else: visited.losses+=1
    candidates=[]
    for node in root.children:
        seq=[node.move]
        child=node
        while child.children:
            child=max(child.children,key=lambda c:c.visits)
            seq.append(child.move)
        candidates.append(Candidate(node.move,100*node.reward/node.visits,visits=node.visits,variation=tuple(seq),wins=node.wins,draws=node.draws,losses=node.losses))
    # Most-visited child is the standard robust choice, not a guarantee.
    chosen=max(candidates,key=lambda c:(c.visits,c.score))
    return chosen,tuple(sorted(candidates,key=lambda c:MOVE_ORDER.index(c.move))),created

def q_value(table,board,player,i): return table.get((board,player,i),0.)
def q_action(table,board,player): return max(legal_moves(board),key=lambda i:q_value(table,board,player,i))

def analyze(board,player,algorithm,difficulty="Expert",*,ordering="Center first",budget=1500,depth_override=None,rng=None,q_table=None,trace=False):
    if outcome(board)[0] or not legal_moves(board): raise ValueError("Position is finished.")
    rng=rng or random.Random()
    start=time.perf_counter()
    moves=ordered_moves(board,player,ordering)
    if algorithm==RANDOM or (difficulty=="Easy" and algorithm in EXACT and depth_override is None):
        i=rng.choice(moves)
        return SearchReport(board,player,RANDOM,0,i,None,0,0,0,(time.perf_counter()-start)*1000,(),kind="random")
    if algorithm==MCTS:
        count=max(20,int(budget))
        chosen,candidates,nodes=mcts(board,player,count,rng)
        return SearchReport(board,player,MCTS,0,chosen.move,chosen.score,nodes,0,0,(time.perf_counter()-start)*1000,candidates,kind="mcts",rollouts=count)
    if algorithm==QLEARN:
        table=q_table or {}
        candidates=tuple(Candidate(i,q_value(table,board,player,i),variation=(i,)) for i in legal_moves(board))
        chosen=max(candidates,key=lambda c:c.score)
        return SearchReport(board,player,QLEARN,0,chosen.move,chosen.score,0,0,0,(time.perf_counter()-start)*1000,candidates,kind="q")
    if algorithm not in EXACT: raise ValueError("Unknown algorithm.")
    depth=min(len(moves),max(1,int(depth_override))) if depth_override is not None else len(moves) if difficulty=="Expert" else min(3,len(moves))
    stats=SearchStats(nodes=1,trace_limit=700 if trace and algorithm in (AB,MM) else 0)
    stats.event(board,player,0,"Root")
    candidates=[]
    memo={}
    for i in moves:
        before=stats.nodes
        child=raw_play(board,i,player)
        if algorithm in (MEMO,SYM):
            sym=algorithm==SYM
            score=memo_value(child,opponent(player),player,depth-1,1,stats,memo,sym,ordering)
            line=memo_line(child,opponent(player),player,depth-1,memo,sym,ordering)
        else:
            score,line=search(child,opponent(player),player,depth-1,1,-1000,1000,algorithm==AB,stats,ordering)
        candidates.append(Candidate(i,float(score),stats.nodes-before,(i,)+line))
    chosen=max(candidates,key=lambda c:c.score)
    return SearchReport(board,player,algorithm,depth,chosen.move,chosen.score,stats.nodes,stats.cutoffs,stats.skipped,(time.perf_counter()-start)*1000,tuple(candidates),cache_hits=stats.cache_hits,ordering=ordering,trace=tuple(stats.trace),trace_omitted=stats.trace_omitted)

def parse_position(sequence):
    board=BLANK
    p="X"
    history=[]
    for token in sequence.replace(","," ").upper().split():
        if token not in CELL_NAMES: raise ValueError(f"Unknown cell: {token}. Use A1 through C3.")
        idx=CELL_NAMES.index(token)
        if board[idx]: raise ValueError(f"{token} is already occupied.")
        if outcome(board)[0]: raise ValueError("The sequence continues after the game ended.")
        board=play(board,idx,p)
        history.append((p,idx,None))
        p=opponent(p)
    return board,p,history

@lru_cache(maxsize=20000)
def optimal_position(board,turn):
    if outcome(board)[0]: return -1
    return analyze(board,turn,SYM).chosen

def train_q(episodes,seed,alpha=.25,gamma=.95,progress=None):
    """Learn action values from the agent's own turn to its next turn.
    Each episode alternates the learner's side; opponent plays randomly.
    No terminal state bootstrapping. Evaluation uses a separate RNG.
    """
    table:QTable={}
    rng=random.Random(seed)
    curve=[]
    block={"Win":0,"Draw":0,"Loss":0}
    interval=max(1,episodes//20)
    for episode in range(episodes):
        side="X" if episode%2==0 else "O"
        board=BLANK
        if side=="O": board=raw_play(board,rng.choice(legal_moves(board)),"X")
        eps=.9-(.82*episode/max(1,episodes-1))
        while True:
            move=rng.choice(legal_moves(board)) if rng.random()<eps else q_action(table,board,side)
            key=(board,side,move)
            next_board=raw_play(board,move,side)
            result=outcome(next_board)[0]
            if not result:
                next_board=raw_play(next_board,rng.choice(legal_moves(next_board)),opponent(side))
                result=outcome(next_board)[0]
            if result:
                target=1. if result==side else 0. if result=="Draw" else -1.
            else:
                target=gamma*max(q_value(table,next_board,side,i) for i in legal_moves(next_board))
            old=table.get(key,0.)
            table[key]=old+alpha*(target-old)
            board=next_board
            if result:
                block["Win" if result==side else "Draw" if result=="Draw" else "Loss"]+=1
                break
        if (episode+1)%interval==0 or episode+1==episodes:
            n=sum(block.values())
            curve.append({"Episode":episode+1,**{k:round(v/n*100,2) for k,v in block.items()}})
            block={"Win":0,"Draw":0,"Loss":0}
            if progress: progress((episode+1)/episodes)
    return table,curve

def evaluate_q(table,seed,games=60):
    rng=random.Random(seed+48271)
    rows=[]
    for against in (RANDOM,SYM):
        counts={"Win":0,"Draw":0,"Loss":0}
        for game in range(games):
            side="X" if game%2==0 else "O"
            b=BLANK;p="X";result=None
            while not result:
                if p==side: i=q_action(table,b,p)
                elif against==RANDOM: i=rng.choice(legal_moves(b))
                else: i=optimal_position(b,p)
                b=raw_play(b,i,p);p=opponent(p)
                result=outcome(b)[0]
            counts["Win" if result==side else "Draw" if result=="Draw" else "Loss"]+=1
        rows.append({"Opponent":against,"Games":games,**counts})
    return rows

def csv_data(rows):
    if not rows: return ""
    buffer=io.StringIO()
    writer=csv.DictWriter(buffer,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
    return buffer.getvalue()

def run_arena(a,b,games,opening,budget,seed,table,progress=None):
    rng=random.Random(seed)
    entries=[]; totals={"Agent A":0,"Agent B":0,"Draw":0}
    for n in range(games):
        agents={"X":a,"O":b} if n%2==0 else {"X":b,"O":a}
        roles={"X":"Agent A","O":"Agent B"} if n%2==0 else {"X":"Agent B","O":"Agent A"}
        board=BLANK;p="X";result=None;sequence=[];node_counts={"Agent A":0,"Agent B":0};elapsed={"Agent A":0.,"Agent B":0.}
        opening_rng=random.Random(seed+1000003*(n//2+1))
        for _ in range(opening):
            i=opening_rng.choice(legal_moves(board));sequence.append(CELL_NAMES[i]);board=raw_play(board,i,p);p=opponent(p)
        # Each pair of games shares the same seeded opening with swapped roles.
        while not result:
            rep=analyze(board,p,agents[p],budget=budget,rng=rng,q_table=table)
            role=roles[p]
            node_counts[role]+=rep.nodes;elapsed[role]+=rep.elapsed_ms
            sequence.append(CELL_NAMES[rep.chosen]);board=raw_play(board,rep.chosen,p);p=opponent(p)
            result=outcome(board)[0]
        winner="Draw" if result=="Draw" else roles[result]
        totals[winner]+=1
        entries.append({"Game":n+1,"X":agents["X"],"O":agents["O"],"Winner":winner,"Result":result,"A nodes":node_counts["Agent A"],"B nodes":node_counts["Agent B"],"A ms":round(elapsed["Agent A"],2),"B ms":round(elapsed["Agent B"],2),"Moves":" ".join(sequence)})
        if progress: progress((n+1)/games)
    return totals,entries

# -----------------------------------------------------------------------------
# Session controller
# -----------------------------------------------------------------------------
ss=st.session_state

def initialize():
    defaults=dict(board=BLANK,turn="X",result=None,win_line=(),history=[],report=None,scores={"X":0,"O":0,"Draw":0},mode=MODES[0],algorithm=AB,algorithm_o=MCTS,difficulty="Expert",side="X",appearance="Dark",auto=False,benchmark=None,round_id=0,view="Play",ordering=ORDERINGS[0],simulations=1500,playback_speed="Normal",hint=None,undo_stack=[],redo_stack=[],q_table={},q_curve=[],q_eval=[],training_config=None,arena_result=None,lab_report=None,lab_benchmark=None,loaded_position=False,round_log=[])
    for k,v in defaults.items():
        if k not in ss: ss[k]=v
    # Keep game settings when another workspace hides their widgets.
    for k in ("mode","algorithm","algorithm_o","difficulty","side","ordering","simulations","playback_speed"):
        ss[k]=ss[k]

def reset_round():
    ss.board=BLANK;ss.turn="X";ss.result=None;ss.win_line=();ss.history=[]
    ss.report=None;ss.benchmark=None;ss.auto=False;ss.hint=None
    ss.undo_stack=[];ss.redo_stack=[];ss.loaded_position=False;ss.round_id+=1

def clear_scores():
    ss.scores={"X":0,"O":0,"Draw":0};ss.round_log=[];reset_round()

def snapshot():
    return (ss.board,ss.turn,ss.result,ss.win_line,tuple(ss.history),ss.report,dict(ss.scores),list(ss.round_log))
def restore(s):
    ss.board,ss.turn,ss.result,ss.win_line,hist,ss.report,ss.scores,ss.round_log=s
    ss.history=list(hist);ss.auto=False;ss.hint=None;ss.benchmark=None
def save_turn():
    ss.undo_stack=ss.undo_stack+[snapshot()];ss.redo_stack=[]
def undo():
    if ss.undo_stack:
        ss.redo_stack=ss.redo_stack+[snapshot()]
        s=ss.undo_stack[-1];ss.undo_stack=ss.undo_stack[:-1];restore(s)
def redo():
    if ss.redo_stack:
        ss.undo_stack=ss.undo_stack+[snapshot()]
        s=ss.redo_stack[-1];ss.redo_stack=ss.redo_stack[:-1];restore(s)

def commit_move(index,report=None):
    p=ss.turn
    ss.board=play(ss.board,index,p)
    ss.history=ss.history+[(p,index,report)]
    if report: ss.report=report
    ss.hint=None;ss.benchmark=None
    ss.result,ss.win_line=outcome(ss.board)
    if ss.result:
        ss.scores={**ss.scores,ss.result:ss.scores[ss.result]+1}
        ss.round_log=ss.round_log+[{"Round":ss.round_id+1,"Mode":ss.mode,"Result":ss.result,"Moves":" ".join(CELL_NAMES[i] for _,i,_ in ss.history)}]
        ss.auto=False
    else: ss.turn=opponent(p)

def ai_move(record=True):
    if ss.result: return
    if record: save_turn()
    algorithm=ss.algorithm_o if ss.mode==MODES[1] and ss.turn=="O" else ss.algorithm
    rep=analyze(ss.board,ss.turn,algorithm,ss.difficulty,ordering=ss.ordering,budget=ss.simulations,q_table=ss.q_table)
    commit_move(rep.chosen,rep)

def human_allowed():
    return not ss.result and (ss.mode==MODES[2] or (ss.mode==MODES[0] and ss.turn==ss.side))

def human_move(i):
    if not human_allowed() or ss.board[i]: return
    save_turn();commit_move(i)
    if not ss.result and ss.mode==MODES[0]: ai_move(False)

def toggle_auto():
    if ss.mode==MODES[1] and not ss.result: ss.auto=not ss.auto

def stop_auto(): ss.auto=False

def hint_move():
    if not ss.result:
        ss.hint=analyze(ss.board,ss.turn,SYM)

def get_benchmark(board,player,ordering,budget):
    # Four exact methods share a full depth horizon and root-child windows.
    # MCTS is intentionally reported separately as an approximate method.
    reports=[]
    for algo in (MM,AB,MEMO,SYM,MCTS):
        if algo==SYM: canonical.cache_clear()
        reports.append(analyze(board,player,algo,ordering=ordering,budget=budget,rng=random.Random(42)))
    return tuple(reports)

def benchmark():
    b,p=(ss.report.board,ss.report.player) if ss.report else (ss.board,ss.turn)
    if not outcome(b)[0]: ss.benchmark=get_benchmark(b,p,ss.ordering,ss.simulations)

def load_position(board,turn,history):
    reset_round()
    ss.board=board;ss.turn=turn;ss.history=list(history)
    ss.result,ss.win_line=outcome(board)
    ss.loaded_position=True
    ss.mode=MODES[2]
    ss.view="Play"

# -----------------------------------------------------------------------------
# The original visual system, extended for the new workspaces.
# -----------------------------------------------------------------------------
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


EXTRA_STYLE = """
<style>
.st-key-topnav [role="radiogroup"]{display:flex;flex-wrap:wrap;gap:12px;background:var(--panel);padding:10px 16px;border-radius:14px}
.st-key-gameboard [class*="_hint_"] button[kind]{border:2px dashed var(--accent);box-shadow:0 0 0 1px var(--accent)}
.lab-card{border:1px solid var(--line);background:var(--panel);padding:15px;border-radius:15px;margin:6px 0 10px}
.lab-card h3{font-size:1.05rem;margin:0 0 8px}
.mini-board{display:grid;grid-template-columns:repeat(3,1fr);gap:4px;width:min(100%,168px);margin:8px auto}
.mini-cell{aspect-ratio:1;display:grid;place-items:center;border:1px solid var(--line);border-radius:8px;background:var(--panel2);font-size:1.5rem;color:var(--muted);font-weight:700}
.mini-cell.x{color:var(--x)}.mini-cell.o{color:var(--o)}.mini-cell.win{border-color:var(--win)}
.mini-cell.focus{border:2px solid var(--accent)}
.tree-layout{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}
.tree-card{padding:10px;border:1px solid var(--line);border-radius:12px;background:var(--panel2)}
.tree-card.selected{border:2px solid var(--accent)}
.tree-card .mini-board{width:100%;max-width:100px;gap:2px}
.tree-card .mini-cell{font-size:1rem;border-radius:5px}
.tree-card strong{font-size:.85rem}
.tree-card small{display:block;color:var(--muted);font-size:.7rem;margin-top:5px}
.board-caption{text-align:center;font-size:.75rem;color:var(--muted)}
.report-row{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.report-tag{border-radius:999px;border:1px solid var(--line);padding:5px 9px;color:var(--muted);font-size:.74rem}
.stApp [data-testid="stExpander"] details{border-color:var(--line);background:var(--panel);border-radius:13px}
.stApp [data-testid="stExpander"] summary{color:var(--text)}
.stApp [data-testid="stTextInput"] input,.stApp [data-testid="stNumberInput"] input{color:var(--text);background:var(--panel)}
.stApp [data-testid="stDownloadButton"] button{background:var(--panel2);color:var(--text);border-color:var(--line);border-radius:10px}
.stApp [data-testid="stDownloadButton"] button p{color:var(--text)}
.stApp [data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:10px}
@media(max-width:700px){.tree-layout{grid-template-columns:repeat(3,minmax(0,1fr));gap:5px}.tree-card{padding:6px}.tree-card .mini-cell{font-size:.8rem}.tree-card small{font-size:.65rem}.st-key-topnav [role="radiogroup"]{gap:6px}}
</style>
"""

def algorithms(): return BASE_ALGOS+(QLEARN,) if ss.q_table else BASE_ALGOS

def board_html(board,focus=None):
    result,win=outcome(board)
    cells=[]
    for i,p in enumerate(board):
        classes="mini-cell "+(p.lower() if p else "")+(" win" if i in win else "")+(" focus" if i==focus else "")
        cells.append(f'<div class="{classes}">{ {"X":"×","O":"○","":"·"}[p] }</div>')
    return '<div class="mini-board">'+''.join(cells)+'</div>'

def report_score(report,score):
    if score is None:return "—"
    if report.kind=="mcts":return f"{score:.1f}%"
    if report.kind=="q":return f"{score:+.3f}"
    return f"{score:+.0f}"

def explanation(rep):
    loc=CELL_NAMES[rep.chosen]
    if rep.kind=="random": return f"Random policy chose <b>{loc}</b>; no game tree was searched."
    if rep.kind=="mcts": return f"MCTS selected <b>{loc}</b> by visit count after {rep.rollouts:,} simulations. Its {rep.score:.1f}% estimated reward includes half credit for draws. This is not a guaranteed outcome."
    if rep.kind=="q": return f"The learned policy selected <b>{loc}</b> using its highest stored action value. Unseen actions have value zero; this agent is not guaranteed to play optimally."
    if rep.depth<sum(not v for v in rep.board): return f"Chose <b>{loc}</b> using a {rep.depth}-ply search and a heuristic for unfinished positions."
    if rep.score>0: result=f"a forced win in {100-int(rep.score)} plies against optimal play"
    elif rep.score<0: result="a forced loss, delayed as long as possible"
    else: result="a draw against optimal play"
    return f"Chose <b>{loc}</b>. Full-depth search predicts {result}."

def player_name(p):
    if ss.mode==MODES[1]: return "AI"
    if ss.mode==MODES[2]: return "Player"
    return "You" if p==ss.side else "AI"

def render_board():
    if ss.result:
        status="Draw" if ss.result=="Draw" else f"{ss.result} wins"
        detail="Game complete";dot="done"
    else:
        status=f"{ss.turn} to move";detail=player_name(ss.turn);dot=ss.turn.lower()
    st.html(f'<div class="status"><strong><span class="turn-dot {dot}"></span>{status}</strong><small>{escape(detail)} · {len(ss.history)}/9</small></div>')
    latest=ss.history[-1][1] if ss.history else -1
    hint=ss.hint.chosen if ss.hint else -1
    with st.container(key="gameboard"):
        for r in range(3):
            cols=st.columns(3,gap="small")
            for col,i in zip(cols,range(r*3,r*3+3)):
                p=ss.board[i];state=p.lower() if p else "blank"
                extra="winning_" if i in ss.win_line else "latest_" if i==latest else "hint_" if i==hint else "normal_"
                with col:
                    st.button({"X":"×","O":"○",EMPTY:"·"}[p],key=f"cell_{state}_{extra}{ss.round_id}_{i}",help=f"{CELL_NAMES[i]}: {p or 'empty'}",disabled=bool(p) or not human_allowed(),on_click=human_move,args=(i,),use_container_width=True)
    if ss.mode==MODES[1]:
        a,b,c=st.columns(3)
        a.button("Pause" if ss.auto else "Auto play",type="primary",disabled=bool(ss.result),on_click=toggle_auto,use_container_width=True)
        b.button("Step",disabled=bool(ss.result) or ss.auto,on_click=ai_move,use_container_width=True)
        c.button("New round",on_click=reset_round,use_container_width=True)
    else:
        a,b=st.columns(2)
        a.button("New round",type="primary",on_click=reset_round,use_container_width=True)
        b.button("Optimal hint",disabled=bool(ss.result),on_click=hint_move,use_container_width=True)
        if ss.hint: st.caption(f"Optimal move for {ss.hint.player}: {CELL_NAMES[ss.hint.chosen]}. {report_score(ss.hint,ss.hint.score)} utility.")
    a,b,c=st.columns(3)
    a.button("Undo",disabled=not ss.undo_stack or ss.auto,on_click=undo,use_container_width=True)
    b.button("Redo",disabled=not ss.redo_stack or ss.auto,on_click=redo,use_container_width=True)
    c.button("Reset scores",on_click=clear_scores,use_container_width=True)
    st.html('<div class="cardgrid">'+stat("X wins",ss.scores["X"],"x")+stat("O wins",ss.scores["O"],"o")+stat("Draws",ss.scores["Draw"])+'</div>')
    title("Move history")
    if ss.history:
        tokens="".join(f'<span class="move-token {p.lower()}">{n+1}. {p} · {CELL_NAMES[i]}</span>' for n,(p,i,_) in enumerate(ss.history))
        st.html('<div class="history">'+tokens+'</div>')
        with st.expander("Replay game"):
            if len(ss.history)>0:
                step=st.slider("Replay move",0,len(ss.history),len(ss.history),key=f"replay_{ss.round_id}_{len(ss.history)}",disabled=ss.auto)
                b=BLANK
                for p,i,_ in ss.history[:step]: b=raw_play(b,i,p)
                st.html(board_html(b)+f'<div class="board-caption">After {step} of {len(ss.history)} moves</div>')
        entries=[{"Move":n+1,"Player":p,"Cell":CELL_NAMES[i],"Algorithm":r.algorithm if r else "Human / setup","Nodes":r.nodes if r else "","Time ms":round(r.elapsed_ms,3) if r else ""} for n,(p,i,r) in enumerate(ss.history)]
        st.download_button("Export game CSV",csv_data(entries),"tictac_game.csv","text/csv",use_container_width=True,disabled=ss.auto)
    else: st.caption("Moves will appear here.")
    if ss.round_log:
        st.download_button("Export session results",csv_data(ss.round_log),"tictac_results.csv","text/csv",use_container_width=True,disabled=ss.auto)

def render_report(rep,prefix="play",allow_trace=False):
    insight(f"{rep.player} · {rep.algorithm}",explanation(rep))
    if rep.kind=="random": return
    third=("Rollouts",f"{rep.rollouts:,}") if rep.kind=="mcts" else ("Available actions",str(len(rep.candidates))) if rep.kind=="q" else ("Cache hits",f"{rep.cache_hits:,}") if rep.algorithm in (MEMO,SYM) else ("Cutoffs",f"{rep.cutoffs:,}")
    st.html('<div class="cardgrid">'+stat("Tree nodes" if rep.kind=="mcts" else "Search calls",f"{rep.nodes:,}")+stat(third[0],third[1])+stat("Time",f"{rep.elapsed_ms:.1f} ms")+'</div>')
    title("Candidate positions")
    opts=[c.move for c in rep.candidates]
    chosen=st.selectbox("Inspect move",opts,index=opts.index(rep.chosen),format_func=lambda i:CELL_NAMES[i],key=f"{prefix}_option",disabled=ss.auto and prefix.startswith("play"))
    cards=[]
    for c in rep.candidates:
        child=raw_play(rep.board,c.move,rep.player)
        detail=f"{c.visits} visits · {c.wins}W/{c.draws}D/{c.losses}L" if rep.kind=="mcts" else f"{c.nodes:,} calls" if rep.kind=="exact" else "Learned value"
        label=" · best" if c.move==rep.chosen else ""
        cards.append(f'<div class="tree-card {"selected" if c.move==chosen else ""}"><strong>{CELL_NAMES[c.move]} · {report_score(rep,c.score)}</strong>{board_html(child,c.move)}<small>{escape(detail+label)}</small></div>')
    st.html('<div class="lab-card"><div class="root-node">'+escape(rep.player+" to move · "+rep.algorithm)+'</div><div class="tree-stem"></div><div class="tree-layout">'+''.join(cards)+'</div></div>')
    if rep.kind=="exact": st.caption("Exact root-child scores within the selected depth. Positive favors the acting player. Cache hits are included in search calls.")
    elif rep.kind=="mcts": st.caption("Percentage is estimated reward (win = 1, draw = 0.5, loss = 0), not win probability. The most-visited move is selected.")
    else: st.caption("Q values are learned reward estimates; unseen actions are zero.")
    candidate=next(c for c in rep.candidates if c.move==chosen)
    if candidate.variation:
        heading="Principal variation" if rep.kind=="exact" else "Most-visited continuation" if rep.kind=="mcts" else "Chosen action"
        p=rep.player;marks=[]
        for i in candidate.variation:
            marks.append(f'<span class="move-token {p.lower()}">{p} · {CELL_NAMES[i]}</span>');p=opponent(p)
        st.html(f'<div class="insight"><h3>{heading}</h3><div class="variation">{"<span class=arrow>→</span>".join(marks)}</div></div>')
    if rep.kind=="exact" and rep.cutoffs: st.caption(f"{rep.cutoffs:,} cutoffs skipped {rep.skipped:,} immediate sibling branches (not all descendant positions).")
    if allow_trace and rep.trace:
        title("Search trace")
        st.caption("Actual recursive search events at the first three plies, capped at 700 events. Root, entry, evaluation, return and cutoff are recorded; deeper nodes still contribute to the engine totals.")
        idx=st.slider("Trace event",0,len(rep.trace)-1,0,key=f"{prefix}_trace")
        event=rep.trace[idx]
        a,b=st.columns([1,1.4])
        a.html(board_html(event["board"]))
        b.markdown(f"**{event['event']} · depth {event['ply']}**")
        b.write({"Turn":event["turn"],"Alpha":event["alpha"],"Beta":event["beta"],"Utility":event["score"],"Cutoff move":CELL_NAMES[event["move"]] if event["move"] is not None else None})
        if rep.trace_omitted: st.caption(f"{rep.trace_omitted} additional shallow events exceeded the recording cap.")
        rows=[{**e,"board":"".join(x or "-" for x in e["board"])} for e in rep.trace]
        st.download_button("Export trace CSV",csv_data(rows),"search_trace.csv","text/csv",key=f"{prefix}_trace_csv")

def render_benchmark(reports,prefix):
    if not reports: return
    exact=[r for r in reports if r.kind=="exact"]
    baseline=exact[0]
    max_nodes=max(r.nodes for r in exact)
    bars="".join(f'<div class="barline"><span>{escape(r.algorithm.replace("minimax","MM").replace("Minimax","MM").replace(" pruning",""))}</span><div class="track"><span style="width:{100*r.nodes/max_nodes:.3f}%"></span></div><span class="barvalue">{r.nodes:,}</span></div>' for r in exact)
    reduction=100*(1-min(r.nodes for r in exact)/max(1,baseline.nodes))
    st.html(f'<div class="insight"><h3>Up to {reduction:.1f}% fewer search calls</h3><p>Identical board · full-depth exact algorithms · same move ordering</p>{bars}</div>')
    rows=[]
    for r in reports:
        rows.append({"Algorithm":r.algorithm,"Calls/tree nodes":r.nodes,"Cache hits":r.cache_hits,"Cutoffs":r.cutoffs,"Rollouts":r.rollouts,"Time (ms)":round(r.elapsed_ms,3),"Move":CELL_NAMES[r.chosen],"Utility / estimate":report_score(r,r.score)})
    st.dataframe(rows,hide_index=True,use_container_width=True)
    st.caption("The exact algorithms must agree on the best utility; tie choices can vary. MCTS has a separate simulation budget, different node semantics and an approximate reward, so it is excluded from the call-reduction chart. Cache hits are search calls but avoid repeated expansion. Timing includes engine computation.")
    st.download_button("Export benchmark CSV",csv_data(rows),"algorithm_benchmark.csv","text/csv",key=f"{prefix}_bench_csv",disabled=ss.auto and prefix=="play")

def render_play_settings():
    a,b,c,d,e=st.columns([1.2,1.5,1,1,0.7],gap="small")
    a.selectbox("Game mode",MODES,key="mode",on_change=reset_round)
    b.selectbox("AI X" if ss.mode==MODES[1] else "AI algorithm",algorithms(),key="algorithm",on_change=reset_round,disabled=ss.mode==MODES[2])
    c.selectbox("Difficulty",DIFFICULTIES,key="difficulty",on_change=reset_round,disabled=ss.mode==MODES[2])
    if ss.mode==MODES[1]:
        d.selectbox("AI O",algorithms(),key="algorithm_o",on_change=reset_round)
    else: d.selectbox("Play as",("X","O"),key="side",on_change=reset_round,disabled=ss.mode!=MODES[0])
    e.selectbox("AI speed",("Slow","Normal","Fast"),key="playback_speed",on_change=stop_auto,disabled=ss.mode!=MODES[1])
    with st.expander("Engine settings"):
        a,b=st.columns(2)
        a.selectbox("Move ordering",ORDERINGS,key="ordering",on_change=reset_round)
        b.slider("MCTS simulations",100,5000,step=100,key="simulations",on_change=stop_auto)
        st.caption("Difficulty controls exact search: Easy random, Intermediate three plies, Expert full depth. MCTS uses its own simulation budget and Q-learning uses its learned policy.")

def play_view():
    render_play_settings()
    ss.auto_schedule=ss.auto
    interval={"Slow":1.5,"Normal":.85,"Fast":.35}[ss.playback_speed]
    @st.fragment(run_every=interval if ss.auto else None)
    def workspace():
        if ss.auto!=ss.auto_schedule: st.rerun()
        if ss.mode==MODES[0] and not ss.result and ss.turn!=ss.side:
            ai_move(False)
        was_auto=ss.auto
        if ss.auto and ss.mode==MODES[1] and not ss.result: ai_move()
        if was_auto and not ss.auto: st.rerun()
        l,r=st.columns([1.1,1],gap="large")
        with l:
            title("Game board");render_board()
        with r:
            title("AI decision lab")
            if ss.report: render_report(ss.report,f"play_{ss.round_id}_{len(ss.history)}_{ss.report.algorithm}")
            else: insight("Waiting for an AI decision","Play against an AI or run an AI-vs-AI round to inspect its decision.")
            title("Algorithm comparison")
            st.button("Benchmark current decision",on_click=benchmark,disabled=ss.auto or bool(ss.result and not ss.report),use_container_width=True)
            render_benchmark(ss.benchmark,"play")
    workspace()

PRESETS={"Empty board":"","Immediate win":"A1 B1 A2 C1","Must block":"B2 A1 C3 B1","Fork opportunity":"A1 B2 C3 C1","Late game":"B2 A1 C1 A3 A2 C2"}
def position_lab():
    st.markdown("### Position laboratory")
    st.caption("Set a legal starting position, run any engine, inspect candidate boards or trace a search without affecting your active game.")
    a,b=st.columns([1,2])
    preset=a.selectbox("Starting position",tuple(PRESETS),key="lab_preset")
    seq=b.text_input("Move sequence · X starts",value=PRESETS[preset],key=f"lab_seq_{preset}",placeholder="B2 A1 C3 B1")
    try: board,turn,history=parse_position(seq)
    except ValueError as e:
        st.error(str(e));return
    l,r=st.columns([1,1.4],gap="large")
    with l:
        result=outcome(board)[0]
        st.html('<div class="lab-card">'+board_html(board)+f'<div class="board-caption">{result or turn+" to move"} · {len(history)} moves</div></div>')
        st.button("Load into two-player game",on_click=load_position,args=(board,turn,history),use_container_width=True)
        if result:
            st.info("This position is terminal. Remove a move to search.");return
        algorithm=st.selectbox("Analysis engine",algorithms(),key="lab_algo")
        depth=st.slider("Search depth (plies)",1,9,9,key="lab_depth",disabled=algorithm not in EXACT)
        ordering=st.selectbox("Move ordering",ORDERINGS,key="lab_order",disabled=algorithm not in EXACT)
        budget=st.slider("Simulation budget",100,5000,1500,100,key="lab_budget",disabled=algorithm!=MCTS)
        signature=(board,turn,algorithm,depth,ordering,budget)
        if st.button("Analyze position",type="primary",use_container_width=True):
            with st.spinner("Searching position…"):
                ss.lab_report=(signature,analyze(board,turn,algorithm,depth_override=depth,ordering=ordering,budget=budget,q_table=ss.q_table,rng=random.Random(42),trace=True))
        if st.button("Compare all search engines",use_container_width=True):
            with st.spinner("Running full-depth searches…"):
                ss.lab_benchmark=((board,turn,ordering,budget),get_benchmark(board,turn,ordering,budget))
    with r:
        if ss.lab_report and ss.lab_report[0]==signature:
            render_report(ss.lab_report[1],f"lab_{preset}_{algorithm}_{seq}_{depth}_{ordering}_{budget}",allow_trace=True)
        else: insight("Analyze a position","Choose an engine and run a search to view candidate boards, predicted continuations and trace events.")
    if ss.lab_benchmark and ss.lab_benchmark[0]==(board,turn,ordering,budget):
        title("Full-depth comparison");render_benchmark(ss.lab_benchmark[1],"lab")

def arena():
    st.markdown("### Agent arena")
    st.caption("Play seeded matches with paired opening positions, alternating X/O roles, and an exportable tournament report.")
    a,b=st.columns(2)
    agent_a=a.selectbox("Agent A",algorithms(),index=0,key="arena_a")
    agent_b=b.selectbox("Agent B",algorithms(),index=4,key="arena_b")
    x,y,z,w=st.columns(4)
    games=x.selectbox("Games",(2,4,6,10,20),index=1,key="arena_games")
    opening=y.selectbox("Random opening plies",(0,1,2),index=2,key="arena_open")
    budget=z.selectbox("MCTS budget",(200,500,1000,2000),index=1,key="arena_budget")
    seed=int(w.number_input("Seed",0,999999,42,key="arena_seed"))
    if opening==0 and MM in (agent_a,agent_b): st.caption("Full minimax from the empty board is intentionally exhaustive and can make a large tournament slow.")
    if st.button("Run tournament",type="primary",use_container_width=True):
        progress=st.progress(0.,text="Running games…")
        with st.spinner("Computing tournament…"):
            totals,rows=run_arena(agent_a,agent_b,games,opening,budget,seed,ss.q_table,lambda v:progress.progress(v,text=f"Completed {round(v*games)}/{games} games"))
        progress.empty();ss.arena_result=(agent_a,agent_b,games,opening,budget,seed,totals,rows)
    if ss.arena_result:
        aa,bb,n,op,bu,se,totals,rows=ss.arena_result
        st.caption(f"Last tournament: {aa} vs {bb} · {n} games · opening {op} plies · MCTS budget {bu} · seed {se}")
        st.html('<div class="cardgrid">'+stat("Agent A wins",totals["Agent A"],"x")+stat("Agent B wins",totals["Agent B"],"o")+stat("Draws",totals["Draw"])+'</div>')
        st.dataframe(rows,hide_index=True,use_container_width=True)
        st.download_button("Export tournament CSV",csv_data(rows),"tournament.csv","text/csv")

def learning_lab():
    st.markdown("### Reinforcement learning studio")
    st.caption("Train a tabular Q-learning policy from experience against random opponents. The learner alternates between X and O. Training and evaluation are entirely local.")
    a,b,c,d=st.columns(4)
    episodes=a.select_slider("Training episodes",options=[500,1000,2500,5000,10000],value=2500,key="train_episodes")
    lr=b.slider("Learning rate α",.05,.9,.25,.05,key="train_lr")
    gamma=c.slider("Discount γ",.5,1.,.95,.05,key="train_gamma")
    seed=int(d.number_input("Training seed",0,999999,42,key="train_seed"))
    if st.button("Train new agent",type="primary",use_container_width=True):
        progress=st.progress(0.,text="Learning from games…")
        q,curve=train_q(episodes,seed,lr,gamma,lambda v:progress.progress(v,text=f"Training {v*100:.0f}%"))
        progress.empty()
        with st.spinner("Evaluating the frozen policy against random and optimal opponents…"):
            evaluation=evaluate_q(q,seed,60)
        ss.q_table=q;ss.q_curve=curve;ss.q_eval=evaluation;ss.training_config=(episodes,lr,gamma,seed);ss.lab_report=None
    if not ss.q_table:
        insight("No learned policy yet","Train an agent above. Once trained, Q-learning will appear among the available game and arena engines.")
        return
    ep,lr0,g0,s0=ss.training_config
    st.html('<div class="cardgrid">'+stat("Training games",f"{ep:,}")+stat("Learned state-actions",f"{len(ss.q_table):,}")+stat("Evaluation games","120")+'</div>')
    title("Training outcomes by episode batch")
    st.line_chart(ss.q_curve,x="Episode",y=["Win","Draw","Loss"],color=["#34b993","#9b9b9b","#ed7777"])
    st.caption(f"Percent of training games in each batch. Learning rate {lr0:.2f}, discount {g0:.2f}, seed {s0}. Exploration decreases from 90% to 8%.")
    title("Frozen-policy evaluation")
    st.dataframe(ss.q_eval,hide_index=True,use_container_width=True)
    st.caption("Each opponent plays 60 games with alternating sides. Random evaluation uses a separate seed. Optimal minimax is a stronger test; Q-learning is not guaranteed to be unbeatable.")
    st.download_button("Export training curve",csv_data(ss.q_curve),"q_learning_curve.csv","text/csv")
    model={"format":"tictac-q-table-v1","encoding":"- means empty","episodes":ep,"alpha":lr0,"gamma":g0,"seed":s0,"entries":[{"board":"".join(v or "-" for v in b),"player":p,"move":CELL_NAMES[i],"q":value} for (b,p,i),value in sorted(ss.q_table.items())]}
    st.download_button("Export learned Q-table",json.dumps(model,indent=2),"q_model.json","application/json")
    st.info("Your trained agent is available under Q-learning in Play, Position lab and Arena for this session.")

def guide():
    st.markdown("### Algorithm guide")
    st.markdown("""
| Engine | Strategy | Demonstrates |
|---|---|---|
| Minimax | Exhaustive adversarial search to the selected horizon | Game trees and optimal play |
| Alpha-beta | Bound-based pruning without changing exact utilities | Search optimization |
| Memoized minimax | Cache repeated exact positions | Dynamic programming / transpositions |
| Symmetry minimax | Canonicalize 8 rotations and reflections before caching | State-space reduction |
| Monte Carlo tree search | UCT selection, expansion, random rollout, reward backpropagation | Stochastic planning |
| Random | Uniformly sample legal moves | Baseline policy |
| Q-learning | Learn discounted action values from rewards | Reinforcement learning |

**Metrics.** Search calls count invocations including the root and cache hits. MCTS tracks created nodes and simulations instead. Q-learning tracks learned state-action values. These measures are not interchangeable. Use Position lab for matched exact comparisons and Arena for game outcomes.

**Scoring.** Full-depth minimax uses positive utility for a forced win, zero for a draw, and negative utility for a forced loss, preferring faster wins. MCTS percentages represent estimated rewards, not guaranteed wins.

**Workflow.** Inspect a tactical preset, compare exact search ordering and symmetry, run a seeded tournament, train a Q-learning agent, then challenge it in Play.
""")
    st.markdown("**References**")
    st.markdown("- [Stanford — Tic-Tac-Toe search](https://theory.stanford.edu/~blynn/play/tictactoe.html)\n- [University of Maryland — Monte Carlo Tree Search demo](https://terpconnect.umd.edu/~mfu/demo/index.html)\n- [Symmetry-reduced Minimax visualization](https://amoretti86.github.io/ai-spring2026/visualizations/tictactoe_minimax_tree.html)")

def main():
    st.set_page_config(page_title="TicTac AI | Game Intelligence Lab",page_icon="◉",layout="wide",initial_sidebar_state="collapsed")
    initialize()
    show_style();st.html(EXTRA_STYLE)
    a,b=st.columns([4,1])
    with a: st.html('<div class="headline"><div class="brandmark">×○</div><div><h1>TicTac AI</h1><div class="sub">Game intelligence lab · Search &amp; reinforcement learning</div></div></div>')
    with b: st.selectbox("Appearance",("Dark","Light","System"),key="appearance")
    with st.container(key="topnav"):
        st.radio("Workspace",VIEWS,horizontal=True,key="view",label_visibility="collapsed",on_change=stop_auto)
    {"Play":play_view,"Position lab":position_lab,"Arena":arena,"Learning lab":learning_lab,"Guide":guide}[ss.view]()
    st.html('<div class="footer-note">TicTac AI · Pure Python engines · No API keys or external AI services</div>')

if __name__=="__main__": main()
