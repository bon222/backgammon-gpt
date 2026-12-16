# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Replay a (decoded) transcript through OpenSpiel and rebuild every board.

This is the "answer key" check: if replaying the tokens reproduces every
saved board exactly, then the tokens contain everything needed to know the
board, and the saved boards are correct probe labels for those tokens.

    boards, winner = replay(decoded)      # decoded = tokenizer.decode(tokens)
    boards[t] is the exact board after turn t (same dict format as the data)
"""

import pyspiel

from .board import player_id, player_name, read_board
from .moves import dice_to_outcome, find_action_for_hops


class ReplayError(ValueError):
    """The transcript is not a legal game according to OpenSpiel."""


def replay(decoded, max_turns=500):
    """Replay {"turns": [...], "winner": ...} and return (boards, winner).

    Raises ReplayError at the first turn that is illegal: wrong player to
    move, an impossible hop, hops left over, or a game that does not end
    where the transcript ends.
    """
    game = pyspiel.load_game("backgammon", {"max_player_turns": max_turns})
    state = game.new_initial_state()
    boards = []
    for t, turn in enumerate(decoded["turns"]):
        if state.is_terminal():
            raise ReplayError(f"turn {t}: the game is already over")
        p = player_id(turn["player"])
        # The opening roll also decides who starts, so it needs the player.
        outcome = dice_to_outcome(turn["dice"], opening_player=p if t == 0 else None)
        state.apply_action(outcome)
        if state.current_player() != p:
            raise ReplayError(f"turn {t}: transcript says {turn['player']} moves, "
                              f"OpenSpiel says {player_name(state.current_player())}")
        hops = [list(h) for h in turn["hops"]]
        # One decision node, or two on a double (OpenSpiel asks the same player again).
        while not state.is_terminal() and state.current_player() == p:
            try:
                action, k = find_action_for_hops(state, hops)
            except ValueError as e:
                raise ReplayError(f"turn {t}: {e}") from None
            state.apply_action(action)
            hops = hops[k:]
        if hops:
            raise ReplayError(f"turn {t}: hops left over after the turn ended: {hops}")
        boards.append(read_board(state))
    if not state.is_terminal():
        raise ReplayError("the transcript ends but the game is not over")
    r = state.returns()
    winner = "x" if r[0] > 0 else "o" if r[1] > 0 else None
    if winner != decoded["winner"]:
        raise ReplayError(f"transcript says winner {decoded['winner']}, OpenSpiel says {winner}")
    return boards, winner


def replay_actions(game_record, max_turns=500):
    """Weaker cross-check: replay the stored OpenSpiel action ids directly."""
    game = pyspiel.load_game("backgammon", {"max_player_turns": max_turns})
    state = game.new_initial_state()
    boards = []
    for t, turn in enumerate(game_record["turns"]):
        p = player_id(turn["player"])
        state.apply_action(dice_to_outcome(turn["dice"], opening_player=p if t == 0 else None))
        for a in turn["actions"]:
            state.apply_action(a)
        boards.append(read_board(state))
    return boards
