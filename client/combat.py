"""Read a controlled opening encounter. A queued action is not a confirmed play."""
from uuid import UUID


def _number(n):
    return type(n) is int and n >= 0


def _position(pos, turn):
    if (not all(_number(pos[k]) for k in ("turn", "round", "hp", "block", "energy"))
            or pos["turn"] != turn or pos["round"] != turn
            or not isinstance(pos["hand"], list) or not isinstance(pos["enemies"], list)):
        raise ValueError("wrong player turn or resources")
    seen = set()
    for slot, card in enumerate(pos["hand"]):
        if (not all(_number(card[k]) for k in ("slot", "instance", "level", "cost"))
                or card["slot"] != slot or card["instance"] in seen
                or not isinstance(card["card"], str) or type(card["requires_target"]) is not bool):
            raise ValueError("wrong hand instance")
        seen.add(card["instance"])
    targets = {}
    for enemy in pos["enemies"]:
        if (not all(_number(enemy[k]) for k in ("hp", "target", "block"))
                or not isinstance(enemy["enemy"], str) or enemy["target"] in targets
                or type(enemy["targetable"]) is not bool):
            raise ValueError("wrong enemy instance")
        targets[enemy["target"]] = enemy
    return targets


def _offer(options, pos, round_no):
    enemies = _position(pos, round_no)
    if not isinstance(options, list) or not options or options[-1] != {"action": "end"}:
        raise ValueError("missing end turn")
    seen = set()
    for move in options[:-1]:
        slot, target = move["slot"], move["target"]
        if (move["action"] != "play" or not _number(slot) or slot >= len(pos["hand"])
                or not all(_number(move[k]) for k in ("instance", "level", "cost"))
                or (target is not None and not _number(target)) or (slot, target) in seen):
            raise ValueError("invalid card choice")
        seen.add((slot, target))
        card = pos["hand"][slot]
        if (any(move[k] != card[k] for k in ("instance", "card", "level", "cost"))
                or card["requires_target"] != (target is not None)):
            raise ValueError("play not bound to hand")
        if target is None:
            if move["enemy"] is not None:
                raise ValueError("unexpected enemy")
        elif (target not in enemies or not enemies[target]["targetable"]
              or enemies[target]["enemy"] != move["enemy"]):
            raise ValueError("unavailable enemy")


def _check_play(data, move):
    if (not _number(data["instance"]) or data["instance"] != move["instance"]
            or (data["target"] is not None and not _number(data["target"]))
            or data["target"] != move["target"]):
        raise ValueError("wrong combat instance or target")


def _finish(data, move, round_no, visible):
    won = data["outcome"] == "won"
    screen = "NRewardsScreen" if won else "NGameOverScreen"
    if (data["outcome"] not in ("won", "lost") or data["combat_won"] is not won
            or data["room_finished"] is not won or data["run_ended"] is not (not won)
            or not _number(data["hp"]) or (data["hp"] > 0) != won
            or not _number(data["turn"]) or data["turn"] != round_no
            or data["screen"] != screen or screen != visible):
        raise ValueError("inconsistent battle end")
    if move["action"] == "play":
        _check_play(data, move)
    elif data["instance"] is not None or data["target"] is not None:
        raise ValueError("end turn with card")


def read_combat(actions, scenes, opening, *, legacy=True):
    result = dict(complete=False, replies=[], plays=[], stage="waiting",
                  goal="turn" if legacy else None, turns=[], outcome="unknown")
    round_no = 1
    tokens = {r["token"] for r in opening["replies"]}
    ids = set()
    expected = "offer" if legacy else "combat_start"
    after = None
    for event in actions:
        data, kind = event["data"], event["kind"]
        if kind == "stopped" and expected is not None:
            result.update(stage=kind, reason=data["reason"])
            expected = None
            continue
        terminal = (kind == "battle_end" and expected in ("played", "next_turn")
                    and not legacy)
        if not opening["complete"] or (kind != expected and not terminal):
            raise ValueError("out of order combat action")
        result["stage"] = kind
        if kind == "combat_start":
            if (data["goal"] not in ("turn", "battle")
                    or not isinstance(data["encounter"], str) or not data["encounter"]):
                raise ValueError("invalid combat start")
            result.update(goal=data["goal"], encounter=data["encounter"])
            expected = "offer"
        elif kind == "offer":
            visible = next((name for seq, name in reversed(scenes) if seq < event["sequence"]), None)
            turn = len(tokens) + 1
            token, options, before = data["token"], data["options"], data["position"]
            if (visible != "NCombatRoom" or data["kind"] != "combat"
                    or not _number(data["turn"]) or data["turn"] != turn
                    or not isinstance(token, str) or UUID(token).hex != token or token in tokens):
                raise ValueError("wrong combat offer")
            _offer(options, before, round_no)
            if after is not None and before != after:
                raise ValueError("disconnected combat successor")
            tokens.add(token)
            expected = "reply"
        elif kind == "reply":
            index = data["index"]
            if (not _number(index) or index >= len(options) or data["token"] != token
                    or not _number(data["turn"]) or data["turn"] != turn):
                raise ValueError("unmatched combat reply")
            move = options[index]
            result["replies"].append(data)
            expected = "submit"
        elif kind == "submit":
            # Python treats True and 1 as equal. Keep the type of every submitted field.
            if data != move or any(type(data[k]) is not type(v) for k, v in move.items()):
                raise ValueError("submitted another move")
            expected = "queued"
        elif kind == "queued":
            action_id = data["id"]
            if not _number(action_id) or action_id in ids:
                raise ValueError("missing or duplicate action ID")
            ids.add(action_id)
            queued = event["sequence"]
            expected = "played" if move["action"] == "play" else "next_turn"
        else:
            if not _number(data["id"]) or data["id"] != action_id:
                raise ValueError("unmatched combat execution")
            if terminal:
                # Scene sampling runs immediately after the controller on the same tick.
                visible = next((name for seq, name in reversed(scenes)
                                if queued < seq <= event["sequence"] + 1), None)
                _finish(data, move, round_no, visible)
                end = dict(id=action_id, move=move, before=before, after=data)
                if move["action"] == "play":
                    result["plays"].append(end)
                result.update(complete=result["goal"] == "battle", end=end, outcome=data["outcome"])
                expected = None
                continue
            after = data["position"]
            expected = "offer"
            if kind == "played":
                _position(after, round_no)
                _check_play(data, move)
                if any(c["instance"] == data["instance"] for c in after["hand"]):
                    raise ValueError("played card still in hand")
                result["plays"].append(dict(id=action_id, move=move, before=before, after=after))
            else:
                round_no += 1
                _position(after, round_no)
                end = dict(id=action_id, before=before, after=after)
                result["turns"].append(end)
                if result["goal"] == "turn":
                    result.update(complete=True, end=end)
                    expected = None
    return result
