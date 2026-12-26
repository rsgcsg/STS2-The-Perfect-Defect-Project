"""Read bounded room traversal. Reuse the opening and native combat receipts."""
from uuid import UUID

from client.combat import read_combat
from client.shop import read_shop, same_shop_data
from client.route import read_opening, upgrade_slot


def _card_added(before, after, card):
    old, new = before["deck"], after["deck"]
    added = dict(card=card["card"], level=card["level"])
    return (len(new) == len(old)+1
            and any(c == added and new[:i]+new[i+1:] == old for i, c in enumerate(new)))


def _delivery(before, reward, card, receipt):
    after, claimed = receipt["after"], receipt["claimed"]
    if reward["action"] == "gold":
        valid = claimed is True and after["gold"] == before["gold"] + reward["amount"]
    elif reward["action"] == "potion":
        old, new = before["potions"], after["potions"]
        valid = (claimed is True and len(old) == len(new)
                 and [(a, b) for a, b in zip(old, new) if a != b] == [(None, reward["potion"])])
    elif reward["action"] == "cards" and card["action"] == "take":
        valid = claimed is True and _card_added(before, after, card)
    elif reward["action"] == "cards" and card["action"] == "alternative":
        valid = claimed is False and before["deck"] == after["deck"]
    else:
        valid = False
    if not valid:
        raise ValueError("unverified reward delivery")


class _Incomplete(Exception):
    pass


def read_rooms(actions, scenes, *, events=False, treasures=None, chest_frames=(), shops=False):
    if not actions or actions[0]["kind"] != "rooms_start":
        raise ValueError("missing room request")
    header = actions[0]["data"]
    limit = header["limit"]
    if type(limit) is not int or limit < 1:
        raise ValueError("invalid room limit")
    result = dict(seed=header["seed"], limit=limit, replies=[], battles=[], rewards=[],
                  arrivals=[], complete=False, stage="opening", outcome="unknown")
    if treasures is not None:
        result["chests"] = []
    if shops:
        result["shops"] = []
    boundary = None
    if actions[-1]["kind"] in ("boundary", "stopped"):
        boundary = actions[-1]["data"]
        actions = actions[:-1]
        result["boundary"] = boundary
    cut = next((i+1 for i, e in enumerate(actions) if e["kind"] == "arrived"), len(actions))
    if events:
        cut = min(3, len(actions))  # rooms_start, start, started
        result["events"] = []
    opening = read_opening(actions[1:cut], scenes, rooms=True)
    replies = result["replies"]
    replies.extend(opening["replies"])
    if "run" in opening and opening["run"]["seed"] != result["seed"]:
        raise ValueError("unexpected room seed")
    if "arrival" in opening:
        result["arrivals"].append(opening["arrival"])

    def peek():
        if cut == len(actions):
            raise _Incomplete
        return actions[cut]

    def take(kind):
        nonlocal cut
        result["stage"] = kind
        event = peek()
        if event["kind"] != kind:
            raise ValueError(f"expected {kind}, got {event['kind']}")
        cut += 1
        return event["data"]

    def scene(expected, *, following=False):
        seq = actions[cut-1]["sequence"] + int(following)
        visible = next((name for i, name in reversed(scenes) if i <= seq), None)
        if visible != expected:
            raise ValueError(f"expected visible {expected}")

    def choose(kind, screen, *, accepted=None):
        offer = take("offer")
        reply = take("reply")
        submission = take(kind)
        scene(screen)
        token, index, options = reply["token"], reply["index"], offer["options"]
        if (offer["kind"] != kind or not isinstance(token, str) or UUID(token).hex != token
                or token != offer["token"] or any(r["token"] == token for r in replies)
                or type(reply["turn"]) is not int or reply["turn"] != len(replies)+1
                or reply["turn"] != offer["turn"] or not isinstance(options, list)
                or type(index) is not int or not 0 <= index < len(options)):
            raise ValueError(f"invalid {kind} choice")
        chosen = options[index]
        if (events and kind in ("event", "reward", "event_grid")
                and chosen.get("action") not in ("leave", "dialogue")
                and (type(chosen["slot"]) is not int or chosen["slot"] != index)):
            raise ValueError("wrong selected slot")
        if kind == "travel":
            if (submission["selected"] != index or submission["options"] != options
                    or submission["visited"] != (result["arrivals"][-1]["visited"] if result["arrivals"] else 1)):
                raise ValueError("wrong departure")
        elif kind == "upgrade":
            upgrade_slot(submission, accepted, options, index)
        elif kind == "shop" and not same_shop_data(submission, chosen):
            raise ValueError("wrong shop submission")
        elif submission != chosen or any(type(submission[k]) is not type(v) for k, v in chosen.items()):
            raise ValueError(f"wrong {kind} submission")
        replies.append(reply)
        return chosen, offer.get("position")

    def collect(*, nested=False):
        resources = None
        while True:
            offer = peek()["data"]
            reward, before = choose("reward", "NRewardsScreen")
            if not isinstance(before, dict) or (resources is not None and resources != before):
                raise ValueError("disconnected rewards")
            if reward["action"] == "leave":
                if nested:
                    resources = before
                    break
                if take("map_open") != before:
                    raise ValueError("unexpected change before travel")
                scene("NMapScreen", following=True)
                return
            card = None
            if reward["action"] == "cards":
                card, state = choose("card_reward", "NCardRewardSelectionScreen")
                if state != before:
                    raise ValueError("disconnected card list")
            receipt = take("rewarded")
            if events and (type(receipt["slot"]) is not int or receipt["slot"] != reward["slot"]):
                raise ValueError("wrong reward slot")
            _delivery(before, reward, card, receipt)
            resources = receipt["after"]
            result["rewards"].append(dict(room=len(result["arrivals"]), reward=reward, card=card, **receipt))
            if nested and peek()["kind"] == "event_rewards_closed" and receipt["claimed"]:
                if offer["options"][-1].get("remaining") != 1:
                    raise ValueError("event closed with rewards remaining")
                break
            scene("NRewardsScreen", following=True)
        if take("event_rewards_closed")["after"] != resources:
            raise ValueError("event reward return changed")
        scene("NEventRoom", following=True)

    def event_room():
        start = take("event_start")
        if (not isinstance(start["id"], str) or not start["id"]
                or type(start["ancient"]) is not bool or (not result["arrivals"] and not start["ancient"])):
            raise ValueError("unexpected event")
        record = dict(**start, decisions=[], left=False)
        result["events"].append(record)
        resolved = None
        while True:
            option, before = choose("event", "NEventRoom")
            if not isinstance(before, dict) or option["event_id"] != start["id"]:
                raise ValueError("unbound event position")
            decision = dict(option=option, before=before)
            record["decisions"].append(decision)
            if option["action"] == "dialogue":
                next_line = take("dialogue_advanced")["lines"]
                if not start["ancient"] or resolved or next_line <= option["lines"]:
                    raise ValueError("unexpected dialogue")
                continue
            if resolved and (resolved["page"] != option["page"] or before != resolved["after"]):
                raise ValueError("disconnected event page")
            key = option["key"]
            if option["action"] == "proceed":
                if not resolved or resolved["finished"] is not True:
                    raise ValueError("proceed without event resolution")
                if take("event_left") != dict(id=start["id"], key=key):
                    raise ValueError("wrong event exit")
                scene("NMapScreen", following=True)
                record["left"] = True
                return
            if option["action"] != "choose" or (resolved and resolved["finished"]):
                raise ValueError("unexpected event option")
            delivered = None
            while peek()["kind"] != "event_resolved":
                if peek()["kind"] == "event_rewards":
                    if take("event_rewards")["key"] != key:
                        raise ValueError("reward for wrong event")
                    collect(nested=True)
                elif peek()["kind"] == "offer" and peek()["data"]["kind"] == "event_grid":
                    card, state = choose("event_grid", "NSimpleCardSelectScreen")
                    delivered = take("grid_added")["after"]
                    if not _card_added(state, delivered, card):
                        raise ValueError("event grid delivery mismatch")
                    decision["grid"] = card
                else:
                    card, _ = choose("upgrade", "NDeckUpgradeSelectScreen", accepted=key)
                    slot = card["slot"]
                    if take("confirm")["slot"] != slot:
                        raise ValueError("upgrade preview mismatch")
                    upgraded = take("upgraded")
                    if (upgraded["slot"] != slot or
                            upgraded["levels"] != [int(i == slot) for i in range(len(before["deck"]))]):
                        raise ValueError("event upgrade mismatch")
                    decision["upgrade"] = card
            resolved = take("event_resolved")
            if (resolved["key"] != key or type(resolved["slot"]) is not int
                    or (delivered is not None and delivered != resolved["after"])
                    or resolved["slot"] != option["slot"] or type(resolved["finished"]) is not bool or not resolved["page"]
                    or (start["ancient"] and option["relic"] not in resolved["after"]["relics"])):
                raise ValueError("unverified event result")
            scene("NEventRoom", following=True)
            decision["resolved"] = resolved

    def chest_frame():
        return next((frame for i, frame in reversed(chest_frames)
                     if i < actions[cut-1]["sequence"]), None)

    def chest():
        opened, initial = choose("chest", "NTreasureRoom")
        first = chest_frame()
        if (not first or first["holders"] or not isinstance(initial, dict) or
                opened != dict(action="open", room=first["room"])):
            raise ValueError("wrong closed chest")
        submitted = actions[cut-1]["sequence"]
        bound = take("chest_opened")
        seq = bound["scene"]
        turn = next((t for t in treasures if t["scene"] == seq), None)
        if (not turn or not submitted < seq < actions[cut-1]["sequence"]
                or turn["room"] != bound["room"] or turn["room"] != opened["room"]
                or turn["relic"] != bound["relic"]):
            raise ValueError("unmatched chest opening")
        item = dict(scene=seq, relic=bound["relic"])
        record = dict(**item, room=bound["room"], outcome="unknown")
        result["chests"].append(record)
        offer = peek()["data"]
        selected, before = choose("chest", "NTreasureRoom")
        submitted = actions[cut-1]["sequence"]
        frame = chest_frame()
        if (before != bound["after"] or not frame or frame["room"] != bound["room"]
                or frame["button"] != "skip"
                or frame["holders"] != [dict(index=0, relic=item["relic"], enabled=True)]
                or offer["options"] != [dict(action=a, **item) for a in ("take", "skip")]):
            raise ValueError("wrong active treasure choice")
        action = record["decision"] = selected["action"]
        queued = take("queued")
        identity = queued["id"]
        if (type(identity) is not int or identity < 0 or queued["scene"] != seq
                or type(queued["round"]) is not int or queued["round"] != 0
                or (queued["index"] is not None if action == "skip" else
                    type(queued["index"]) is not int or queued["index"] != 0)):
            raise ValueError("wrong treasure action")
        facts = turn["events"]
        def check_action(data):
            if (data["scene"] != seq or type(data["id"]) is not int or data["id"] != identity
                    or turn["vote"] != action
                    or not submitted < facts[action] < actions[cut-1]["sequence"]):
                raise ValueError("unmatched treasure execution")

        if action == "take":
            taken = take("chest_taken")
            check_action(taken)
            if (not turn["added"] or not facts["take"] < facts["award"] < facts["added"] < actions[cut-1]["sequence"]
                    or taken["after"]["relics"] != before["relics"] + [item["relic"]]):
                raise ValueError("treasure not delivered")
            record["delivered"] = True
            leave, position = choose("chest", "NTreasureRoom")
            frame = chest_frame()
            if (leave != dict(action="proceed", scene=seq) or not frame or frame["button"] != "proceed"
                    or frame["room"] != bound["room"] or position != taken["after"]):
                raise ValueError("unconfirmed treasure departure")
        else:
            position = before
        opened_map = take("chest_map")
        check_action(opened_map)
        if opened_map["after"] != position:
            raise ValueError("treasure resources changed before travel")
        scene("NMapScreen", following=True)
        return record, turn

    def travel(treasure=None, *, shop=None):
        point, _ = choose("travel", "NMapScreen")
        if treasure is not None:
            record, turn = treasure
            submitted = actions[cut-1]["sequence"]
            exit_data = take("chest_exit")
            take_relic = record["decision"] == "take"
            phase = "exit" if take_relic else "skip_exit"
            outcome = "obtained" if take_relic else "skipped"
            if (turn["outcome"] != outcome or exit_data != dict(scene=turn["scene"], outcome=outcome)
                    or not submitted < turn["events"][phase] < actions[cut-1]["sequence"]):
                raise ValueError("treasure exit not confirmed")
            record["outcome"] = outcome
        if shop is not None:
            if take("shop_exit") != dict(room=shop["room"]):
                raise ValueError("unconfirmed shop departure")
            shop["left"] = True
        arrived = take("arrived")
        previous = result["arrivals"][-1]["visited"] if result["arrivals"] else 1
        if (arrived["row"] != point["row"] or arrived["col"] != point["col"]
                or arrived["visited"] != previous+1):
            raise ValueError("wrong room arrival")
        result["arrivals"].append(arrived)

    try:
        if events:
            event_room()
            travel()
            arrival = result["arrivals"][0]
            opening.update(replies=list(replies), stage="arrived", arrival=arrival,
                           complete=arrival["room"] == "CombatRoom" and any(
                               seq > actions[cut-1]["sequence"] and name == "NCombatRoom" for seq, name in scenes))
        while True:
            if cut == len(actions):
                raise _Incomplete
            if not result["arrivals"]:
                raise ValueError("missing room arrival")
            arrival = result["arrivals"][-1]
            if shops and arrival["room"] == "MerchantRoom":
                travel(shop=read_shop(result["shops"], peek, choose, take, scene))
                continue
            if treasures is not None and arrival["room"] == "TreasureRoom":
                travel(chest())
                continue
            if events and arrival["room"] == "EventRoom":
                event_room()
                travel()
                continue
            if not opening["complete"] or arrival["room"] != "CombatRoom":
                raise ValueError("combat without confirmed arrival")
            end = next((i+1 for i in range(cut, len(actions)) if actions[i]["kind"] == "battle_end"),
                       len(actions))
            fight = read_combat(actions[cut:end], scenes, dict(complete=True, replies=replies), legacy=False)
            cut = end
            result["battles"].append(fight)
            replies.extend(fight["replies"])
            result["stage"] = fight["stage"]
            if fight["goal"] != "battle":
                raise ValueError("wrong combat goal")
            if not fight["complete"]:
                raise _Incomplete
            if fight["outcome"] == "lost":
                result.update(outcome="lost", stage="battle_end")
                break
            collect()
            if len(result["battles"]) == limit:
                cleared = take("rooms_done")["cleared"]
                if type(cleared) is not int or cleared != limit:
                    raise ValueError("wrong room count")
                result.update(complete=True, outcome="map")
                break
            travel()
        if cut != len(actions) or boundary:
            raise ValueError("unexpected event after result")
    except _Incomplete:
        if boundary:
            result["stage"] = "boundary"
    return opening, result
