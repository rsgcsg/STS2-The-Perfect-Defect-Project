"""Verify a standard solo shop against the published menu and subsequent resources."""
import json


def same_shop_data(a, b):
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def _menu(room, stock, state):
    options, seen = [], set()
    for item in stock:
        slot, kind, model, cost, level = (item[k] for k in ("slot", "kind", "id", "cost", "level"))
        valid_model = model is None if kind == "removal" else isinstance(model, str) and bool(model)
        valid_level = type(level) is int and level >= 0 if kind == "card" else level is None
        if (type(slot) is not int or slot < 0 or slot in seen or type(cost) is not int or cost < 0
                or kind not in ("card", "potion", "relic", "removal")
                or not valid_model or not valid_level):
            raise ValueError("invalid shop stock")
        seen.add(slot)
        if kind == "removal" or cost > state["gold"] or (kind == "potion" and None not in state["potions"]):
            continue
        options.append(dict(action="buy", room=room, offer=item))
    return options + [dict(action="back", room=room)]


def _delivered(item, before, after):
    if type(after["gold"]) is not int or after["gold"] != before["gold"] - item["cost"]:
        return False
    kind, model = item["kind"], item["id"]
    if kind == "potion":
        old, new = before["potions"], after["potions"]
        return (len(new) == len(old)
                and [(a, b) for a, b in zip(old, new) if a != b] == [(None, model)])
    key = "deck" if kind == "card" else "relics"
    expected = dict(card=model, level=item["level"]) if kind == "card" else model
    new = after[key]
    return any(same_shop_data(c, expected) and same_shop_data(new[:i] + new[i+1:], before[key]) for i, c in enumerate(new))


def read_shop(records, peek, choose, take, scene):
    front, inventory = "NStandardMerchantRoom", "NMerchantInventory"
    record = dict(purchases=[], left=False)
    state = room = None
    inside = False
    while True:
        options = peek()["data"].get("options")
        move, position = choose("shop", inventory if inside else front)
        if room is None:
            room = move["room"]
            if not isinstance(room, str) or not room.isdigit():
                raise ValueError("wrong shop identity")
            record["room"] = room
            records.append(record)
        before = position["resources"] if inside else position
        if (type(before["gold"]) is not int or before["gold"] < 0
                or (state is not None and not same_shop_data(state, before))):
            raise ValueError("disconnected shop resources")
        expected = (_menu(room, position["stock"], before) if inside else
                    [dict(action=a, room=room) for a in ("open", "proceed")])
        if not same_shop_data(options, expected):
            raise ValueError("wrong shop menu")
        action = move["action"]
        effect = take(dict(open="shop_opened", back="shop_closed", proceed="shop_map", buy="shop_bought")[action])
        state = effect["after"]
        if effect["room"] != room:
            raise ValueError("shop changed")
        if action == "buy":
            item = move["offer"]
            if not same_shop_data(effect["slot"], item["slot"]) or not _delivered(item, before, state):
                raise ValueError("unconfirmed shop purchase")
            record["purchases"].append(dict(item=item, before=before, after=state))
        elif not same_shop_data(before, state):
            raise ValueError("unexpected change during shop navigation")
        if action == "proceed":
            scene("NMapScreen", following=True)
            record["map"] = True
            return record
        inside = action in ("open", "buy")
        scene(inventory if inside else front, following=True)
