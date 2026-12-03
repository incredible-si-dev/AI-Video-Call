import json

from standin.knowledge import chunk_messages, parse_chat


def tg(name="Friends", msgs=None):
    return {"name": name, "type": "personal_chat", "messages": msgs or []}


def test_telegram_single_chat():
    data = tg(msgs=[
        {"type": "service", "date": "2025-03-01T14:00:00", "text": "joined"},
        {"type": "message", "date": "2025-03-01T14:02:11", "from": "Alice", "text": "hi"},
        {"type": "message", "date": "2025-03-01T14:03:00", "from": "Me",
         "text": ["see ", {"type": "link", "text": "http://x.io"}, " ok"]},
        {"type": "message", "date": "2025-03-01T14:04:00", "from": "Me", "text": ""},
    ])
    ((title, msgs),) = parse_chat("result.json", json.dumps(data).encode())
    assert title == "Friends"
    assert [(m.author, m.timestamp, m.text) for m in msgs] == [
        ("Alice", "2025-03-01T14:02:11", "hi"),
        ("Me", "2025-03-01T14:03:00", "see http://x.io ok"),
    ]


def test_telegram_full_export():
    data = {"chats": {"list": [
        tg("A", [{"type": "message", "date": "d1", "from": "X", "text": "one"}]),
        tg("B", [{"type": "message", "date": "d2", "from": "Y", "text": "two"}]),
    ]}}
    res = parse_chat("result.json", json.dumps(data).encode("utf-8-sig"))
    assert [t for t, _ in res] == ["A", "B"] and res[1][1][0].text == "two"


def test_slack_day_file():
    items = [
        {"ts": "1700000000.000100", "text": "deploy done", "user": "U1", "user_profile": {"real_name": "Ann Lee"}},
        {"ts": "1700000060.000100", "text": "thanks", "user": "U2"},
        {"ts": "1700000120.000100", "text": "who?", "user": "U9"},
        {"ts": "1700000180.000100", "text": "  "},
    ]
    ((title, msgs),) = parse_chat("slack/general/2023-11-14.json", json.dumps(items).encode(), {"U2": "Bo"})
    assert title == "general"
    assert [m.author for m in msgs] == ["Ann Lee", "Bo", "U9"]
    assert msgs[0].timestamp == "2023-11-14T22:13:20"


def test_plain_text_formats():
    raw = (
        "[2025-03-01 14:02] Alice: hi\nsecond line\n"
        "01.03.2025, 14:05 - Bob: yo\n"
        "Carol: bare line\n"
    ).encode()
    ((title, msgs),) = parse_chat("chat.txt", raw)
    assert title == "chat"
    assert [(m.author, m.timestamp) for m in msgs] == [
        ("Alice", "2025-03-01 14:02"), ("Bob", "01.03.2025, 14:05"), ("Carol", None)]
    assert msgs[0].text == "hi\nsecond line"


def test_plain_text_unparseable_and_malformed_json():
    ((_, msgs),) = parse_chat("notes.txt", b"just some words\nand more")
    assert len(msgs) == 1 and msgs[0].author == "unknown" and "more" in msgs[0].text
    ((_, msgs),) = parse_chat("x.json", b'{"messages": [oops')
    assert msgs[0].author == "unknown"
    assert parse_chat("empty.txt", b"") == []


def test_private_logic_end_to_end():
    ((_, msgs),) = parse_chat("c.txt", b"Me: hello\nZed: hey\n")
    assert chunk_messages(msgs, ["me"])[0].private is True
    ((_, msgs),) = parse_chat("c.txt", b"Me: hello\nme: again\n")
    assert chunk_messages(msgs, ["ME"])[0].private is False
