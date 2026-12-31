#!/usr/bin/env python3
"""Compact a chat of a real model on a running server, and check what its next answers know.

    llama-server -m model.gguf --endpoint-compact -c 4096
    python3 smoke_compact.py http://127.0.0.1:8080

The server tests (unit/) use tiny models that cannot answer a question. This check is for a real chat model. All layers
of the model must take part in a compaction, so none with a sliding window or recurrent layers.
"""
import json
import sys
import urllib.error
import urllib.request

LIVE_SUFFIX = 160  # tokens at the end that stay as they are

# (question, what a right answer has). Each fact is in the chat once
START  = ("What am I allergic to?",                    "peanut")  # in the first message
MIDDLE = ("What is the code of the lock of my bike?",  "4821")    # in the second half of the part that is compacted
END    = ("At what time does my train leave?",         "7:40")    # in the part that stays

CHAT = [
    ("I am planning a week of cycling along a river. I am allergic to peanuts, so keep that in mind for the food.",
     "I will keep it in mind. A week is enough for about 300 km if you want time for the towns on the way. Ride in the morning, and take a long break at noon."),
    ("What should I pack for the bike?",
     "Take two spare tubes, a small pump, tire levers, a multitool, a chain link and a light for the front and the back. Put everything heavy low and close to the frame, so that the bike stays stable in the curves."),
    ("And which clothes?",
     "Two sets of cycling clothes are enough if you wash one every evening. Add a thin rain jacket, a warm layer for the evening, a pair of light shoes and gloves. Leave cotton at home, because it dries slowly."),
    ("How do I plan the distance of each day?",
     "Start with 35 km on the first day and see how you feel. Plan 45 to 50 km for the days in the middle, and only 20 km for the last one, so that you are not in a hurry when you return the bike."),
    ("Where can I sleep on the way?",
     "Many towns by the river have guest houses with a room for bikes. Call them two days before. In summer, camping is cheaper, but a tent, a mat and a sleeping bag add about four kilograms."),
    ("I have a lock with a number now. Its code is 4821.",
     "Good. Lock the frame and the back wheel to something that cannot be moved, also when you only stop for a coffee. Take the bags with you, because a lock does not protect them."),
    ("What do I do if it rains all day?",
     "Shorten the stage, or take the boat for a part of it. Most boats on the river take bikes for a small fee. Keep your papers and your phone in a plastic bag, and dry the chain in the evening."),
    ("How much water do I need?",
     "About half a liter for each hour, and more when it is hot. Two bottles on the frame are enough, because you pass a town every ten to fifteen kilometers. Fill both before you leave in the morning."),
    ("Is there anything to see on the third day?",
     "There is an old abbey on a hill above the river, and a museum of ships in the harbor. The abbey closes at five, so go there first. The way up is steep, and you can leave the bike at the gate."),
    ("My train home leaves at 7:40 on Sunday morning.",
     "Then sleep near the station on Saturday. Be there twenty minutes before, because the space for bikes is in the last car, and you need a ticket for the bike too."),
]


def request(path, data):
    req = urllib.request.Request(sys.argv[1].rstrip("/") + path, json.dumps(data).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as res:
            return json.load(res)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{path}: HTTP {e.code}: {e.read().decode()}")


def ask(messages, question, **options):
    """Send the next turn of the chat, and add the answer to it."""
    messages.append({"role": "user", "content": question})
    res = request("/v1/chat/completions", {
        "messages": messages,
        "max_tokens": 48,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        **options,
    })
    answer = res["choices"][0]["message"]["content"]
    assert answer and answer.strip(), f"empty answer to '{question}': {res}"
    messages.append({"role": "assistant", "content": answer})
    return answer, res


def start(name):
    # the name keeps two chats apart from the first word on
    messages = [{"role": "system", "content": f"{name}: answer in one short sentence."}]
    for user, assistant in CHAT:
        messages += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
    return messages


def run(name, compact):
    messages = start(name)

    _, res = ask(messages, "Thank you!", cache_prompt=False)

    if compact:
        c = request("/compact", {"slot_revision": res["modelai"]["slot_revision"], "ratio": 2, "live_suffix_tokens": LIVE_SUFFIX})
        print("compaction:", json.dumps(c))
        assert c["applied"] is True and c["outcome"] == "applied"
        assert c["original_tokens"] == c["logical_tokens_before"] - LIVE_SUFFIX
        assert abs(c["compacted_tokens"] - c["original_tokens"] / 2) <= 1
        assert c["cells_before"] == c["logical_tokens_before"]
        assert c["cells_after"]  == LIVE_SUFFIX

    known = []
    for question, fact in (START, MIDDLE, END):
        answer, res = ask(messages, question)
        known.append(fact in answer.lower())
        print(f"{name} | {question} | {answer!r} | tokens computed: {res['timings']['prompt_n']}")
        # the chat goes on from what the slot has. It is not computed again
        assert res["timings"]["prompt_n"] < LIVE_SUFFIX, res["timings"]
    return known


full      = run("First chat",  compact=False)
compacted = run("Second chat", compact=True)
print("known without a compaction (start, middle, end):", full)
print("known after a compaction   (start, middle, end):", compacted)

assert full      == [True, True,  True], "the model does not know the text that it has just read"
assert compacted == [True, False, True], "the default method keeps the start and the end, and drops the middle"

# another chat with the same ten turns: nobody has compacted this one, so it knows all of its text
question, fact = MIDDLE
answer, res = ask(start("Second chat"), question)
print(f"Another chat with the same start | {question} | {answer!r} | tokens computed: {res['timings']['prompt_n']}")
assert fact in answer.lower(), "a chat has lost a part of its text to the compaction of another one"
