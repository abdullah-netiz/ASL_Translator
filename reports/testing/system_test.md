# System test evidence

Run 2026-12-04 12:34:08 against the live server. **32 / 35 passed.**

| Group | Case | Input | Expected | Output | Result |
|---|---|---|---|---|---|
| http | GET /health | - | status ok | healthy | PASS |
| http | GET /api/vocab?list=all | - | 2,304 words | 2304 | PASS |
| boundary | GET /api/vocab?list=bogus | unknown list | falls back to default list | everyday (366) | PASS |
| sentence | HELLO ME DEAF (P47) | 99 frames | hello me deaf | {"words": ["hello", "me", "deaf"], "english": "Hello, I am deaf.", "recall": "3/3"} | PASS |
| sentence | YOU NAME WHAT (P47) | 104 frames | you name what | {"words": ["you", "name", "what"], "english": "What is your name?", "recall": "3/3"} | PASS |
| sentence | TOMORROW ME GO SCHOOL (P15) | 188 frames | tomorrow me go school | {"words": ["tomorrow", "answer", "school"], "english": "The answer will be at school tomorrow.", "recall": "2/4"} | FAIL |
| sentence | ME WANT DRINK WATER (P35) | 116 frames | me want drink water | {"words": ["me", "want", "drink", "water"], "english": "I want to drink water.", "recall": "4/4"} | PASS |
| sentence | ME NOT UNDERSTAND (P49) | 63 frames | me not understand | {"words": ["me", "not", "understand"], "english": "I do not understand.", "recall": "3/3"} | PASS |
| sentence | THANK_YOU HELP ME (P48) | 73 frames | thank_you help me | {"words": ["good", "help"], "english": "Good help.", "recall": "1/3"} | FAIL |
| sentence | WHERE BATHROOM (P47) | 69 frames | where bathroom | {"words": ["where", "bathroom"], "english": "Where is the bathroom?", "recall": "2/2"} | PASS |
| sentence | MY MOTHER TEACHER (P35) | 89 frames | my mother teacher | {"words": ["my", "mother"], "english": "My mother.", "recall": "2/3"} | PASS |
| sentence | FRIEND HAPPY (P48) | 49 frames | friend happy | {"words": ["friend"], "english": "Friend.", "recall": "1/2"} | PASS |
| sentence | ME LIKE BOOK (P42) | 66 frames | me like book | {"words": ["sorry", "like"], "english": "I'm sorry like that.", "recall": "1/3"} | FAIL |
| word | HELLO (P15) | 32 frames | hello | {"word": "hello", "top3": ["hello", "hear", "breakfast"]} | PASS |
| word | WATER (P15) | 64 frames | water | {"word": "water", "top3": ["water", "talk", "six"]} | PASS |
| word | SCHOOL (P15) | 36 frames | school | {"word": "school", "top3": ["school", "paper", "movie"]} | PASS |
| word | TEACHER (P15) | 38 frames | teacher | {"word": "teacher", "top3": ["teacher", "teach", "none"]} | PASS |
| word | FRIEND (P15) | 35 frames | friend | {"word": "friend", "top3": ["friend", "month", "when"]} | PASS |
| word | BOOK (P15) | 35 frames | book | {"word": "book", "top3": ["book", "some", "class"]} | PASS |
| word | MOTHER (P15) | 35 frames | mother | {"word": "mother", "top3": ["mother", "parents", "father"]} | PASS |
| word | HAPPY (P15) | 63 frames | happy | {"word": "happy", "top3": ["happy", "feel", "mad"]} | PASS |
| word | HELP (P15) | 61 frames | help | {"word": "help", "top3": ["help", "call", "watch"]} | PASS |
| word | UNDERSTAND (P15) | 33 frames | understand | {"word": "understand", "top3": ["understand", "warm", "many"]} | PASS |
| invalid | wrong-size binary, bad JSON, 3-number frame | malformed messages | ignored, connection stays open | pong | PASS |
| invalid | unknown mode / word list | set_mode bogus, set_vocab bogus | keeps previous setting | {"mode_ack": "sentence", "vocab_ack": "everyday"} | PASS |
| boundary | 8 s of empty frames (no person) | 120 zero frames | no translation | 0 | PASS |
| boundary | 4-frame twitch (0.27 s) | 4 frames + idle | discarded (below 10-frame minimum) | 0 | PASS |
| boundary | 'Translate now' with almost nothing buffered | 4 frames + force_cut | translation or polite notice, no crash | (no sign recognised) | PASS |
| boundary | body visible, hands never detected | 99 frames | no translation | 0 | PASS |
| boundary | continuous signing longer than 20 s | 1159 frames | split at the 300-frame limit | ["max_duration_reached", "max_duration_reached", "max_duration_reached", "pause_detected"] | PASS |
| consistency | 3x HELLO ME DEAF | same frames | identical output 3 times | 1 distinct | PASS |
| consistency | 3x YOU NAME WHAT | same frames | identical output 3 times | 1 distinct | PASS |
| consistency | 3x TOMORROW ME GO SCHOOL | same frames | identical output 3 times | 1 distinct | PASS |
| consistency | 3x word HELLO | same frames | identical output 3 times | 1 distinct | PASS |
| consistency | 3x word WATER | same frames | identical output 3 times | 1 distinct | PASS |
