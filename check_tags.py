#!/usr/bin/env python3
"""Free accuracy check, no API needed.
  python check_tags.py make    -> writes review_sample.csv (40 random messages, intent column blank)
  python check_tags.py score   -> compares your filled-in review_sample.csv with baseline_tags.csv
"""
import csv, random, sys

INTENTS = ["payment_failed", "refund_request", "certificate_not_received", "login_issue",
           "course_access", "price_question", "job_guarantee_question", "stop_messages"]
rows = list(csv.DictReader(open("baseline_tags.csv", encoding="utf-8")))

if sys.argv[1:] == ["make"]:
    random.seed(7)
    pick = random.sample(rows, 40)
    with open("review_sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["message_id", "message", "your_intent"])
        for r in pick: w.writerow([r["message_id"], r["message"], ""])
    print("Wrote review_sample.csv. Fill the your_intent column using ONLY:\n  " + "\n  ".join(INTENTS))
elif sys.argv[1:] == ["score"]:
    truth = {r["message_id"]: r["intent"] for r in rows}
    mine = list(csv.DictReader(open("review_sample.csv", encoding="utf-8")))
    done = [r for r in mine if r["your_intent"].strip()]
    bad = [(r["message_id"], r["message"], r["your_intent"].strip(), truth[r["message_id"]])
           for r in done if r["your_intent"].strip() != truth[r["message_id"]]]
    print(f"Agreement: {len(done) - len(bad)}/{len(done)}")
    for b in bad: print("DISAGREE", b)
else:
    print(__doc__)
