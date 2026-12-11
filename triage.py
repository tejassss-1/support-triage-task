#!/usr/bin/env python3
"""Support triage: tag messages into 8 intents, draft 10 policy-based replies, report cost.

Usage:
  python triage.py --messages messages.csv --policy policy.md          # real run
  python triage.py --messages messages.csv --policy policy.md --dry-run  # estimate only, no API calls

messages CSV needs columns: message_id,message      policy.md is your reply policy (plain text/markdown)
Needs: pip install anthropic   and   ANTHROPIC_API_KEY in the environment.
"""
import argparse, csv, json, re, statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TAGGER = "claude-haiku-5-5"
DRAFTER = "claude-sonnet-5-5"

# USD per 1M tokens, list price for prompts <=100K. Check platform.claude.com/docs/en/about-claude/pricing
PRICES = {
    "claude-haiku-5-5": {"in": 0.10, "out": 0.50, "cache_read": 0.01},
    "claude-sonnet-5-5": {"in": 2.00, "out": 10.00, "cache_read": 0.10},
}

# The 8 intents from reply_policy.txt
INTENTS = {
    "payment_failed": "Payment failed/pending, or money debited but no access to the course",
    "refund_request": "Wants a refund, to cancel an order and get money back, or asks the refund process",
    "certificate_not_received": "Certificate not received, late, or its download link not working",
    "login_issue": "OTP not coming, cannot log in, forgot password, user not found, login loop/logout",
    "course_access": "Course will not open, module locked after payment, videos/audio not working, cannot find purchased course",
    "price_question": "Price, discount or student discount, discount code, EMI, why a course is expensive",
    "job_guarantee_question": "Asks about job, placement, internship guarantee or whether companies will call after the course",
    "stop_messages": "STOP, unsubscribe, remove my number, do not send messages again",
}

usage = defaultdict(lambda: {"in": 0, "out": 0, "cache_read": 0, "calls": 0})


def call(client, model, system, user, max_tokens):
    r = client.messages.create(
        model=model, max_tokens=max_tokens,
        system=system, messages=[{"role": "user", "content": user}],
    )
    u = usage[model]
    u["in"] += r.usage.input_tokens
    u["out"] += r.usage.output_tokens
    u["cache_read"] += getattr(r.usage, "cache_read_input_tokens", 0) or 0
    u["calls"] += 1
    m = re.search(r"\{.*\}", r.content[0].text, re.S)
    return json.loads(m.group(0)) if m else {}


def tag_one(client, row):
    system = (
        "Classify the customer support message into exactly one intent.\n"
        + "\n".join(f"- {k}: {v}" for k, v in INTENTS.items())
        + '\nReply with JSON only: {"intent": "<intent>", "confidence": <0-1>}'
    )
    try:
        out = call(client, TAGGER, system, row["text"], 60)
        intent = out.get("intent") if out.get("intent") in INTENTS else "unparsed"
        return {**row, "intent": intent, "confidence": float(out.get("confidence", 0))}
    except Exception as e:
        return {**row, "intent": "error", "confidence": 0.0, "error": str(e)}


def pick_for_drafting(tagged, n=10):
    """One highest-confidence example per intent, then fill with the lowest-confidence messages."""
    chosen, seen = [], set()
    for r in sorted(tagged, key=lambda r: -r["confidence"]):
        if r["intent"] in INTENTS and r["intent"] not in seen:
            chosen.append(r); seen.add(r["intent"])
    rest = [r for r in sorted(tagged, key=lambda r: r["confidence"]) if r not in chosen]
    return (chosen + rest)[:n]


def draft_one(client, row, policy):
    system = [{
        "type": "text",
        "text": (
            "You draft customer support replies. Follow this policy strictly; never promise "
            "anything it does not allow.\n\n<policy>\n" + policy + "\n</policy>\n\n"
            "Write a warm, concise reply (max 120 words). If the policy does not cover the "
            'request, say what you can do and set needs_human true. Reply with JSON only: '
            '{"reply": "...", "policy_rule_used": "<rule or none>", "needs_human": true|false}'
        ),
        "cache_control": {"type": "ephemeral"},
    }]
    user = f"Intent: {row['intent']}\nCustomer message: {row['text']}"
    try:
        return {"id": row["id"], "intent": row["intent"], **call(client, DRAFTER, system, user, 400)}
    except Exception as e:
        return {"id": row["id"], "intent": row["intent"], "error": str(e)}


def cost(model, u):
    p = PRICES[model]
    return (u["in"] * p["in"] + u["out"] * p["out"] + u["cache_read"] * p["cache_read"]) / 1e6


def report(n_msgs, n_drafts):
    t, d = usage[TAGGER], usage[DRAFTER]
    tag_per_msg = cost(TAGGER, t) / max(n_msgs, 1)
    draft_per_msg = cost(DRAFTER, d) / max(n_drafts, 1)
    rep = {
        "measured_total_usd": round(cost(TAGGER, t) + cost(DRAFTER, d), 4),
        "tagging_per_1000_usd": round(tag_per_msg * 1000, 3),
        "drafting_per_1000_usd": round(draft_per_msg * 1000, 3),
        "tag_plus_draft_every_message_per_1000_usd": round((tag_per_msg + draft_per_msg) * 1000, 3),
        "batch_api_discount_note": "Batch API is 50% off both lines if you can wait up to 24h",
        "usage": {k: dict(v) for k, v in usage.items()},
    }
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--messages", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--drafter", default="claude-sonnet-5-5", help="e.g. claude-haiku-5-5 to cut drafting cost")
    ap.add_argument("--check", help="CSV with message_id,intent to compare the model's tags against")
    a = ap.parse_args()

    global DRAFTER
    DRAFTER = a.drafter
    rows = [{"id": r["message_id"], "text": r["message"].strip()}
            for r in csv.DictReader(open(a.messages, encoding="utf-8"))][:200]
    policy = Path(a.policy).read_text(encoding="utf-8")
    Path(a.out).mkdir(exist_ok=True)

    if a.dry_run:  # rough token estimate: 4 chars/token
        est = lambda s: len(s) // 4
        sys_tag = est("\n".join(INTENTS.values())) + 80
        usage[TAGGER] = {"in": sum(sys_tag + est(r["text"]) for r in rows), "out": 25 * len(rows),
                         "cache_read": 0, "calls": len(rows)}
        usage[DRAFTER] = {"in": 10 * (est(policy) + 100 + 30), "out": 10 * 80, "cache_read": 0, "calls": 10}
        print(json.dumps(report(len(rows), 10), indent=2))
        return

    import anthropic
    client = anthropic.Anthropic()

    with ThreadPoolExecutor(8) as ex:
        tagged = list(ex.map(lambda r: tag_one(client, r), rows))
    with open(f"{a.out}/tagged.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "intent", "confidence", "error"], extrasaction="ignore")
        w.writeheader(); w.writerows(tagged)

    picks = pick_for_drafting(tagged)
    # warm the policy cache with the first call, then run the rest in parallel
    drafts = [draft_one(client, picks[0], policy)]
    with ThreadPoolExecutor(5) as ex:
        drafts += list(ex.map(lambda r: draft_one(client, r, policy), picks[1:]))
    Path(f"{a.out}/drafts.json").write_text(json.dumps(drafts, indent=2, ensure_ascii=False), encoding="utf-8")

    if a.check:
        truth = {r["message_id"]: r["intent"] for r in csv.DictReader(open(a.check, encoding="utf-8"))}
        miss = [(r["id"], r["intent"], truth[r["id"]]) for r in tagged if r["id"] in truth and r["intent"] != truth[r["id"]]]
        print(f"Agreement with check file: {len(tagged) - len(miss)}/{len(tagged)}; mismatches (id, model, expected): {miss}")
    counts = defaultdict(int)
    for r in tagged: counts[r["intent"]] += 1
    rep = report(len(rows), len(picks))
    rep["intent_counts"] = dict(counts)
    rep["median_confidence"] = round(statistics.median(r["confidence"] for r in tagged), 2)
    Path(f"{a.out}/cost_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
