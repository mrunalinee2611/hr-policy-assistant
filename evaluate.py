"""Evaluate the HR Policy Assistant on a fixed set of test questions.

Usage:
    python evaluate.py                      # retrieval checks only (fast, no LLM)
    python evaluate.py --answers            # also check the LLM's written answers (slow)
    python evaluate.py --label "chunk 40"   # name this run so you can compare runs later
"""
import argparse
import re

import psycopg

from db import get_conn
from rag import THRESHOLD, ask, retrieve

# (question, expected source file, facts that must appear)
# expected source None = no document answers it, so the assistant should refuse.
TESTS = [
    ("How many days of paid leave do I get per year?", "leave_policy.txt", ["18 days"]),
    ("How many sick leave days do I get?", "leave_policy.txt", ["10 days"]),
    ("How many days off do I get when I am ill?", "leave_policy.txt", ["10 days"]),
    ("Can I carry over unused leave?", "leave_policy.txt", ["5 days"]),
    ("How long is parental leave?", "leave_policy.txt", ["12 weeks"]),
    ("When do I need a doctor's note?", "leave_policy.txt", ["3 consecutive days"]),
    ("How early must I request leave?", "leave_policy.txt", ["5 working days"]),
    ("Can I work from home?", "remote_work_policy.txt", ["2 days per week"]),
    ("What are the core collaboration hours?", "remote_work_policy.txt", ["10 AM to 3 PM"]),
    ("Do I get an allowance for a home desk?", "remote_work_policy.txt", ["300 dollars"]),
    ("Do I need a VPN at home?", "remote_work_policy.txt", ["VPN"]),
    ("Does the company pay for my internet?", "remote_work_policy.txt", ["not reimburse"]),
    ("How many days do I have to submit expense claims?", "expenses_policy.txt", ["30 days"]),
    ("What is the hotel limit per night?", "expenses_policy.txt", ["150 dollars"]),
    ("How much can I claim for meals on a business trip?", "expenses_policy.txt", ["50 dollars"]),
    ("Who approves an expense above 500 dollars?", "expenses_policy.txt", ["department head"]),
    ("When do I need to book flights?", "expenses_policy.txt", ["14 days in advance"]),
    # Questions the documents cannot answer: the assistant should say "I don't know".
    ("What is the dress code?", None, []),
    ("Who won the football match?", None, []),
    ("What is the salary of a manager?", None, []),
    ("How do I reset my laptop password?", None, []),
    ("What are the office parking rules?", None, []),
    ("What is the company stock price?", None, []),
]

# Words that carry no meaning on their own. Words like "all", "only" and "each" are
# deliberately NOT here, because invented claims often hide in exactly those words.
STOPWORDS = set(
    """a an the is are was were be been being of and or to in on at for with by from as it its
    this that these those you your yours i me my we our they their he she him her not no yes do
    does did can could will would should may must have has had if then than so such which who
    whom what when where how""".split()
)

# A sentence is flagged when fewer than this share of its words appear in the context.
MIN_OVERLAP = 0.7


def stem(word):
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    return word


def content_words(text):
    words = re.findall(r"[a-z0-9']+", text.lower())
    return [stem(w) for w in words if w not in STOPWORDS]


def unsupported_sentences(answer, context):
    """Return (overlap, sentence) for sentences that use many words not found in the context.
    A crude warning light, not a proof: it can miss lies and flag harmless rewording."""
    context_words = set(content_words(context))
    flagged = []
    for sentence in re.split(r"(?<=[.!?])\s+", answer.strip()):
        words = content_words(sentence)
        if len(words) < 3:
            continue
        overlap = sum(w in context_words for w in words) / len(words)
        if overlap < MIN_OVERLAP:
            flagged.append((round(overlap, 2), sentence))
    return flagged


def collect():
    """Run retrieval once per question and keep the results."""
    rows = []
    for question, expected_source, facts in TESTS:
        rows.append({
            "question": question,
            "expected_source": expected_source,
            "facts": facts,
            "results": retrieve(question, k=3),  # [(score, chunk), ...] best first
        })
    return rows


def kept_text(row, threshold):
    kept = [c for score, c in row["results"] if score >= threshold]
    return kept, " ".join(c["text"] for c in kept).lower()


def judge(row, threshold):
    """Return (passed, reason) for one question at a given threshold."""
    top_score, top_chunk = row["results"][0]
    kept, text = kept_text(row, threshold)
    if row["expected_source"] is None:
        return (True, "refused") if not kept else (False, "answered but should refuse")
    if not kept:
        return False, "refused but should answer"
    if top_chunk["source"] != row["expected_source"]:
        return False, f"top chunk from {top_chunk['source']}"
    if not all(f.lower() in text for f in row["facts"]):
        return False, "fact missing from context"
    return True, "ok"


def summarize(rows, threshold):
    answerable = [r for r in rows if r["expected_source"]]
    unanswerable = [r for r in rows if not r["expected_source"]]
    top_right = sum(r["results"][0][1]["source"] == r["expected_source"] for r in answerable)
    context_ok = sum(judge(r, threshold)[0] for r in answerable)
    refused_ok = sum(judge(r, threshold)[0] for r in unanswerable)
    return {
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "top_source_correct": top_right,
        "context_ok": context_ok,
        "unanswerable_refused": refused_ok,
    }


def pct(a, b):
    return f"{a}/{b} ({round(100 * a / b)}%)" if b else "n/a"


def save_run(label, threshold, s, answers_ok, grounded_ok):
    try:
        with get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_runs (
                    id SERIAL PRIMARY KEY,
                    ran_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    label TEXT,
                    threshold DOUBLE PRECISION,
                    answerable INT,
                    unanswerable INT,
                    top_source_correct INT,
                    context_ok INT,
                    unanswerable_refused INT,
                    answers_ok INT
                )
                """
            )
            conn.execute("ALTER TABLE eval_runs ADD COLUMN IF NOT EXISTS grounded_ok INT")
            conn.execute(
                """
                INSERT INTO eval_runs
                    (label, threshold, answerable, unanswerable, top_source_correct,
                     context_ok, unanswerable_refused, answers_ok, grounded_ok)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (label, threshold, s["answerable"], s["unanswerable"],
                 s["top_source_correct"], s["context_ok"], s["unanswerable_refused"],
                 answers_ok, grounded_ok),
            )
        print("\nRun saved to the eval_runs table.")
    except psycopg.Error as e:
        print(f"\nwarning: could not save the run: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true",
                        help="also call the LLM and check its written answers (slow)")
    parser.add_argument("--label", default="", help="a name for this run")
    args = parser.parse_args()

    print(f"Evaluating {len(TESTS)} questions at threshold {THRESHOLD} ...\n")
    rows = collect()

    print(f"{'':6}{'score':>6}  {'top source':24} question")
    for row in rows:
        passed, reason = judge(row, THRESHOLD)
        top_score, top_chunk = row["results"][0]
        mark = "PASS" if passed else "FAIL"
        note = "" if passed else f"   <-- {reason}"
        print(f"{mark:6}{top_score:6.2f}  {top_chunk['source']:24} {row['question']}{note}")

    s = summarize(rows, THRESHOLD)
    print("\nSUMMARY")
    print(f"  Top chunk is from the right document : {pct(s['top_source_correct'], s['answerable'])}")
    print(f"  Context contains the answer          : {pct(s['context_ok'], s['answerable'])}")
    print(f"  Unanswerable questions refused       : {pct(s['unanswerable_refused'], s['unanswerable'])}")

    # Near misses: scores close to the threshold are the risky ones.
    risky = [r for r in rows
             if abs(r["results"][0][0] - THRESHOLD) <= 0.05]
    if risky:
        print("\nNEAR THE THRESHOLD (within 0.05):")
        for r in risky:
            print(f"  {r['results'][0][0]:.2f}  {r['question']}")

    print("\nTHRESHOLD SWEEP (what would change if the threshold moved)")
    print(f"  {'threshold':>9}  {'answers found':>14}  {'refused correctly':>18}")
    for i in range(0, 7):
        t = round(0.35 + 0.05 * i, 2)
        x = summarize(rows, t)
        flag = "   <- current" if abs(t - THRESHOLD) < 1e-9 else ""
        print(f"  {t:9.2f}  {pct(x['context_ok'], x['answerable']):>14}  "
              f"{pct(x['unanswerable_refused'], x['unanswerable']):>18}{flag}")

    answers_ok = None
    grounded_ok = None
    if args.answers:
        print("\nCHECKING WRITTEN ANSWERS (this calls the LLM, so it takes a while) ...")
        answers_ok = 0
        grounded_ok = 0
        checked = 0
        for row in rows:
            if row["expected_source"] is None:
                continue
            result = ask(row["question"])
            checked += 1
            answer = re.sub(r"\$(\d+)", r"\1 dollars", result["answer"]).lower()
            ok = all(f.lower() in answer for f in row["facts"])
            answers_ok += ok

            context = " ".join(src["text"] for src in result["sources"])
            flagged = unsupported_sentences(result["answer"], context)
            grounded_ok += not flagged

            print(f"  {'PASS' if ok else 'FAIL'}  {row['question']}\n        -> {result['answer']}")
            for overlap, sentence in flagged:
                print(f"        ?? possibly not in the documents (overlap {overlap}): {sentence}")

        print(f"\n  Answers containing the key fact       : {pct(answers_ok, checked)}")
        print(f"  Answers fully supported by the context: {pct(grounded_ok, checked)}")
        print("  (both are approximate: read the FAIL and ?? lines yourself)")

    save_run(args.label, THRESHOLD, s, answers_ok, grounded_ok)


if __name__ == "__main__":
    main()
