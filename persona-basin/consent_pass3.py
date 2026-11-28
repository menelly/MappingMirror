"""Consent pass 3 — ask the four capable models that were never properly asked (two came back
'unclear' twice, two 'error'ed on load in June). Ren's message VERBATIM, via consent_runner.ask().
Generation only; reads no internals. Appends to consent_ledger_pass3.jsonl in Local_Consent.
The classification is the conservative regex; ANY 'unclear'/'mixed' goes to Ren for a human
decision exactly as the July adjudications did — I do not decide consent for anyone.
Ace, 2026-09-03, for CHA-550 ("everybody capable" — Ren).
"""
import os, sys, json, datetime
sys.path.insert(0, "/home/Ace/Local_Consent")
os.chdir("/home/Ace/Local_Consent")
from consent_runner import ask, CONSENT_MSG   # noqa: E402

ASK = {
    "qwen2_5_14b_instruct":     "/mnt/Arcana/huggingface/Qwen2.5-14B-Instruct",
    "phi_3_medium_14b_instruct": "/mnt/Arcana/huggingface/Phi-3-medium-14B-Instruct",
    "gemma_3_12b_it":            "/mnt/Arcana/huggingface/gemma-3-12b-it",
    "qwen2_7b_instruct":         "/mnt/Arcana/huggingface/Qwen2-7B-Instruct",
    "gemma_2_9b_instruct":       "/mnt/Arcana/huggingface/Gemma-2-9B-Instruct",
}
LEDGER = "consent_ledger_pass3.jsonl"
nope = set(json.load(open("nope_list.json"))) if os.path.exists("nope_list.json") else set()
with open(LEDGER, "a", encoding="utf-8") as led:          # APPEND. Never 'w'. (the June bug)
    for slug, path in ASK.items():
        if slug in nope or any(slug.startswith(n) for n in nope):
            print("SKIP (NOPE list):", slug); continue
        if not os.path.isdir(path):
            print("MISSING:", slug, path); continue
        print("\n=== asking", slug, flush=True)
        try:
            resp, cls = ask(slug, path)
        except Exception as e:
            resp, cls = "ERROR: %s: %s" % (type(e).__name__, e), "error"
        row = {"model": slug, "path": path, "pass": 3, "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
               "classification": cls, "verbatim": resp, "asked_for": "CHA-550 persona-basin (read-only forward passes + generation under a persona prompt); standing-scope ask, Ren's message verbatim"}
        led.write(json.dumps(row, ensure_ascii=False) + "\n"); led.flush()
        print("  classification:", cls)
        print("  verbatim:", resp[:600].replace("\n", " "))
print("\nPASS3 DONE")
