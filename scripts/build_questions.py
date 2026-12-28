"""Write eval/questions.jsonl, the hand-written retrieval test set.

Each question records:
  id              Q01..Q30
  question        phrased the way a technician would ask, not copied from the docs
  category        lookup | multi_doc | manual | daily_log | unanswerable
  answer_doc_ids  documents that contain the answer (a hit on any one counts)
  expected        short reference answer, for judging the generated answer
  evidence        an exact quote from one of answer_doc_ids (tests check it exists)

The questions were written after reading the generated data (seed 42). If the
generator or its seed changes, tests/test_dataset.py will flag any question
whose evidence no longer appears in its documents.
"""

import json
from pathlib import Path

Q = [
    # --- Multi-document story arcs -----------------------------------------
    ("The 40 HP compressor kept tripping in October. What turned out to be the real cause and how was it fixed?",
     "multi_doc", ["WO-0071", "LOG-2026-10-21"],
     "A faulty thermal overload relay that tripped at 48 A although set to 60 A; it was replaced and set to 60 A.",
     "it tripped at 48 A on a bench test"),
    ("How many times did COMP-40 trip in October 2026?",
     "multi_doc", ["WO-0052", "WO-0063", "WO-0071"],
     "Three times: 6, 13 and 21 October.",
     "Third overload trip in October"),
    ("What stop-gap measure was used on the tread extruder gearbox leak before the seal could be changed?",
     "multi_doc", ["WO-0026", "LOG-2026-09-18"],
     "A drip tray was placed and 2 L of ISO VG 320 gear oil was topped up, with daily top-ups until the shutdown.",
     "Placed a drip tray and topped up 2 L of ISO VG 320 gear oil"),
    ("When was the extruder gearbox seal finally replaced, and which parts went in?",
     "multi_doc", ["WO-0040", "LOG-2026-09-27"],
     "27 Sep 2026: output shaft oil seal 110x140x13, a shaft sleeve and 18 L of ISO VG 320 gear oil.",
     "Oil seal 110x140x13 - 1 no"),
    ("After the heater coil was cleaned, what did the stack temperature come down to?",
     "multi_doc", ["WO-0106", "LOG-2026-11-15"],
     "About 270 °C.",
     "Stack temperature came down to 270 °C"),
    ("Why was the thermic fluid heater's flue gas so hot in early November?",
     "multi_doc", ["WO-0100", "WO-0106"],
     "Soot build-up on the heater coil; stack temperature reached 340 °C against 260-280 °C normal.",
     "Suspected soot build-up on the heater coil."),
    # --- Single work-order lookups ------------------------------------------
    ("What was wrong with the cushion gum extruder when the tread width kept varying in November?",
     "lookup", ["WO-0101"],
     "The die plate was worn at the land area; a reconditioned die plate was fitted.",
     "Die plate worn at the land area."),
    ("Why did the masticator motor trip on 8 October?",
     "lookup", ["WO-0055"],
     "Batches were being overfed beyond the rated charge; operators were re-briefed and a batch weight limit set.",
     "Batches being overfed beyond the rated charge."),
    ("What made the cooling conveyor belt wander off to one side and rub the frame?",
     "lookup", ["WO-0021"],
     "Compound build-up on the return idlers; they were cleaned and the belt re-tracked.",
     "Build-up of compound on the return idlers."),
    ("What discharge temperature was recorded when the screw compressor tripped in September?",
     "lookup", ["WO-0006"],
     "202 °C, caused by choked intercooler fins.",
     "discharge temperature recorded at 202 °C"),
    ("The 600 kVA generator would not crank during a power cut in September. What was done?",
     "lookup", ["WO-0031"],
     "The battery bank was charged and one failed battery was replaced.",
     "Charged the battery bank and replaced one failed battery."),
    ("During the October safety check on Mill 2, how far did the rolls run on after the trip wire was pulled, and why?",
     "lookup", ["WO-0057"],
     "214 mm, because the brake drum was contaminated with grease.",
     "the rolls travelled 214 mm"),
    ("What bearing temperature did the warm-up mill reach in November and what was the reason?",
     "lookup", ["WO-0114"],
     "90 °C on the front roll drive side bearing, due to grease starvation from a disconnected auto-lubrication line.",
     "bearing temperature measured at 90 °C"),
    ("Who fixed the feed mill brake problem on 11 November, and how long was the mill down?",
     "lookup", ["WO-0103"],
     "Rahul; 2.5 hours of downtime.",
     "downtime_hours: 2.5"),
    # --- Manuals ------------------------------------------------------------
    ("How often should the gearbox oil on the tread extruder be changed?",
     "manual", ["MAN-EXT-1"],
     "Every 4,000 running hours.",
     "Every 4,000 running hours"),
    ("At what pressure are the compressor safety valves supposed to lift?",
     "manual", ["MAN-COMP"],
     "8 bar.",
     "they must lift at 8 bar"),
    ("What acid number means the thermic fluid needs replacing?",
     "manual", ["MAN-TFH-1"],
     "A total acid number above 0.5 mg KOH/g.",
     "Total acid number above 0.5 mg KOH/g"),
    ("Roughly how much diesel does the big generator use per hour?",
     "manual", ["MAN-DG"],
     "About 58 litres per hour at typical plant load.",
     "DG-600 uses about 58 litres per hour"),
    ("After repairing a mill drive, how much coupling misalignment is acceptable?",
     "manual", ["MAN-MILL"],
     "0.1 mm.",
     "allowed misalignment is 0.1 mm"),
    ("What is the minimum air pressure the kneader rams need to close fully?",
     "manual", ["MAN-COMP"],
     "5.5 bar.",
     "need at least 5.5 bar"),
    ("How quickly does the main backup generator start after the grid fails?",
     "manual", ["MAN-DG"],
     "Within 15 seconds.",
     "within 15 seconds"),
    # --- Daily logs (date-specific facts) -----------------------------------
    ("What was the power factor on 14 October 2026?",
     "daily_log", ["LOG-2026-10-14"],
     "0.981.",
     "Power factor: 0.981."),
    ("How long did the generator run during the power cut on 7 November?",
     "daily_log", ["LOG-2026-11-07"],
     "3.0 hours, using 174 litres of diesel.",
     "DG-600 ran 3.0 h"),
    ("Which technician was on leave on 14 October 2026?",
     "daily_log", ["LOG-2026-10-14"],
     "Vinod.",
     "On leave: Vinod."),
    ("On which days was there an 8-hour scheduled shutdown?",
     "multi_doc", ["LOG-2026-09-27", "LOG-2026-11-15", "WO-0040", "WO-0106"],
     "27 September and 15 November 2026.",
     "Scheduled shutdown: Yes, 8-hour scheduled shutdown"),
    # --- Unanswerable: the bot should say it doesn't know -------------------
    ("What is the warranty period on the screw compressor?",
     "unanswerable", [], "Not in the documents.", None),
    ("Which vendor supplies the dust collector filter bags?",
     "unanswerable", [], "Not in the documents.", None),
    ("What was the plant's electricity bill for October?",
     "unanswerable", [], "Not in the documents (only meter readings are logged, not cost).", None),
    ("How many tyres were retreaded in November?",
     "unanswerable", [], "Not in the documents (production output is not logged).", None),
    ("What work was done on the thermic fluid heater in December 2026?",
     "unanswerable", [], "Not in the documents (the logs end on 30 Nov 2026).", None),
]


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "eval" / "questions.jsonl"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for i, (question, category, ids, expected, evidence) in enumerate(Q, start=1):
            row = {
                "id": f"Q{i:02d}",
                "question": question,
                "category": category,
                "answer_doc_ids": ids,
                "answerable": category != "unanswerable",
                "expected": expected,
                "evidence": evidence,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(Q)} questions to {out}")


if __name__ == "__main__":
    main()
