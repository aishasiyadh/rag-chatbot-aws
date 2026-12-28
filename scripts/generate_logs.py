"""Generate synthetic maintenance documents for a fictional rubber plant.

The layout of the daily logs mirrors a real paper maintenance sheet (utility
readings, diesel, generator hours, compressors, checklist, works details,
spares, technicians), but every value, name and event here is invented.

Output (deterministic for a given --seed):
  data/sample_docs/daily_logs/LOG-YYYY-MM-DD.md   one per day
  data/sample_docs/work_orders/WO-NNNN.md          one per maintenance job
Equipment manuals in data/sample_docs/manuals/ are hand-written and are not
touched by this script.

Usage:
  python scripts/generate_logs.py [--seed 42] [--out data/sample_docs]
"""

from __future__ import annotations

import argparse
import random
import shutil
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

PLANT = "Riverbend Rubber Works (fictional precured tread plant)"
START = date(2026, 9, 1)
END = date(2026, 11, 30)

# --------------------------------------------------------------------------
# Plant model
# --------------------------------------------------------------------------

MACHINES: dict[str, tuple[str, str]] = {
    # id: (description, type used to pick fault templates)
    "KNEADER-1": ("Dispersion kneader 1", "kneader"),
    "KNEADER-2": ("Dispersion kneader 2", "kneader"),
    "MILL-1": ("Two-roll mixing mill 1", "mill"),
    "MILL-2": ("Two-roll mixing mill 2", "mill"),
    "FEED-MILL": ("Extruder feed mill", "mill"),
    "WARM-MILL": ("Extruder warm-up mill", "mill"),
    "EXT-1": ("Tread extruder", "extruder"),
    "CUSH-EXT": ("Cushion gum extruder", "extruder"),
    "MASTICATOR": ("Rubber masticator", "masticator"),
    "TFH-1": ("Thermic fluid heater", "tfh"),
    "BUFF-2": ("Buffing machine 2", "buffer"),
    "BUFF-3": ("Buffing machine 3", "buffer"),
    "COMP-50": ("50 HP reciprocating air compressor", "compressor"),
    "COMP-40": ("40 HP reciprocating air compressor", "compressor"),
    "COMP-SCREW": ("Screw air compressor", "compressor"),
    "DG-600": ("600 kVA diesel generator", "dg"),
    "DG-380": ("380 kVA diesel generator", "dg"),
    "PUMP-M20": ("M20 utility water pump", "pump"),
    "FIRE-PUMP": ("Fire water pump", "pump"),
    "CONV-1": ("Batch-off cooling conveyor", "conveyor"),
    "MSB-1": ("Main switchboard 1", "electrical"),
    "MSB-2": ("Main switchboard 2", "electrical"),
}

TECHNICIANS = ["Arun", "Bijoy", "Deepa", "Fathima", "Joseph", "Manoj",
               "Nikhil", "Rahul", "Sreeja", "Vinod", "Ajith", "Libin"]
OPERATORS = ["Suresh", "Anil", "Shibu", "Rajesh", "Biju", "Prakash"]
SHIFT_INCHARGES = ["Thomas", "Rekha", "Saji"]


@dataclass
class Fault:
    title: str
    symptom: str                       # may contain {placeholders}
    options: list[tuple[str, str, list[str]]]   # (root cause, action, spares)
    downtime: tuple[float, float]
    values: dict[str, tuple] = field(default_factory=dict)
    checklist: str | None = None       # checklist item this fault makes NOT OK


FAULTS: dict[str, list[Fault]] = {
    "kneader": [
        Fault("dust stop seal leaking compound",
              "Carbon black and compound powder escaping from the rotor end "
              "dust stop on the {side} side; about {kg} kg of material lost per batch.",
              [("Dust stop seal rings worn beyond limit.",
                "Replaced both dust stop seal rings and set the spring pressure.",
                ["Dust stop seal ring set - 2 nos"]),
               ("Lubrication line to the dust stop blocked with hardened compound.",
                "Cleared the lube line, flushed with fresh oil and checked flow at the seal.",
                ["Dust stop lubricating oil - 2 L"])],
              (1.5, 5.0), {"side": ("drive", "non-drive"), "kg": (1, 4)},
              checklist="Dust seal"),
        Fault("ram not coming down fully",
              "Pressure ram stopping about {mm} mm short of the bottom position; "
              "batches showing poor dispersion.",
              [("Air leaking past a worn pneumatic cylinder piston seal.",
                "Replaced the ram cylinder seal kit and tested ram travel at 6 bar.",
                ["Pneumatic cylinder seal kit - 1 set"]),
               ("Ram guide rails dry and sticking.",
                "Cleaned and greased the ram guide rails; ram travel normal.",
                ["EP2 grease - 1 kg"])],
              (1.0, 3.0), {"mm": (40, 120)}),
        Fault("rotor cooling inadequate",
              "Batch dump temperature {temp} °C against a limit of 120 °C.",
              [("Rotary joint on the cooling water line scaled up, restricting flow.",
                "Removed and descaled the rotary joint, replaced its O-rings.",
                ["Rotary joint O-ring kit - 1 set"]),
               ("Cooling water strainer choked.",
                "Cleaned the cooling water strainer; flow restored to normal.",
                [])],
              (1.0, 4.0), {"temp": (128, 141)}, checklist="Cooling water level"),
    ],
    "mill": [
        Fault("roll bearing running hot",
              "Front roll {side} bearing temperature measured at {temp} °C "
              "with an infrared gun (normal below 65 °C).",
              [("Grease starvation; the auto-lubrication pump line was disconnected.",
                "Reconnected the lubrication line, purged old grease and refilled.",
                ["Bearing grease - 1.5 kg"]),
               ("Bearing worn with visible pitting on the outer race.",
                "Replaced the roll neck bearing during an extended stop.",
                ["Spherical roller bearing 22320 - 1 no", "Bearing grease - 1 kg"])],
              (2.0, 8.0), {"side": ("drive side", "operator side"), "temp": (78, 95)}),
        Fault("emergency trip stopping distance too long",
              "During the weekly safety check the rolls travelled {mm} mm after the "
              "trip wire was pulled (limit is one quarter turn).",
              [("Brake shoe linings worn.",
                "Replaced brake shoe linings and re-tested; stopping distance within limit.",
                ["Brake shoe lining - 1 set"]),
               ("Brake drum contaminated with grease.",
                "Cleaned the brake drum and linings with solvent; re-tested OK.",
                [])],
              (1.0, 3.0), {"mm": (180, 320)}),
        Fault("drive coupling knocking",
              "Knocking noise from the motor-gearbox coupling at start-up.",
              [("Rubber spider of the jaw coupling torn.",
                "Replaced the coupling spider and checked alignment with a dial gauge.",
                ["Jaw coupling spider - 1 no"]),
               ("Motor foundation bolts loose.",
                "Re-tightened foundation bolts and re-aligned the coupling.",
                [])],
              (0.5, 2.0)),
    ],
    "extruder": [
        Fault("barrel heating zone not reaching setpoint",
              "Zone {zone} temperature holding at {temp} °C against a setpoint of 90 °C; "
              "tread surface rough.",
              [("Heater band in that zone open-circuited.",
                "Replaced the heater band and verified current draw.",
                ["Ceramic heater band - 1 no"]),
               ("Thermocouple loose in its pocket, reading low.",
                "Re-seated and tightened the thermocouple; temperature control normal.",
                ["J-type thermocouple - 1 no"])],
              (1.0, 3.0), {"zone": (1, 4), "temp": (61, 78)}),
        Fault("tread profile out of tolerance",
              "Tread width varying by up to {mm} mm over a run; die head pressure "
              "fluctuating between {low} and {high} bar.",
              [("Screen pack choked with foreign material.",
                "Changed the screen pack and purged the barrel.",
                ["Screen pack 40/60 mesh - 2 nos"]),
               ("Die plate worn at the land area.",
                "Fitted a reconditioned die plate and re-set the profile.",
                ["Reconditioned die plate - 1 no"])],
              (1.5, 4.0), {"mm": (3, 8), "low": (90, 110), "high": (140, 170)}),
        Fault("feed roller drive gear noisy",
              "Grinding noise from the feed roller drive gear.",
              [("Gear lubrication missed; teeth running dry.",
                "Cleaned the gear, applied open-gear lubricant and added it to the daily checklist.",
                ["Open gear lubricant - 0.5 kg"])],
              (0.5, 1.5), checklist="EX feed roller drive gear lub"),
    ],
    "masticator": [
        Fault("motor tripping on overload",
              "Main motor tripping on overload at {amps} A during mastication.",
              [("Batches being overfed beyond the rated charge.",
                "Re-briefed operators on charge weight and set a batch weight limit.",
                []),
               ("Rotor bearing worn, increasing load.",
                "Replaced the rotor bearing and checked running current.",
                ["Rotor bearing 6316 - 1 no"])],
              (1.0, 4.0), {"amps": (180, 215)}),
    ],
    "tfh": [
        Fault("burner failing to ignite",
              "Thermic fluid heater burner locking out after {n} ignition attempts.",
              [("Ignition electrode gap too wide and carbonised.",
                "Cleaned the electrodes and set the gap to 3 mm.",
                []),
               ("Fuel nozzle partly blocked.",
                "Replaced the fuel nozzle and cleaned the fuel filter.",
                ["Burner fuel nozzle - 1 no"])],
              (1.0, 3.0), {"n": (3, 5)}),
        Fault("circulation pump gland leaking",
              "Thermic fluid dripping from the circulation pump gland, about {lph} L per hour.",
              [("Gland packing worn.",
                "Replaced the gland packing rings and adjusted the gland.",
                ["Graphite gland packing - 1 set"])],
              (1.0, 2.5), {"lph": (1, 3)}),
    ],
    "buffer": [
        Fault("weak dust extraction",
              "Rubber dust settling around the machine; suction at the hood visibly weak.",
              [("Bag filters in the dust collector choked.",
                "Shook down and cleaned the bag filters, replaced {bags} torn bags.",
                ["Dust collector filter bag - {bags} nos"]),
               ("Extraction duct joint opened.",
                "Re-sealed the duct joint with a new gasket and clamps.",
                ["Duct gasket - 1 no"])],
              (1.0, 3.0), {"bags": (2, 6)}),
        Fault("rasp blades worn",
              "Buffed surface texture coarse and uneven.",
              [("Rasp blades worn out.",
                "Replaced the full set of rasp blades on the buffing hub.",
                ["Rasp blade set - 1 set"])],
              (0.5, 1.5)),
    ],
    "compressor": [
        Fault("tripping on high discharge temperature",
              "Compressor tripped; discharge temperature recorded at {temp} °C.",
              [("Intercooler fins choked with dust.",
                "Cleaned the intercooler fins with compressed air and water.",
                []),
               ("Crankcase oil level low.",
                "Topped up compressor oil and checked for leaks.",
                ["Compressor oil - 3 L"])],
              (0.5, 2.0), {"temp": (180, 205)}),
        Fault("not unloading at cut-out pressure",
              "Safety valve popping at {bar} bar; compressor not unloading at 7 bar.",
              [("Unloader valve stuck.",
                "Replaced the unloader valve and re-set the pressure switch.",
                ["Unloader valve - 1 no"])],
              (0.5, 2.0), {"bar": (8, 9)}),
    ],
    "dg": [
        Fault("failed to start during power cut",
              "Generator did not crank during a grid power failure; cranking voltage {v} V.",
              [("Starter battery weak.",
                "Charged the battery bank and replaced one failed battery.",
                ["12 V 150 Ah battery - 1 no"]),
               ("Battery terminals corroded.",
                "Cleaned and greased the battery terminals; DG started normally.",
                [])],
              (0.5, 1.5), {"v": (8, 10)}),
        Fault("low lube oil pressure alarm",
              "Low lube oil pressure alarm at {bar} bar after 20 minutes on load.",
              [("Lube oil filter choked.",
                "Changed the lube oil filter and topped up engine oil.",
                ["Lube oil filter - 1 no", "Engine oil 15W-40 - 5 L"])],
              (1.0, 2.0), {"bar": (1, 2)}, checklist="D tank / oil level"),
    ],
    "pump": [
        Fault("gland leakage",
              "Water leaking continuously from the pump gland.",
              [("Gland packing worn.",
                "Replaced the gland packing and adjusted for a slight drip.",
                ["Gland packing rope - 1 m"]),
               ("Gland nuts loose.",
                "Tightened the gland nuts evenly.",
                [])],
              (0.5, 1.5)),
        Fault("low discharge pressure",
              "Discharge pressure only {bar} bar against the normal 4 bar.",
              [("Foot valve stuck partly closed.",
                "Cleaned the foot valve and re-primed the pump.",
                []),
               ("Impeller worn.",
                "Replaced the impeller and wear ring.",
                ["Pump impeller - 1 no", "Wear ring - 1 no"])],
              (1.0, 4.0), {"bar": (1, 2)}, checklist="Fire water line pressure"),
    ],
    "conveyor": [
        Fault("belt running off-track",
              "Conveyor belt drifting to the {side} side and rubbing the frame.",
              [("Tail pulley out of alignment.",
                "Re-aligned the tail pulley and adjusted the take-up.",
                []),
               ("Build-up of compound on the return idlers.",
                "Cleaned the return idlers and re-tracked the belt.",
                [])],
              (0.5, 2.0), {"side": ("left", "right")}),
        Fault("belt joint opened",
              "Mechanical belt joint opened during production.",
              [("Fastener plates worn through.",
                "Cut and re-joined the belt with new fastener plates.",
                ["Belt fastener kit - 1 set"])],
              (1.0, 2.5)),
    ],
    "electrical": [
        Fault("hot spot on incomer",
              "Thermal scan showed {temp} °C on the R-phase incomer terminal.",
              [("Busbar connection bolts loose.",
                "Shut down the panel, cleaned and re-torqued the busbar bolts.",
                []),
               ("Cable lug damaged by heating.",
                "Replaced the cable lug and re-terminated the cable.",
                ["Copper cable lug 240 sq mm - 2 nos"])],
              (1.0, 3.0), {"temp": (72, 96)}),
    ],
}

SCHEDULED_JOBS: list[tuple[str, str, list[str], float]] = [
    # (machine, title, tasks, hours)
    ("MILL-1", "monthly preventive maintenance",
     ["Greased roll neck bearings", "Checked gearbox oil level",
      "Tested emergency trip wire and brake"], 3.0),
    ("MILL-2", "monthly preventive maintenance",
     ["Greased roll neck bearings", "Checked guard interlocks",
      "Tested emergency trip wire and brake"], 3.0),
    ("KNEADER-1", "monthly preventive maintenance",
     ["Checked dust stop seals", "Cleaned rotor cooling water strainer",
      "Checked ram cylinder for air leaks"], 4.0),
    ("KNEADER-2", "monthly preventive maintenance",
     ["Checked dust stop seals", "Cleaned rotor cooling water strainer",
      "Checked ram cylinder for air leaks"], 4.0),
    ("EXT-1", "screen pack change and barrel inspection",
     ["Changed screen pack", "Checked heater band currents",
      "Checked gearbox oil level"], 2.0),
    ("DG-600", "weekly no-load test run",
     ["Ran DG for 15 minutes on no load", "Checked battery voltage",
      "Checked coolant level"], 0.5),
    ("DG-380", "weekly no-load test run",
     ["Ran DG for 15 minutes on no load", "Checked battery voltage"], 0.5),
    ("FIRE-PUMP", "fortnightly fire pump test",
     ["Ran fire pump for 10 minutes", "Recorded line pressure",
      "Checked jockey pump auto start"], 0.5),
    ("COMP-SCREW", "500-hour service",
     ["Changed air filter element", "Checked oil level", "Drained condensate"], 1.5),
    ("TFH-1", "thermic fluid sample for analysis",
     ["Drew thermic fluid sample and sent it to the lab",
      "Checked expansion tank level"], 1.0),
    ("BUFF-2", "dust collector maintenance",
     ["Shook down bag filters", "Emptied dust bin"], 1.0),
    ("CONV-1", "monthly conveyor check",
     ["Checked belt tracking", "Greased idler bearings"], 1.0),
]

REMARKS = [
    "Machine handed back to production.",
    "Running normally after the job; to be monitored next shift.",
    "Operator informed and machine handed over.",
    "No further abnormality observed.",
    "Area cleaned after the job.",
]

# --------------------------------------------------------------------------
# Data classes for generated records
# --------------------------------------------------------------------------


@dataclass
class WorkOrder:
    day: date
    shift: str
    machine: str
    category: str            # breakdown | scheduled
    title: str
    symptom: str
    cause: str
    action: str
    spares: list[str]
    downtime: float
    reported_by: str
    attended_by: list[str]
    remarks: str
    checklist: str | None = None
    id: str = ""


# --------------------------------------------------------------------------
# Story arcs: multi-document events that test reasoning across documents
# --------------------------------------------------------------------------


def story_work_orders() -> list[WorkOrder]:
    def wo(d, shift, machine, cat, title, symptom, cause, action, spares,
           downtime, rep, att, remarks, checklist=None):
        return WorkOrder(d, shift, machine, cat, title, symptom, cause, action,
                         spares, downtime, rep, att, remarks, checklist)

    return [
        # Arc 1: COMP-40 trips three times in October before the real cause is found
        wo(date(2026, 10, 6), "A", "COMP-40", "breakdown", "tripped on motor overload",
           "Compressor stopped on motor overload. Running current measured at 62 A "
           "after restart against a normal 55 A.",
           "Not identified. No mechanical fault found on inspection.",
           "Reset the overload relay and restarted. Kept the compressor under observation.",
           [], 0.5, "Shibu", ["Vinod"],
           "Repeat trip to be reported immediately."),
        wo(date(2026, 10, 13), "B", "COMP-40", "breakdown",
           "tripped on motor overload (second time)",
           "Compressor tripped again on motor overload, one week after the previous trip.",
           "Suction air filter heavily choked, increasing load on the motor.",
           "Cleaned the suction air filter. Running current came down to 57 A.",
           [], 1.0, "Anil", ["Vinod", "Libin"],
           "Third trip would point to an electrical cause."),
        wo(date(2026, 10, 21), "A", "COMP-40", "breakdown",
           "tripped on motor overload (third time) - root cause found",
           "Third overload trip in October. Motor current normal at 56 A before the trip.",
           "Thermal overload relay faulty: it tripped at 48 A on a bench test although "
           "set to 60 A.",
           "Replaced the thermal overload relay and set it to 60 A. Compressor ran a full "
           "shift without tripping. Issue closed.",
           ["Thermal overload relay 45-65 A - 1 no"], 1.5, "Shibu",
           ["Vinod", "Nikhil"],
           "Recurring COMP-40 trips of 6 Oct and 13 Oct closed with this job."),
        # Arc 2: EXT-1 gearbox oil leak, temporary fix then permanent fix at shutdown
        wo(date(2026, 9, 18), "B", "EXT-1", "breakdown", "gearbox oil leak",
           "Oil dripping from the extruder gearbox output shaft; about 2 L lost per day.",
           "Output shaft oil seal worn.",
           "Placed a drip tray and topped up 2 L of ISO VG 320 gear oil. Seal replacement "
           "planned for the next scheduled shutdown.",
           ["Gear oil ISO VG 320 - 2 L"], 0.5, "Rajesh", ["Joseph"],
           "Daily oil top-up until the seal is replaced."),
        wo(date(2026, 9, 27), "A", "EXT-1", "scheduled",
           "gearbox output shaft seal replaced during 8-hour shutdown",
           "Planned job to fix the gearbox oil leak reported on 18 Sep.",
           "Output shaft oil seal worn, with a groove on the shaft sleeve.",
           "Replaced the output shaft oil seal and the shaft sleeve, refilled 18 L of "
           "ISO VG 320 gear oil. No leak after a 2-hour trial run.",
           ["Oil seal 110x140x13 - 1 no", "Shaft sleeve - 1 no",
            "Gear oil ISO VG 320 - 18 L"], 6.0, "Thomas", ["Joseph", "Arun", "Bijoy"],
           "Drip tray removed. Leak closed."),
        # Arc 3: TFH-1 high stack temperature, then coil soot cleaning
        wo(date(2026, 11, 9), "C", "TFH-1", "breakdown", "high flue gas (stack) temperature",
           "Stack temperature at 340 °C against a normal range of 260-280 °C; heater "
           "taking longer to reach the 240 °C outlet setpoint.",
           "Suspected soot build-up on the heater coil.",
           "Adjusted the burner air-fuel ratio as an interim measure. Coil cleaning "
           "planned for the 15 Nov shutdown.",
           [], 0.5, "Biju", ["Ajith"],
           "Fuel consumption up about 8 percent until coil is cleaned."),
        wo(date(2026, 11, 15), "A", "TFH-1", "scheduled",
           "coil soot cleaning during shutdown",
           "Planned cleaning following high stack temperature reported on 9 Nov.",
           "Heavy soot deposit, about 3 mm thick, on the convection coil.",
           "Opened the heater, cleaned the coil with wire brushes and a soot blower, and "
           "re-tuned the burner. Stack temperature came down to 270 °C.",
           ["Burner gasket set - 1 set"], 7.0, "Thomas", ["Ajith", "Deepa", "Rahul"],
           "Heater back in service. Recommend coil cleaning every 6 months."),
    ]


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------


def _fill(text: str, values: dict[str, object]) -> str:
    return text.format(**values) if values else text


def _pick_values(rng: random.Random, spec: dict[str, tuple]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, choice in spec.items():
        if isinstance(choice[0], str):
            out[key] = rng.choice(choice)
        else:
            out[key] = rng.randint(choice[0], choice[1])
    return out


STORY_MACHINES = {"COMP-40", "EXT-1", "TFH-1"}


def random_breakdown(rng: random.Random, day: date, busy: set[str]) -> WorkOrder:
    # Keep story-arc machines out of random breakdowns so their history stays
    # clean, and give a machine at most one random breakdown per day.
    machine = rng.choice([m for m in MACHINES if m not in STORY_MACHINES | busy])
    busy.add(machine)
    fault = rng.choice(FAULTS[MACHINES[machine][1]])
    values = _pick_values(rng, fault.values)
    cause, action, spares = rng.choice(fault.options)
    lo, hi = fault.downtime
    return WorkOrder(
        day=day,
        shift=rng.choice("ABC"),
        machine=machine,
        category="breakdown",
        title=fault.title,
        symptom=_fill(fault.symptom, values),
        cause=_fill(cause, values),
        action=_fill(action, values),
        spares=[_fill(s, values) for s in spares],
        downtime=round(rng.uniform(lo, hi) * 2) / 2,   # nearest half hour
        reported_by=rng.choice(OPERATORS),
        attended_by=sorted(rng.sample(TECHNICIANS, rng.randint(1, 2))),
        remarks=rng.choice(REMARKS),
        checklist=fault.checklist,
    )


def scheduled_job(rng: random.Random, day: date, job) -> WorkOrder:
    machine, title, tasks, hours = job
    return WorkOrder(
        day=day,
        shift="A",
        machine=machine,
        category="scheduled",
        title=title,
        symptom="Planned preventive maintenance as per schedule.",
        cause="Not applicable (planned job).",
        action="; ".join(tasks) + ".",
        spares=[],
        downtime=hours,
        reported_by=rng.choice(SHIFT_INCHARGES),
        attended_by=sorted(rng.sample(TECHNICIANS, 2)),
        remarks="All points found satisfactory.",
    )


def generate_work_orders(rng: random.Random) -> list[WorkOrder]:
    orders = story_work_orders()
    story_days = {(w.day, w.machine) for w in orders}
    day = START
    week = 0
    while day <= END:
        # Random breakdowns: 0-2 per day, about 1.15 on average.
        busy: set[str] = set()
        for _ in range(rng.choices([0, 1, 2], weights=[20, 45, 35])[0]):
            orders.append(random_breakdown(rng, day, busy))
        # Sundays: rotate through the scheduled jobs, two per week.
        if day.weekday() == 6:
            for i in range(2):
                job = SCHEDULED_JOBS[(week * 2 + i) % len(SCHEDULED_JOBS)]
                if (day, job[0]) not in story_days:
                    orders.append(scheduled_job(rng, day, job))
            week += 1
        day += timedelta(days=1)

    orders.sort(key=lambda w: (w.day, w.shift, w.machine))
    for i, w in enumerate(orders, start=1):
        w.id = f"WO-{i:04d}"
    return orders


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


def fmt_day(d: date) -> str:
    return f"{d.day} {d.strftime('%b %Y')}"


def render_work_order(w: WorkOrder) -> str:
    desc = MACHINES[w.machine][0]
    spares = "\n".join(f"- {s}" for s in w.spares) or "- None"
    return f"""---
id: {w.id}
type: work_order
date: {w.day.isoformat()}
shift: {w.shift}
machine_id: {w.machine}
machine: {desc}
category: {w.category}
downtime_hours: {w.downtime}
---

# {w.id}: {desc} ({w.machine}) - {w.title}

- **Date:** {fmt_day(w.day)}, shift {w.shift}
- **Category:** {w.category.capitalize()}
- **Reported by:** {w.reported_by}
- **Attended by:** {", ".join(w.attended_by)}

## Symptom
{w.symptom}

## Root cause
{w.cause}

## Action taken
{w.action}

## Spares consumed
{spares}

## Downtime
{w.downtime} hours

## Remarks
{w.remarks}
"""


@dataclass
class Meters:
    kwh: int = 1_204_350
    kvah: int = 1_241_870
    diesel: int = 620          # litres in the day tank
    dg600_hours: float = 5612.0
    dg380_hours: float = 1471.5


CHECKLIST = ["Dust seal", "Process oil level", "EX feed roller drive gear lub",
             "Fire water line pressure", "D tank / oil level", "Cooling water level"]

DG_LITRES_PER_HOUR = 58     # DG-600 at typical plant load


def render_daily_log(rng: random.Random, day: date, orders: list[WorkOrder],
                     m: Meters) -> str:
    sunday = day.weekday() == 6
    kwh_inc = rng.randint(700, 1100) if sunday else rng.randint(2900, 3600)
    pf = round(rng.uniform(0.955, 0.995), 3)
    kvah_inc = round(kwh_inc / pf)
    open_kwh, open_kvah = m.kwh, m.kvah
    m.kwh += kwh_inc
    m.kvah += kvah_inc
    max_demand = rng.randint(150, 220) if sunday else rng.randint(380, 465)

    # Grid outages on roughly 1 day in 8; DG-600 covers them. A work order
    # about a generator failing to start implies a power cut that day.
    dg_failed = any(o.title == "failed to start during power cut" for o in orders)
    outage = rng.random() < 0.125 or dg_failed
    dg_hours = round(rng.uniform(0.5, 3.0) * 2) / 2 if outage else 0.0
    consumption = round(dg_hours * DG_LITRES_PER_HOUR)
    diesel_open = m.diesel
    fill = 0
    if diesel_open - consumption < 300:
        fill = 990 - diesel_open      # refill the day tank to capacity
    m.diesel = diesel_open + fill - consumption
    dg_start = m.dg600_hours
    m.dg600_hours = round(m.dg600_hours + dg_hours, 1)
    weekly_test = any(o.machine == "DG-380" and o.category == "scheduled" for o in orders)
    if weekly_test:
        m.dg380_hours = round(m.dg380_hours + 0.3, 1)

    not_ok = {o.checklist for o in orders if o.checklist}
    checklist = "\n".join(
        f"| {item} | {'NOT OK' if item in not_ok else 'OK'} |" for item in CHECKLIST)

    compressors = ["COMP-50", "COMP-SCREW"] if sunday else ["COMP-50", "COMP-40", "COMP-SCREW"]
    down = {o.machine for o in orders if o.machine.startswith("COMP")}
    comp_line = ", ".join(c + (" (stopped for repair)" if c in down else "") for c in compressors)

    if orders:
        works = "\n".join(
            f"- **{o.machine}** ({MACHINES[o.machine][0]}), shift {o.shift}: "
            f"{o.title}. {o.action} Downtime {o.downtime} h. See {o.id}."
            for o in orders)
    else:
        works = "- No breakdowns reported. Routine rounds completed."
    spares = sorted({s for o in orders for s in o.spares})
    spares_md = "\n".join(f"- {s}" for s in spares) or "- Nil"
    present = sorted(rng.sample(TECHNICIANS, rng.randint(4, 6)))
    on_leave = sorted(rng.sample([t for t in TECHNICIANS if t not in present], 1))
    shutdown = "Yes, 8-hour scheduled shutdown" if (
        sunday and any(o.downtime >= 6 for o in orders)) else "No"

    dg_line = (f"Grid power failure; DG-600 ran {dg_hours} h "
               f"(hour meter {dg_start} to {m.dg600_hours})."
               if outage else f"Not run (hour meter {m.dg600_hours}).")

    return f"""---
id: LOG-{day.isoformat()}
type: daily_log
date: {day.isoformat()}
---

# Daily maintenance and utility log - {fmt_day(day)} ({day.strftime('%A')})

Plant: {PLANT}
Shift in-charge: {rng.choice(SHIFT_INCHARGES)}
Scheduled shutdown: {shutdown}

## Grid power (utility meter)
| Reading | Opening | Closing | Consumed |
|---|---|---|---|
| kWh | {open_kwh} | {m.kwh} | {kwh_inc} |
| kVAh | {open_kvah} | {m.kvah} | {kvah_inc} |

Power factor: {pf}. Maximum demand: {max_demand} kVA.
Main switchboard voltage: MSB-1 {rng.randint(398, 425)} V, MSB-2 {rng.randint(398, 425)} V, MSB-3 {rng.randint(398, 425)} V.

## Diesel (day tank, litres)
| Opening | Filled | Consumed | Closing |
|---|---|---|---|
| {diesel_open} | {fill} | {consumption} | {m.diesel} |

## Generators
- DG-600: {dg_line}
- DG-380: {"Weekly no-load test run." if weekly_test else "Standby, not run."} Hour meter {m.dg380_hours}.

## Compressors in operation
{comp_line}

## Utilities
- Thermic fluid heater outlet temperature: {rng.randint(236, 244)} °C
- Process oil consumption: {0 if sunday else rng.randint(38, 66)} kg
- Fire water line pressure: {round(rng.uniform(6.5, 7.5), 1)} bar

## Daily checklist
| Item | Status |
|---|---|
{checklist}

## Works details
{works}

## Spares consumed
{spares_md}

## Technicians
Present: {", ".join(present)}. On leave: {", ".join(on_leave)}.
"""


def generate(out: Path, seed: int) -> tuple[int, int]:
    rng = random.Random(seed)
    orders = generate_work_orders(rng)

    for sub in ("daily_logs", "work_orders"):
        target = out / sub
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)

    for w in orders:
        (out / "work_orders" / f"{w.id}.md").write_text(render_work_order(w), encoding="utf-8")

    by_day: dict[date, list[WorkOrder]] = {}
    for w in orders:
        by_day.setdefault(w.day, []).append(w)

    meters = Meters()
    day, n_logs = START, 0
    while day <= END:
        text = render_daily_log(rng, day, by_day.get(day, []), meters)
        (out / "daily_logs" / f"LOG-{day.isoformat()}.md").write_text(text, encoding="utf-8")
        day += timedelta(days=1)
        n_logs += 1
    return n_logs, len(orders)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parent.parent / "data" / "sample_docs")
    args = parser.parse_args()
    n_logs, n_orders = generate(args.out, args.seed)
    print(f"Wrote {n_logs} daily logs and {n_orders} work orders to {args.out}")


if __name__ == "__main__":
    main()
