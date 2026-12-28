---
id: MAN-COMP
type: manual
machine_id: COMP-50, COMP-40, COMP-SCREW
machine: Air compressors
---

# MAN-COMP: Air compressor maintenance guide (COMP-50, COMP-40, COMP-SCREW)

Fictional manual written for the Riverbend Rubber Works demo dataset.

## The compressors
- COMP-50: 50 HP two-stage reciprocating compressor, 7 bar cut-out
- COMP-40: 40 HP two-stage reciprocating compressor, 7 bar cut-out,
  motor full-load current 58 A, overload relay setting 60 A
- COMP-SCREW: oil-flooded screw compressor, the base-load machine that runs
  on Sundays and holidays

The plant air header must stay between 6 and 7 bar. Pneumatic rams on the
kneaders need at least 5.5 bar to close fully.

## Routine checks
| Interval | Task |
|---|---|
| Every shift | Drain condensate from the receiver and intercooler |
| Daily | Check crankcase oil level on reciprocating compressors |
| Weekly | Clean suction air filters (more often in dusty seasons) |
| 500 hours (screw) | Replace air filter element, check oil level |
| 2,000 hours (screw) | Replace oil, oil filter and oil separator element |
| Yearly | Test safety valves; they must lift at 8 bar |

## Troubleshooting
**Motor overload trip.** First check the suction filter: a choked filter
raises motor current. If current is normal (below 58 A on COMP-40) and the
compressor still trips, bench-test the thermal overload relay; relays drift
and can trip below their setting.

**High discharge temperature trip (above 180 °C).** Clean intercooler fins
and check crankcase oil level.

**Not unloading at 7 bar / safety valve lifting.** The unloader valve is
usually stuck. Replace it and re-set the pressure switch.

**Water in the air lines.** Auto-drain valve stuck; clean or replace it.

## Oil
Reciprocating compressors use ISO VG 100 compressor oil. The screw
compressor uses its own synthetic screw oil; never mix the two.
