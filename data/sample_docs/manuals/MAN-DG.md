---
id: MAN-DG
type: manual
machine_id: DG-600, DG-380
machine: Diesel generators
---

# MAN-DG: Diesel generator sets (DG-600 and DG-380)

Fictional manual written for the Riverbend Rubber Works demo dataset.

## Roles
- DG-600 (600 kVA) is the main backup set. It starts automatically within
  15 seconds of a grid failure and carries the full plant load.
- DG-380 (380 kVA) is a standby set for essential loads (thermic fluid
  heater, lighting, fire pump panel) if DG-600 is unavailable.

## Fuel
- Day tank capacity: 990 litres. Refill when the level falls below 300 litres.
- DG-600 uses about 58 litres per hour at typical plant load.
- Record opening, filled, consumed and closing litres in the daily log.

## Weekly no-load test
Run each set for 15 minutes on no load every week. Check battery voltage
(must be above 12.4 V per battery at rest), coolant level and for leaks.

## Service intervals
| Interval | Task |
|---|---|
| 250 hours or 6 months | Change engine oil (15W-40) and lube oil filter |
| 500 hours | Replace fuel filters and air filter element |
| 1,000 hours | Check valve clearances, clean radiator core |
| Yearly | Load bank test at 75 percent load for 2 hours |

## Troubleshooting
| Symptom | Likely cause | Action |
|---|---|---|
| Does not crank | Weak battery or corroded terminals | Charge or replace battery, clean terminals |
| Low lube oil pressure alarm (below 2 bar) | Choked oil filter or low oil | Change filter, top up oil |
| High coolant temperature | Radiator choked or fan belt slipping | Clean radiator, tension belt |
| Black smoke | Air filter choked or overload | Replace filter, check load |
