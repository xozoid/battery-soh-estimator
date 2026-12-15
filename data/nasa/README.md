# NASA battery aging data

These folders contain lithium-ion cell tests with charge, discharge, and
impedance measurements. The folders differ in temperature, discharge profile,
voltage cutoff, and when testing stopped. See each folder's README files for
cell-specific conditions and field definitions.

| Folder | Cells | Test conditions |
| --- | --- | --- |
| `1. BatteryAgingARC-FY08Q4` | 5, 6, 7, 18 | Room temperature; 2 A discharge with cell-specific cutoffs; tested to 30% capacity fade. |
| `2. BatteryAgingARC_25_26_27_28_P1` | 25-28 | 24 °C; pulsed 4 A discharge with cell-specific cutoffs; part 1 of this group. |
| `3. BatteryAgingARC_25-44` | 25-34, 36, 38-44 | Multiple groups: pulsed discharge at 24 °C, constant-current tests at 24 or 43 °C, mixed temperatures at 24 and 44 °C, and low-temperature tests at 4 °C. The cutoffs and stopping criteria vary by group. |
| `4. BatteryAgingARC_45_46_47_48` | 45-48 | 4 °C; 1 A discharge with cell-specific cutoffs; tested to 30% capacity fade. |
| `5. BatteryAgingARC_49_50_51_52` | 49-52 | 4 °C; 2 A discharge with cell-specific cutoffs; testing ended when the experiment software crashed. |
| `6. BatteryAgingARC_53_54_55_56` | 53-56 | 4 °C; 2 A discharge with cell-specific cutoffs; tested to 30% capacity fade. |

Cells 25-28 appear in both folders 2 and 3. Treat their files as separate
source records until their overlap has been checked. NASA notes unusually low
capacity in some low-temperature runs, and unusually low voltage in some
folder 5 runs; the causes were not fully analyzed.
