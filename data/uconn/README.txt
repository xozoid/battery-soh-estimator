**********************************************************************
UConn-ISU-ILCC LFP/Gr Battery Aging Dataset (c) 2025 by Nowacki et al. 
**********************************************************************

TABLE OF CONTENTS
— OVERVIEW OF CELL TESTING
— CONTENTS OF ZIP FILE(S)
— IMPLEMENTATION DETAILS
— CITATION
— LICENSE AGREEMENT


**********************************************************************
OVERVIEW OF CELL TESTING:

This dataset contains battery aging data from 64 lithium-iron-phosphate/graphite (LFP/Gr) cells. The LithiumWerks 18650 power cells (APR18650M1B) have a nominal capacity of 1.2 Ah and are aged until 80% state of health (SOH), approximately 0.96 Ah.

Aging consists of constant-current constant-voltage (CC-CV) cycling with a reference performance test (RPT) carried out every 3.5 days (~100 cycles). The RPT contains a sequence of CC pulses aimed at measuring the internal resistance at different states of charge (SOC). It also performs a low C-rate CC-CV charge and discharge cycle to measure the cell’s current capacity. 

Eleven cycling groups were formed (6 cells in groups 1 through 10 and 4 cells in group 11), each with unique aging conditions. The groups vary in their depth of discharge (DOD), charging C-rate, and discharging C-rate. The set of cycling parameters is provided in the “CyclingParameter.csv” file. Group aging trajectories are shown in [Fig 1, Nowacki et al.] with end-of-life (EOL) distributions ranging from 2400 to 9000 cycles. 


**********************************************************************
CONTENTS OF ZIP FILE(S):

This dataset contains 7 files:
1. 'README.txt' - this file
2. 'rpt_data.zip' — a folder containing all RPT data
3. 'cycling_data_part1.zip' - first half of the cycling data
4. 'cycling_data_part2.zip' - second half of the cycling data
5. 'cycling_parameters.csv' — aging details for each cycling group
6. 'CITATION.bib' - BibTex citation details
7. 'LICENSE.txt' - terms of use license agreement

* Note: due to file size limitations during upload, cycling data needed to be partitioned into two separate zip files. To use the preprocessing code discussed under the "IMPLEMENTATION DETAILS" section, please move all cycling data csv files under a single folder called "cycling_data".

The ‘rpt_data’ and ‘cycling_data’ folders contain files with the following naming pattern: ‘rpt_cell_XX_partYY.csv’
1. XX refers to the cell number (02 to 65)
2. YY refers to the partition number. Data belonging to each cell is partitioned into ~100MB CSV files. Cells may have a varying number of partitions depending on their aging duration.

Each CSV file under ‘cycling_data’ contains the following column headers:
1. Week Number — The week number at the start of each protocol
2. Life — Indicates first or second life aging. Note that this published version contains only 1st life data.
3. Date (yyyy.mm.dd hh.mm.ss) — a timestamp in the specified format
4. Cycle Number — the cycle number relative to each protocol
5. State — the state of cell (CCCV Chg, CCCV DChg, etc)
6. Time (s) — time since the start of each protocol (in seconds) 
7. Voltage (V) — the cell’s terminal voltage
8. Current (A) — the cell’s charge or discharge current (negative during discharge)
9. Capacity (Ah) — the cell’s cumulative capacity (starts at 0 for each protocol)

The CSV files under ‘rpt_data’ contain the same columns header in ‘cycling_data’ in addition to the following:
10. Step Number — the RPT protocol step number
11. Segment Key — ‘ref_chg’, ‘ref_dchg’, ‘slowpulse’, ‘fastpulse’* 
12. Pulse Type — ‘chg’ or ‘dchg’ to indicate the pulse type
13. Pulse SOC — the SOC at which the specified pulse is applied**
14. Num Cycles — the number of cycles performed during cycling since the last RPT***

* This column is used to denote specific regions of the RPT protocol (e.g., the full charge and discharge reference cycles or the applied pulses).
** Note that the intended SOC drifts away from the actual SOC as the cell ages. This SOC drift issue is discussed in Nowacki et al.  
*** Num Cycles is non-cumulative over Week Number


**********************************************************************
IMPLEMENTATION DETAILS:

Python scripts for loading and pre-processing this data are provided on GitHub at:
https://github.com/REIL-UConn/rapid-soh-estimation-from-short-pulses


**********************************************************************
CITATION:

If you make use of this data, please cite it as:
@article{nowacki2025rapid, 
title = {Rapid estimation of lithium-ion battery capacity and resistances from short duration current pulses},
journal = {Journal of Power Sources},
volume = {628},
pages = {235813},
year = {2025},
issn = {0378-7753},
doi = {https://doi.org/10.1016/j.jpowsour.2024.235813},
author = {Benjamin Nowacki and Jayanth Ramamurthy and Adam Thelen and Chad Tischer and Cary L. Pint and Chao Hu} }


Thank you for your interest in our work.
Benjamin Nowacki
2025


**********************************************************************
LICENSE AGREEMENT

The UConn-ISU-ILCC LFP/Gr Battery Aging Dataset is licensed under a
Creative Commons Attribution 4.0 International License.

You should have received a copy of the license along with this
work. If not, see <https://creativecommons.org/licenses/by/4.0/>.




