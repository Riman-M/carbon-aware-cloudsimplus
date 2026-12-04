# Paper C branch log

Branch: `paper-c-migration`
Base: tag `paper-a-fgcs-r1` (commit `c1c970c`), the code state submitted to FGCS with the Paper A revision on 4 Dec 2026.

## Why this base

- It is the newest frozen state of the shared simulator. A tag does not move, so a second revision of Paper A cannot change Paper C's starting point.
- It carries the corrected reservoir sampler (commit `1f3e7ae`). The tags `paper-a-fgcs-submission` and `GCAVmScheduling-v1.0` still draw the replacement index over the reservoir size, so their samples come from the last few thousand eligible rows of the Azure file and overlap heavily between seeds.
- It carries the fleet-sizing lesson from commit `08d977d`, the `-Dpower.model` switch in `SpecPower`, and the Huawei-East-1 loader, a second workload trace without a criticality label.
- `paper-b-forecast` and `GCAVmScheduling-v1.0` add the forecast and ground-truth split and Paper B's planner and ledger changes, which Paper C does not use.
- Paper C shares code and data with Papers A and B but does not depend on their findings.

## Rule for shared code

A later fix that touches code Paper C also uses (for example `CarbonMeter`, `SpecPower`, `Simulator`, the Azure loader or the CarbonCast loader) is cherry-picked into this branch on purpose, one commit at a time, and recorded below. Nothing is merged from `main` or `paper-b-forecast` wholesale.

## Shared fixes brought in

| Date | Source commit | Source branch | Files touched | Reason | Effect on Paper C results |
| --- | --- | --- | --- | --- | --- |
