# ===================================================================
#  Paper C, simulator stage: CloudSim replay of the capacity planner,
#  TRAINING split. Run from the project root:   .\run_replay_c.ps1
#
#  1. scripts\make_segments.py runs the capacity planner on the fixed
#     cells of the design note (Azure, PJM CISO ERCO BPAT, January,
#     seed 1, 50,000 VMs) and writes the replay inputs to
#     data\replay-train (not committed; rebuilt exactly by this step).
#  2. mvn test runs the hand-checked case (ReplayMeterTest).
#  3. ReplayRunner replays the run with no migration and the 64 policy
#     runs in CloudSim Plus and writes results\paper-c\replay-train\replay.csv.
#  4. scripts\compare_replay.py sets host-level net savings against the
#     planner and checks that the policy order is the same.
#
#  Stops at the first error. Refuses to start if an output exists.
# ===================================================================
$ErrorActionPreference = "Stop"
$Azure = "data\AzureVMTraces\vmtable_with_header.csv"
$CC    = "data\carboncast"
$Seg   = "data\replay-train"
$Out   = "results\paper-c\replay-train"

function Check($step) { if ($LASTEXITCODE -ne 0) { throw "FAILED at: $step" } }

foreach ($f in @("scripts\make_segments.py", "scripts\capacity_planner.py", "scripts\compare_replay.py", $Azure)) {
    if (-not (Test-Path $f)) { throw "$f is missing" }
}
foreach ($d in @($Seg, $Out)) {
    if (Test-Path $d) { throw "$d already exists; remove it first" }
}

Write-Host "`n############ 1 of 4: replay inputs ############"
python scripts\make_segments.py --vmtable $Azure --has-header --carboncast-dir $CC `
    --regions PJM,CISO,ERCO,BPAT --ci-start 2021-01-04T00:00 --sample-size 50000 --seed 1 --out $Seg
Check "make_segments.py"

Write-Host "`n############ 2 of 4: hand-checked case ############"
mvn -q test "-Dtest=ReplayMeterTest"
Check "ReplayMeterTest"

Write-Host "`n############ 3 of 4: CloudSim replay (65 runs) ############"
New-Item -ItemType Directory -Force -Path $Out | Out-Null
mvn -q compile exec:java "-Dexec.mainClass=org.carbonaware.replay.ReplayRunner" `
    "-Dexec.args=$Seg $Out\replay.csv"
Check "ReplayRunner"

Write-Host "`n############ 4 of 4: comparison with the planner ############"
python scripts\compare_replay.py --segments $Seg --replay "$Out\replay.csv"
Check "compare_replay.py"

Write-Host "`nDone. Results are in $Out (replay.csv, replay-compare.csv, replay-compare-order.csv)."
