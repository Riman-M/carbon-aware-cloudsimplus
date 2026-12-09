# ===================================================================
#  Paper C, RQ4: consolidation as the condition for migration payback,
#  TRAINING split. Run from the project root:   .\run_rq4_c.ps1
#
#  Needs data\replay-train (step 1 of run_replay_c.ps1) and the CloudSim
#  replay results in results\paper-c\replay-train.
#
#  1. mvn test: hand-checked cases (ReplayMeterTest, HostSimTest).
#  2. The host simulator with consolidation off reproduces the 65 CloudSim
#     replays; scripts\check_hostsim.py applies the pass mark set in the
#     design note and stops the script if it is not met.
#  3. scripts\make_rq4_runs.py lists the 86 consolidation runs.
#  4. The host simulator runs them (consolidation on).
#  5. scripts\analyze_rq4.py writes the RQ4 tables.
#
#  Stops at the first error. Refuses to start if an output exists.
# ===================================================================
$ErrorActionPreference = "Stop"
$Seg  = "data\replay-train"
$Rep  = "results\paper-c\replay-train"
$Out  = "results\paper-c\rq4-train"

function Check($step) { if ($LASTEXITCODE -ne 0) { throw "FAILED at: $step" } }

foreach ($f in @("$Seg\arms.csv", "$Rep\replay.csv", "scripts\check_hostsim.py", "scripts\make_rq4_runs.py",
                 "scripts\analyze_rq4.py")) {
    if (-not (Test-Path $f)) { throw "$f is missing" }
}
if (Test-Path $Out) { throw "$Out already exists; remove it first" }
if (Test-Path "$Seg\rq4-runs.csv") { throw "$Seg\rq4-runs.csv already exists; remove it first" }
$parts = @(Get-ChildItem "$Rep\parts\part-*.csv" | ForEach-Object { $_.FullName })
$replayFiles = @("$Rep\replay.csv") + $parts

Write-Host "`n############ 1 of 5: hand-checked cases ############"
mvn -q test "-Dtest=ReplayMeterTest,HostSimTest"
Check "mvn test"

New-Item -ItemType Directory -Path $Out | Out-Null

Write-Host "`n############ 2 of 5: host simulator against CloudSim ############"
mvn -q compile exec:java "-Dexec.mainClass=org.carbonaware.hostsim.HostSimRunner" `
    "-Dexec.args=validate $Seg $Out\hostsim-validate.csv"
Check "HostSimRunner validate"
python scripts\check_hostsim.py --segments $Seg --hostsim "$Out\hostsim-validate.csv" --replay $replayFiles
Check "check_hostsim.py (the simulator does not reproduce CloudSim; stop here)"

Write-Host "`n############ 3 of 5: run list ############"
python scripts\make_rq4_runs.py --segments $Seg
Check "make_rq4_runs.py"
Copy-Item "$Seg\rq4-runs.csv" "$Out\rq4-runs.csv"

Write-Host "`n############ 4 of 5: consolidation runs ############"
mvn -q exec:java "-Dexec.mainClass=org.carbonaware.hostsim.HostSimRunner" "-Dexec.args=rq4 $Seg $Out\rq4.csv"
Check "HostSimRunner rq4"

Write-Host "`n############ 5 of 5: RQ4 tables ############"
python scripts\analyze_rq4.py --segments $Seg --off "$Out\hostsim-validate.csv" --rq4 "$Out\rq4.csv"
Check "analyze_rq4.py"

Write-Host "`nDone. Results are in $Out."
