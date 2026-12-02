# ===================================================================
#  Diagnose the one row that failed the schedule-fidelity check for a
#  reason other than saturation: Huawei seed 4, WaitAwhile from NYISO,
#  350 slots, 48 h margin (results\huawei\us_home_seed4.csv). One VM was
#  planned to finish at 216 h and had not finished when the window closed
#  at 768 h, with no deadline violation and no late VM.
#
#  Reruns that cell, with all seven origins, and prints for every
#  unfinished cloudlet when its VM was placed, on which host, how many
#  creation attempts failed, the cloudlet status and how much of it ran.
#  Run from the project root:   .\run_diag_unfinished.ps1   (a few minutes)
# ===================================================================
$ErrorActionPreference = "Stop"
$CC     = "data\carboncast"
$Huawei = "data\huawei\Huawei-East-1.csv"
$Dir    = "data\diag-huawei-seed4"
$Out    = "results\diag"

function Check($step) { if ($LASTEXITCODE -ne 0) { throw "FAILED at: $step" } }

if (-not (Test-Path $Huawei)) { throw "$Huawei is missing" }
New-Item -ItemType Directory -Force -Path $Out | Out-Null

python scripts\prep_traces.py --mode real --carbon-src $CC --region-set us --out $Dir `
    --vm-src $Huawei --vm-format huawei --min-duration-h 2 --hours 720 `
    --requests 2000 --deadline-margin 48 --seed 4
Check "prep_traces.py huawei seed 4"

# The workload must be the one the Huawei arm ran on.
$a = (Get-FileHash "$Dir\vm_requests.csv").Hash
$b = (Get-FileHash "results\huawei\vm-requests-seed4.csv").Hash
if ($a -ne $b) { throw "regenerated seed 4 workload differs from results\huawei\vm-requests-seed4.csv" }

mvn -q compile
Check "mvn compile"
mvn -q exec:java "-Dsweep.regionSets=us" "-Dsweep.caps=350" "-Dsweep.margins=48" `
    "-Dsweep.homeRegion=all" "-Dsweep.policies=time" "-Dsweep.fleetTotal=350" "-Dsim.diag=true" `
    "-Dexec.args=$Dir $Out/huawei-seed4-home-350-48.csv" | Tee-Object -FilePath "$Out\diag-output.txt"
Check "diagnostic run"

# The rerun must reproduce the published row before its diagnosis means anything.
python scripts\check_diag.py results\huawei\us_home_seed4.csv "$Out\huawei-seed4-home-350-48.csv"
Check "reproduction check"
Write-Host "`nSend results\diag\diag-output.txt"
