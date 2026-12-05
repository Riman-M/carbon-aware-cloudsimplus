# ===================================================================
#  Paper C, offline stage, third region set. Run from the project root
#  in the VS Code terminal:   .\run_offline_c_nobpat.ps1   (about 1 hour)
#
#  In both seasonal windows BPAT is the cleanest region in every hour of
#  both region sets used by run_offline_c.ps1, so every proposed move
#  goes to BPAT. This script adds the six CarbonCast US regions without
#  BPAT, where the cleanest region changes from hour to hour (NYISO,
#  CISO, ERCO) and the gap to the cleanest region is smaller. Added on
#  4 Dec 2026 after the training-split runs; the evaluation split stays
#  unopened.
#
#  Same runs as run_offline_c.ps1 for this region set: Azure, and
#  Huawei-East-1 at 10, 50 and 100 % assumed CPU, for both windows.
#  8 runs, training split only. Results go to results\paper-c\offline-train-nobpat.
# ===================================================================
$ErrorActionPreference = "Stop"
$Out     = "results\paper-c\offline-train-nobpat"
$Script  = "scripts\payback_offline.py"
$CC      = "data\carboncast"
$Azure   = "data\AzureVMTraces\vmtable_with_header.csv"
$Huawei  = "data\huawei\Huawei-East-1.csv"
$Windows = @("2021-01-04T00:00", "2021-07-05T00:00")
$Regions = "CISO,ERCO,FPL,ISNE,NYISO,PJM"
$CpuLevels = @(10, 50, 100)

function Check($step) { if ($LASTEXITCODE -ne 0) { throw "FAILED at: $step" } }

foreach ($f in @($Script, $Azure, $Huawei)) {
    if (-not (Test-Path $f)) { throw "$f is missing" }
}
New-Item -ItemType Directory -Force -Path $Out | Out-Null

$n = 0
foreach ($w in $Windows) {
    $n++
    $step = "azure, regions $Regions, window $w"
    Write-Host "`n############ run $n of 8: $step ############"
    python $Script --vmtable $Azure --has-header --carboncast-dir $CC `
        --regions $Regions --ci-start $w --split train --out $Out
    Check $step

    foreach ($cpu in $CpuLevels) {
        $n++
        $step = "huawei at $cpu % CPU, regions $Regions, window $w"
        Write-Host "`n############ run $n of 8: $step ############"
        python $Script --vm-format huawei --assumed-cpu $cpu --vmtable $Huawei `
            --carboncast-dir $CC --regions $Regions --ci-start $w --split train --out $Out
        Check $step
    }
}
Write-Host "`nAll 8 runs finished. Results are in $Out."
