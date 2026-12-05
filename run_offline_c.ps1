# ===================================================================
#  Paper C, offline stage on the training split. Run from the project
#  root in the VS Code terminal:   .\run_offline_c.ps1   (1.5 to 2 hours)
#
#  Runs scripts\payback_offline.py for both seasonal windows and two
#  region sets: the base paper's four US sites and the seven US regions
#  of CarbonCast. Each combination runs on the Azure 2019 trace and on
#  the Huawei-East-1 trace at three assumed CPU levels, 16 runs in all.
#
#  Training split only (VMs created before day 14). The evaluation split
#  stays unopened until the full run.
#
#  Results go to results\paper-c\offline-train-main. Every file name carries the workload,
#  the regions, the carbon basis, the window start and the split, so no
#  run overwrites another.
# ===================================================================
$ErrorActionPreference = "Stop"
$Out        = "results\paper-c\offline-train-main"
$Script     = "scripts\payback_offline.py"
$CC         = "data\carboncast"
$Azure      = "data\AzureVMTraces\vmtable_with_header.csv"
$Huawei     = "data\huawei\Huawei-East-1.csv"
$Windows    = @("2021-01-04T00:00", "2021-07-05T00:00")
$RegionSets = @("PJM,CISO,ERCO,BPAT", "BPAT,CISO,ERCO,FPL,ISNE,NYISO,PJM")
$CpuLevels  = @(10, 50, 100)

function Check($step) { if ($LASTEXITCODE -ne 0) { throw "FAILED at: $step" } }

foreach ($f in @($Script, $Azure, $Huawei)) {
    if (-not (Test-Path $f)) { throw "$f is missing" }
}
New-Item -ItemType Directory -Force -Path $Out | Out-Null

$n = 0
foreach ($w in $Windows) {
    foreach ($r in $RegionSets) {
        $n++
        $step = "azure, regions $r, window $w"
        Write-Host "`n############ run $n of 16: $step ############"
        python $Script --vmtable $Azure --has-header --carboncast-dir $CC `
            --regions $r --ci-start $w --split train --out $Out
        Check $step

        foreach ($cpu in $CpuLevels) {
            $n++
            $step = "huawei at $cpu % CPU, regions $r, window $w"
            Write-Host "`n############ run $n of 16: $step ############"
            python $Script --vm-format huawei --assumed-cpu $cpu --vmtable $Huawei `
                --carboncast-dir $CC --regions $r --ci-start $w --split train --out $Out
            Check $step
        }
    }
}
Write-Host "`nAll 16 offline runs finished. Results are in $Out."
