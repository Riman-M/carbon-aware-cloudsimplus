# ===================================================================
#  Paper C, placement baseline on the TRAINING split. Run from the
#  project root:   .\run_placement_c.ps1
#
#  Runs scripts\placement_planner.py on the same 24 combinations as the
#  capacity stage (two windows, three region sets, Azure and Huawei at
#  three CPU levels), 50,000 sampled VMs, 5 seeds, headroom 0.25, 0.5,
#  1.0 and unlimited, ten arms per cell. Every run checks that random
#  placement at unlimited headroom reproduces the frozen capacity runs
#  (check 1) and stops if it does not; checks 2 to 4 run inside.
#
#  Results go to results\paper-c\placement-train-main and
#  placement-train-nobpat. About 3 to 4 hours.
# ===================================================================
$ErrorActionPreference = "Stop"
$Script  = "scripts\placement_planner.py"
$CC      = "data\carboncast"
$Azure   = "data\AzureVMTraces\vmtable_with_header.csv"
$Huawei  = "data\huawei\Huawei-East-1.csv"
$Sample  = 50000
$Windows = @("2021-01-04T00:00", "2021-07-05T00:00")
$Sets    = @(
    @{ Regions = "PJM,CISO,ERCO,BPAT";                Out = "results\paper-c\placement-train-main";   Frozen = "results\paper-c\capacity-train-main" },
    @{ Regions = "BPAT,CISO,ERCO,FPL,ISNE,NYISO,PJM"; Out = "results\paper-c\placement-train-main";   Frozen = "results\paper-c\capacity-train-main" },
    @{ Regions = "CISO,ERCO,FPL,ISNE,NYISO,PJM";      Out = "results\paper-c\placement-train-nobpat"; Frozen = "results\paper-c\capacity-train-nobpat" }
)
$CpuLevels = @(10, 50, 100)
$Total     = $Windows.Count * $Sets.Count * ($CpuLevels.Count + 1)

function Check($step) { if ($LASTEXITCODE -ne 0) { throw "FAILED at: $step" } }

foreach ($f in @($Script, "scripts\capacity_planner.py", "scripts\payback_offline.py", "scripts\policy_offline.py", $Azure, $Huawei)) {
    if (-not (Test-Path $f)) { throw "$f is missing" }
}
foreach ($s in $Sets) {
    if (-not (Test-Path $s.Frozen)) { throw "$($s.Frozen) is missing; check 1 needs the frozen capacity runs" }
    New-Item -ItemType Directory -Force -Path $s.Out | Out-Null
}

$n = 0
foreach ($s in $Sets) {
    foreach ($w in $Windows) {
        foreach ($cpu in $CpuLevels) {
            $n++
            $step = "huawei at $cpu % CPU, regions $($s.Regions), window $w"
            Write-Host "`n############ run $n of ${Total}: $step ############"
            python $Script --vm-format huawei --assumed-cpu $cpu --vmtable $Huawei --carboncast-dir $CC `
                --regions $s.Regions --ci-start $w --split train --sample-size $Sample `
                --frozen-dir $s.Frozen --out $s.Out
            Check $step
        }
        $n++
        $step = "azure, regions $($s.Regions), window $w"
        Write-Host "`n############ run $n of ${Total}: $step ############"
        python $Script --vmtable $Azure --has-header --carboncast-dir $CC `
            --regions $s.Regions --ci-start $w --split train --sample-size $Sample `
            --frozen-dir $s.Frozen --out $s.Out
        Check $step
    }
}
Write-Host "`nAll $Total placement runs finished. Results are in results\paper-c\placement-train-main and placement-train-nobpat."
