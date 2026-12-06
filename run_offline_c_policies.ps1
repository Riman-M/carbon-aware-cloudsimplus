# ===================================================================
#  Paper C, RQ3 policy comparison on the training split. Run from the
#  project root in the VS Code terminal:   .\run_offline_c_policies.ps1
#
#  Runs scripts\policy_offline.py on the same 24 combinations as
#  run_offline_c.ps1 and run_offline_c_nobpat.ps1: two seasonal windows,
#  three region sets, the Azure 2019 trace and the Huawei-East-1 trace
#  at three assumed CPU levels. The Huawei runs go first because they
#  are quick; the six Azure runs take most of the time (about 30 to 45
#  minutes each). After the 24 runs, scripts\select_policy.py applies the
#  selection rule from the design note and writes
#  results\paper-c\rq3-selection-train.csv.
#
#  Training split only (VMs created before day 14). The evaluation split
#  stays unopened until the full run.
#
#  Results go to results\paper-c\policy-train-main (base paper's four
#  sites and the seven US regions) and results\paper-c\policy-train-nobpat
#  (six US regions without BPAT).
# ===================================================================
$ErrorActionPreference = "Stop"
$Script  = "scripts\policy_offline.py"
$CC      = "data\carboncast"
$Azure   = "data\AzureVMTraces\vmtable_with_header.csv"
$Huawei  = "data\huawei\Huawei-East-1.csv"
$Windows = @("2021-01-04T00:00", "2021-07-05T00:00")
$Sets    = @(
    @{ Regions = "PJM,CISO,ERCO,BPAT";                Out = "results\paper-c\policy-train-main" },
    @{ Regions = "BPAT,CISO,ERCO,FPL,ISNE,NYISO,PJM"; Out = "results\paper-c\policy-train-main" },
    @{ Regions = "CISO,ERCO,FPL,ISNE,NYISO,PJM";      Out = "results\paper-c\policy-train-nobpat" }
)
$CpuLevels = @(10, 50, 100)
$Total     = $Windows.Count * $Sets.Count * ($CpuLevels.Count + 1)

function Check($step) { if ($LASTEXITCODE -ne 0) { throw "FAILED at: $step" } }

foreach ($f in @($Script, "scripts\payback_offline.py", "scripts\select_policy.py", $Azure, $Huawei)) {
    if (-not (Test-Path $f)) { throw "$f is missing" }
}
foreach ($s in $Sets) { New-Item -ItemType Directory -Force -Path $s.Out | Out-Null }

$n = 0
foreach ($s in $Sets) {
    foreach ($w in $Windows) {
        foreach ($cpu in $CpuLevels) {
            $n++
            $step = "huawei at $cpu % CPU, regions $($s.Regions), window $w"
            Write-Host "`n############ run $n of ${Total}: $step ############"
            python $Script --vm-format huawei --assumed-cpu $cpu --vmtable $Huawei `
                --carboncast-dir $CC --regions $s.Regions --ci-start $w --split train --out $s.Out
            Check $step
        }
    }
}
foreach ($s in $Sets) {
    foreach ($w in $Windows) {
        $n++
        $step = "azure, regions $($s.Regions), window $w"
        Write-Host "`n############ run $n of ${Total}: $step ############"
        python $Script --vmtable $Azure --has-header --carboncast-dir $CC `
            --regions $s.Regions --ci-start $w --split train --out $s.Out
        Check $step
    }
}
Write-Host "`nAll $Total policy runs finished. Applying the selection rule."
python scripts\select_policy.py --results results\paper-c
Check "selection rule"
Write-Host "`nDone. Results are in results\paper-c\policy-train-main, policy-train-nobpat and rq3-selection-train.csv."
