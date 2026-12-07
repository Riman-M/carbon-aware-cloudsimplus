# ===================================================================
#  Paper C, held-out evaluation. Run ONCE, from the project root, after
#  the code is committed and tagged paper-c-policies-frozen:
#      .\run_eval_c.ps1
#
#  Opens the evaluation split (VMs created on or after day 14) for the
#  first time. Runs payback_offline.py (RQ1, RQ2, RQ5) and
#  policy_offline.py (RQ3) on the same 24 combinations as the training
#  runs: two seasonal windows, three region sets, the Azure 2019 trace
#  and the Huawei-East-1 trace at three assumed CPU levels. The survival
#  curve is fitted on the training split only.
#
#  Safety checks before anything runs:
#    - the scripts must match the commit tagged paper-c-policies-frozen
#      (no uncommitted changes, HEAD at or after the tag)
#    - no eval output folder may exist yet, so a second run cannot
#      silently overwrite the first
#  The commit used is written to results\paper-c\eval-run-commit.txt.
#
#  Expected run time: about 7 hours (the Azure policy runs take most).
# ===================================================================
$ErrorActionPreference = "Stop"
$CC      = "data\carboncast"
$Azure   = "data\AzureVMTraces\vmtable_with_header.csv"
$Huawei  = "data\huawei\Huawei-East-1.csv"
$Windows = @("2021-01-04T00:00", "2021-07-05T00:00")
$Sets    = @(
    @{ Regions = "PJM,CISO,ERCO,BPAT";                Tag = "main" },
    @{ Regions = "BPAT,CISO,ERCO,FPL,ISNE,NYISO,PJM"; Tag = "main" },
    @{ Regions = "CISO,ERCO,FPL,ISNE,NYISO,PJM";      Tag = "nobpat" }
)
$CpuLevels = @(10, 50, 100)
$Scripts   = @("scripts\payback_offline.py", "scripts\policy_offline.py", "scripts\select_policy.py", "run_eval_c.ps1")
$OutDirs   = @("results\paper-c\offline-eval-main", "results\paper-c\offline-eval-nobpat",
               "results\paper-c\policy-eval-main", "results\paper-c\policy-eval-nobpat")

function Check($step) { if ($LASTEXITCODE -ne 0) { throw "FAILED at: $step" } }

foreach ($f in $Scripts + @($Azure, $Huawei)) {
    if (-not (Test-Path $f)) { throw "$f is missing" }
}
foreach ($d in $OutDirs) {
    if (Test-Path $d) { throw "$d already exists. The eval split is run once; do not rerun over it." }
}
git rev-parse --verify --quiet "refs/tags/paper-c-policies-frozen" | Out-Null
Check "tag paper-c-policies-frozen not found; commit and tag the code first"
$dirty = git status --porcelain -- $Scripts
if ($dirty) { throw "uncommitted changes in the scripts:`n$dirty" }
git merge-base --is-ancestor paper-c-policies-frozen HEAD
Check "HEAD does not contain the paper-c-policies-frozen tag"
$changed = git diff --name-only paper-c-policies-frozen HEAD -- $Scripts
if ($changed) { throw "scripts changed since the freeze tag:`n$changed" }

foreach ($d in $OutDirs) { New-Item -ItemType Directory -Force -Path $d | Out-Null }
$commit = git rev-parse HEAD
"eval run started $(Get-Date -Format s) at commit $commit (tag paper-c-policies-frozen)" |
    Out-File -Encoding ascii "results\paper-c\eval-run-commit.txt"

$Total = 2 * $Windows.Count * $Sets.Count * ($CpuLevels.Count + 1)
$n = 0
foreach ($stage in @("offline", "policy")) {
    $Script = if ($stage -eq "offline") { "scripts\payback_offline.py" } else { "scripts\policy_offline.py" }
    foreach ($s in $Sets) {
        $Out = "results\paper-c\$stage-eval-$($s.Tag)"
        foreach ($w in $Windows) {
            foreach ($cpu in $CpuLevels) {
                $n++
                $step = "$stage, huawei at $cpu % CPU, regions $($s.Regions), window $w"
                Write-Host "`n############ run $n of ${Total}: $step ############"
                python $Script --vm-format huawei --assumed-cpu $cpu --vmtable $Huawei `
                    --carboncast-dir $CC --regions $s.Regions --ci-start $w --split eval --out $Out
                Check $step
            }
            $n++
            $step = "$stage, azure, regions $($s.Regions), window $w"
            Write-Host "`n############ run $n of ${Total}: $step ############"
            python $Script --vmtable $Azure --has-header --carboncast-dir $CC `
                --regions $s.Regions --ci-start $w --split eval --out $Out
            Check $step
        }
    }
}
"eval run finished $(Get-Date -Format s)" | Out-File -Append -Encoding ascii "results\paper-c\eval-run-commit.txt"
Write-Host "`nAll $Total eval runs finished. Results are in results\paper-c\offline-eval-* and policy-eval-*."
