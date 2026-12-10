# ===================================================================
#  Paper C, placement baseline on the HELD-OUT split. Run ONCE, from the
#  project root, after the code is committed and tagged
#  paper-c-placement-frozen:
#      .\run_eval_placement_c.ps1
#
#  Runs scripts\placement_planner.py on the 24 held-out combinations
#  (two windows, three region sets, Azure and Huawei at three CPU
#  levels), 50,000 sampled VMs, 5 seeds, headroom 0.25, 0.5, 1.0 and
#  unlimited, ten arms per cell. Check 1 compares the random arms at
#  unlimited headroom with the frozen held-out capacity runs. Then
#  scores H5 to H7 with scripts\score_placement.py.
#
#  Safety checks before anything runs:
#    - the scripts must match the commit tagged paper-c-placement-frozen
#      (no uncommitted changes, HEAD at or after the tag)
#    - no output folder may exist yet, so a second run cannot silently
#      overwrite the first
#  The commit used is written to results\paper-c\placement-eval-run-commit.txt.
#
#  Expected run time: about 5 hours.
# ===================================================================
$ErrorActionPreference = "Stop"
$Tag     = "paper-c-placement-frozen"
$CC      = "data\carboncast"
$Azure   = "data\AzureVMTraces\vmtable_with_header.csv"
$Huawei  = "data\huawei\Huawei-East-1.csv"
$Sample  = 50000
$Windows = @("2021-01-04T00:00", "2021-07-05T00:00")
$Sets    = @(
    @{ Regions = "PJM,CISO,ERCO,BPAT";                Out = "results\paper-c\placement-eval-main";   Frozen = "results\paper-c\capacity-eval-main" },
    @{ Regions = "BPAT,CISO,ERCO,FPL,ISNE,NYISO,PJM"; Out = "results\paper-c\placement-eval-main";   Frozen = "results\paper-c\capacity-eval-main" },
    @{ Regions = "CISO,ERCO,FPL,ISNE,NYISO,PJM";      Out = "results\paper-c\placement-eval-nobpat"; Frozen = "results\paper-c\capacity-eval-nobpat" }
)
$CpuLevels = @(10, 50, 100)
$Scripts   = @("scripts\placement_planner.py", "scripts\capacity_planner.py", "scripts\payback_offline.py",
               "scripts\policy_offline.py", "scripts\score_placement.py", "scripts\analyze_c.py",
               "run_eval_placement_c.ps1")
$OutDirs   = @("results\paper-c\placement-eval-main", "results\paper-c\placement-eval-nobpat")
$Record    = "results\paper-c\placement-eval-run-commit.txt"

function Check($step) { if ($LASTEXITCODE -ne 0) { throw "FAILED at: $step" } }

foreach ($f in $Scripts + @($Azure, $Huawei)) {
    if (-not (Test-Path $f)) { throw "$f is missing" }
}
foreach ($d in $OutDirs) {
    if (Test-Path $d) { throw "$d already exists. The held-out split is run once; do not rerun over it." }
}
foreach ($s in $Sets) {
    if (-not (Test-Path $s.Frozen)) { throw "$($s.Frozen) is missing; check 1 needs the frozen held-out capacity runs" }
}
git rev-parse --verify --quiet "refs/tags/$Tag" | Out-Null
Check "tag $Tag not found; commit and tag the code first"
$dirty = git status --porcelain -- $Scripts
if ($dirty) { throw "uncommitted changes in the scripts:`n$dirty" }
git merge-base --is-ancestor $Tag HEAD
Check "HEAD does not contain the $Tag tag"
$changed = git diff --name-only $Tag HEAD -- $Scripts
if ($changed) { throw "scripts changed since the freeze tag:`n$changed" }

foreach ($d in $OutDirs) { New-Item -ItemType Directory -Force -Path $d | Out-Null }
$commit = git rev-parse HEAD
"placement eval run started $(Get-Date -Format s) at commit $commit (tag $Tag)" | Out-File -Encoding ascii $Record

$Total = $Windows.Count * $Sets.Count * ($CpuLevels.Count + 1)
$n = 0
foreach ($s in $Sets) {
    foreach ($w in $Windows) {
        foreach ($cpu in $CpuLevels) {
            $n++
            $step = "huawei at $cpu % CPU, regions $($s.Regions), window $w"
            Write-Host "`n############ run $n of ${Total}: $step ############"
            python scripts\placement_planner.py --vm-format huawei --assumed-cpu $cpu --vmtable $Huawei `
                --carboncast-dir $CC --regions $s.Regions --ci-start $w --split eval --sample-size $Sample `
                --frozen-dir $s.Frozen --out $s.Out
            Check $step
        }
        $n++
        $step = "azure, regions $($s.Regions), window $w"
        Write-Host "`n############ run $n of ${Total}: $step ############"
        python scripts\placement_planner.py --vmtable $Azure --has-header --carboncast-dir $CC `
            --regions $s.Regions --ci-start $w --split eval --sample-size $Sample `
            --frozen-dir $s.Frozen --out $s.Out
        Check $step
    }
}
"placement eval run finished $(Get-Date -Format s)" | Out-File -Append -Encoding ascii $Record

Write-Host "`n############ scoring H5 to H7 ############"
python scripts\score_placement.py --results results\paper-c --split eval
Check "score_placement.py"
Write-Host "`nAll $Total placement runs finished and scored. Results are in results\paper-c\placement-eval-* and paper-eval."
