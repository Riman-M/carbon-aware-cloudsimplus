# ===================================================================
#  Paper C, network energy level dated to 2021 (0.0075 kWh/GB) on the
#  HELD-OUT split. Run ONCE, from the project root, after the code is
#  committed and tagged paper-c-enet2021-frozen:
#      .\run_eval_enet2021_c.ps1
#
#  Runs the frozen payback_offline.py (RQ1, RQ2, RQ5) and
#  policy_offline.py (RQ3) through scripts\enet_level.py at the single
#  level 0.06 kWh/GB x 0.5 ** ((2021 - 2015) / 2), computed in code, on
#  the same 24 combinations as the frozen held-out run.
#
#  Before the held-out runs, the wrapper is checked on one TRAINING
#  combination: run at the frozen levels 0.004 (offline) and 0.06
#  (policy), it must reproduce the committed training files exactly.
#
#  A first attempt at the tag paper-c-placement-frozen stopped at run 2
#  of 48 on a false alarm of the wrapper's overwrite check (a file the
#  previous run wrote one second before was counted as written by the
#  next run; nothing was overwritten). The check now compares exact file
#  stamps. The first attempt's files are kept in
#  results\paper-c\enet2021-eval-first-attempt, and at the end this run
#  checks that it reproduces them byte for byte.
#
#  Safety checks before anything runs:
#    - the scripts must match the commit tagged paper-c-enet2021-frozen
#    - no output folder may exist yet
#  The commit used is written to results\paper-c\enet2021-eval-run-commit.txt.
#  Output folders are named enet2021-eval-*, so analyze_c.py, which reads
#  offline-eval-* and policy-eval-*, is not affected.
# ===================================================================
$ErrorActionPreference = "Stop"
$Tag     = "paper-c-enet2021-frozen"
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
$Scripts   = @("scripts\enet_level.py", "scripts\payback_offline.py", "scripts\policy_offline.py",
               "scripts\compare_attempts.py", "run_eval_enet2021_c.ps1")
$First     = "results\paper-c\enet2021-eval-first-attempt\offline-main"
$OutDirs   = @("results\paper-c\enet2021-eval-offline-main", "results\paper-c\enet2021-eval-offline-nobpat",
               "results\paper-c\enet2021-eval-policy-main", "results\paper-c\enet2021-eval-policy-nobpat")
$Record    = "results\paper-c\enet2021-eval-run-commit.txt"

function Check($step) { if ($LASTEXITCODE -ne 0) { throw "FAILED at: $step" } }

foreach ($f in $Scripts + @($Azure, $Huawei, "results\paper-c\offline-train-main", "results\paper-c\policy-train-main", $First)) {
    if (-not (Test-Path $f)) { throw "$f is missing" }
}
foreach ($d in $OutDirs) {
    if (Test-Path $d) { throw "$d already exists. The held-out split is run once; do not rerun over it." }
}
git rev-parse --verify --quiet "refs/tags/$Tag" | Out-Null
Check "tag $Tag not found; commit and tag the code first"
$dirty = git status --porcelain -- $Scripts
if ($dirty) { throw "uncommitted changes in the scripts:`n$dirty" }
git merge-base --is-ancestor $Tag HEAD
Check "HEAD does not contain the $Tag tag"
$changed = git diff --name-only $Tag HEAD -- $Scripts
if ($changed) { throw "scripts changed since the freeze tag:`n$changed" }

# Wrapper check on one training combination, written to a scratch folder.
$Scratch = Join-Path $env:TEMP "enet2021-wrapper-check"
if (Test-Path $Scratch) { Remove-Item -Recurse -Force $Scratch }
Write-Host "`n############ wrapper check on the training split ############"
python scripts\enet_level.py --stage offline --level-check 0.004 --compare-dir results\paper-c\offline-train-main -- `
    --vm-format huawei --assumed-cpu 50 --vmtable $Huawei --carboncast-dir $CC --regions PJM,CISO,ERCO,BPAT `
    --ci-start 2021-01-04T00:00 --split train --out "$Scratch\offline"
Check "wrapper check, offline stage"
python scripts\enet_level.py --stage policy --level-check 0.06 --compare-dir results\paper-c\policy-train-main -- `
    --vm-format huawei --assumed-cpu 50 --vmtable $Huawei --carboncast-dir $CC --regions PJM,CISO,ERCO,BPAT `
    --ci-start 2021-01-04T00:00 --split train --out "$Scratch\policy"
Check "wrapper check, policy stage"

foreach ($d in $OutDirs) { New-Item -ItemType Directory -Force -Path $d | Out-Null }
$commit = git rev-parse HEAD
"enet2021 eval run started $(Get-Date -Format s) at commit $commit (tag $Tag)" | Out-File -Encoding ascii $Record

$Total = 2 * $Windows.Count * $Sets.Count * ($CpuLevels.Count + 1)
$n = 0
foreach ($stage in @("offline", "policy")) {
    foreach ($s in $Sets) {
        $Out = "results\paper-c\enet2021-eval-$stage-$($s.Tag)"
        foreach ($w in $Windows) {
            foreach ($cpu in $CpuLevels) {
                $n++
                $step = "$stage, huawei at $cpu % CPU, regions $($s.Regions), window $w"
                Write-Host "`n############ run $n of ${Total}: $step ############"
                python scripts\enet_level.py --stage $stage -- --vm-format huawei --assumed-cpu $cpu `
                    --vmtable $Huawei --carboncast-dir $CC --regions $s.Regions --ci-start $w --split eval --out $Out
                Check $step
            }
            $n++
            $step = "$stage, azure, regions $($s.Regions), window $w"
            Write-Host "`n############ run $n of ${Total}: $step ############"
            python scripts\enet_level.py --stage $stage -- --vmtable $Azure --has-header --carboncast-dir $CC `
                --regions $s.Regions --ci-start $w --split eval --out $Out
            Check $step
        }
    }
}
"enet2021 eval run finished $(Get-Date -Format s)" | Out-File -Append -Encoding ascii $Record
Remove-Item -Recurse -Force $Scratch

Write-Host "`n############ comparing with the interrupted first attempt ############"
python scripts\compare_attempts.py --first $First --second results\paper-c\enet2021-eval-offline-main
Check "comparison with the first attempt"
Write-Host "`nAll $Total runs at 0.0075 kWh/GB finished. Results are in results\paper-c\enet2021-eval-*."
