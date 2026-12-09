# ===================================================================
#  Paper C, simulator stage, held-out evaluation. Run ONCE, from the
#  project root, after the code is committed and tagged
#  paper-c-simulator-frozen:
#      .\run_eval_sim_c.ps1                (6 parallel CloudSim jobs)
#      .\run_eval_sim_c.ps1 -Jobs 4        (or set the number)
#
#  Runs on the evaluation split (VMs created on or after day 14, scored
#  to the trace end), with the survival curve fitted on the training
#  split, exactly the settings frozen on the training split:
#    1. capacity planner, the 24 combinations of the training runs,
#       50,000 VMs, 5 seeds, validated against policy_offline.py
#    2. replay inputs for the fixed cells (Azure, PJM CISO ERCO BPAT,
#       January, seed 1)
#    3. hand-checked cases (mvn test)
#    4. CloudSim replay, 65 runs, in parallel jobs
#    5. comparison with the planner, original and amended criteria;
#       ideal-packing check (exploratory)
#    6. host simulator against CloudSim (pass mark; stops if not met)
#    7. RQ4: 86 consolidation runs and the RQ4 tables, both criteria
#
#  Safety checks before anything runs:
#    - tag paper-c-simulator-frozen exists, HEAD contains it, and no
#      frozen file is changed or uncommitted
#    - no eval output exists yet, so a second run cannot overwrite the first
#  The commit used is written to results\paper-c\eval-sim-run-commit.txt.
#
#  Expected run time: about 6 to 7 hours with 6 jobs (the CloudSim
#  replay takes most of it).
# ===================================================================
param([int]$Jobs = 6, [int]$HeapGb = 2)
$ErrorActionPreference = "Stop"
$Tag     = "paper-c-simulator-frozen"
$CC      = "data\carboncast"
$Azure   = "data\AzureVMTraces\vmtable_with_header.csv"
$Huawei  = "data\huawei\Huawei-East-1.csv"
$Sample  = 50000
$Windows = @("2021-01-04T00:00", "2021-07-05T00:00")
$Sets    = @(
    @{ Regions = "PJM,CISO,ERCO,BPAT";                Out = "results\paper-c\capacity-eval-main" },
    @{ Regions = "BPAT,CISO,ERCO,FPL,ISNE,NYISO,PJM"; Out = "results\paper-c\capacity-eval-main" },
    @{ Regions = "CISO,ERCO,FPL,ISNE,NYISO,PJM";      Out = "results\paper-c\capacity-eval-nobpat" }
)
$CpuLevels = @(10, 50, 100)
$Seg     = "data\replay-eval"
$Rep     = "results\paper-c\replay-eval"
$Parts   = "$Rep\parts"
$Rq4     = "results\paper-c\rq4-eval"
$Noise   = "results\paper-c\noise-threshold-train\noise-threshold.csv"
$Record  = "results\paper-c\eval-sim-run-commit.txt"
$Frozen  = @("scripts\payback_offline.py", "scripts\policy_offline.py", "scripts\capacity_planner.py",
             "scripts\make_segments.py", "scripts\compare_replay.py", "scripts\ideal_packing_check.py",
             "scripts\check_hostsim.py", "scripts\make_rq4_runs.py", "scripts\analyze_rq4.py",
             "src\main\java", "src\test\java", "pom.xml", $Noise, "run_eval_sim_c.ps1")
$OutDirs = @("results\paper-c\capacity-eval-main", "results\paper-c\capacity-eval-nobpat", $Seg, $Rep, $Rq4)

function Check($step) { if ($LASTEXITCODE -ne 0) { throw "FAILED at: $step" } }

# ---------------------------------------------------------------- guards
foreach ($f in $Frozen + @($Azure, $Huawei)) {
    if (-not (Test-Path $f)) { throw "$f is missing" }
}
foreach ($d in $OutDirs + @($Record)) {
    if (Test-Path $d) { throw "$d already exists. The eval split is run once; do not rerun over it." }
}
git rev-parse --verify --quiet "refs/tags/$Tag" | Out-Null
Check "tag $Tag not found; commit and tag the code first"
$dirty = git status --porcelain -- $Frozen
if ($dirty) { throw "uncommitted changes in frozen files:`n$dirty" }
git merge-base --is-ancestor $Tag HEAD
Check "HEAD does not contain the tag $Tag"
$changed = git diff --name-only $Tag HEAD -- $Frozen
if ($changed) { throw "frozen files changed since the tag:`n$changed" }

$commit = git rev-parse HEAD
"simulator eval run started $(Get-Date -Format s) at commit $commit (tag $Tag)" | Out-File -Encoding ascii $Record

# ---------------------------------------------------------------- 1. capacity planner
foreach ($s in $Sets) { New-Item -ItemType Directory -Force -Path $s.Out | Out-Null }
$Total = $Windows.Count * $Sets.Count * ($CpuLevels.Count + 1)
$n = 0
foreach ($s in $Sets) {
    foreach ($w in $Windows) {
        foreach ($cpu in $CpuLevels) {
            $n++
            $step = "capacity, huawei at $cpu % CPU, regions $($s.Regions), window $w"
            Write-Host "`n############ 1. run $n of ${Total}: $step ############"
            python scripts\capacity_planner.py --vm-format huawei --assumed-cpu $cpu --vmtable $Huawei `
                --carboncast-dir $CC --regions $s.Regions --ci-start $w --split eval --sample-size $Sample `
                --validate --out $s.Out
            Check $step
        }
        $n++
        $step = "capacity, azure, regions $($s.Regions), window $w"
        Write-Host "`n############ 1. run $n of ${Total}: $step ############"
        python scripts\capacity_planner.py --vmtable $Azure --has-header --carboncast-dir $CC `
            --regions $s.Regions --ci-start $w --split eval --sample-size $Sample --validate --out $s.Out
        Check $step
    }
}
"capacity runs finished $(Get-Date -Format s)" | Out-File -Append -Encoding ascii $Record

# ---------------------------------------------------------------- 2. replay inputs
Write-Host "`n############ 2. replay inputs ############"
python scripts\make_segments.py --vmtable $Azure --has-header --carboncast-dir $CC `
    --regions PJM,CISO,ERCO,BPAT --ci-start 2021-01-04T00:00 --sample-size $Sample --seed 1 --split eval --out $Seg
Check "make_segments.py"

# ---------------------------------------------------------------- 3. tests and build
Write-Host "`n############ 3. hand-checked cases and build ############"
mvn -q test "-Dtest=ReplayMeterTest,HostSimTest"
Check "mvn test"
mvn -q compile
Check "mvn compile"
mvn -q dependency:build-classpath "-Dmdep.outputFile=target\classpath.txt"
Check "mvn dependency:build-classpath"
$cp = "target\classes;" + (Get-Content "target\classpath.txt" -Raw).Trim()

# ---------------------------------------------------------------- 4. CloudSim replay
Write-Host "`n############ 4. CloudSim replay, 65 runs in $Jobs jobs ############"
$arms = @("none") + @(Import-Csv "$Seg\arms.csv" | ForEach-Object { $_.arm })
New-Item -ItemType Directory -Path $Parts | Out-Null
$procs = @()
for ($j = 0; $j -lt $Jobs; $j++) {
    $mine = @()
    for ($i = $j; $i -lt $arms.Count; $i += $Jobs) { $mine += $arms[$i] }
    if ($mine.Count -eq 0) { continue }
    $k = $j + 1
    $argList = @("-Xmx$($HeapGb)g", "-cp", "`"$cp`"", "org.carbonaware.replay.ReplayRunner",
                 $Seg, "$Parts\part-$k.csv", ($mine -join ","))
    $p = Start-Process -FilePath "java" -ArgumentList $argList -NoNewWindow -PassThru `
         -RedirectStandardOutput "$Parts\job-$k.log" -RedirectStandardError "$Parts\job-$k-err.log"
    $null = $p.Handle
    $procs += [pscustomobject]@{ Job = $k; Proc = $p; Count = $mine.Count }
    Write-Host "job $k started: $($mine.Count) replays, log $Parts\job-$k.log"
}
Write-Host "Waiting. Progress: Get-Content $Parts\job-1.log -Wait (or any job number)"
$failed = @()
foreach ($q in $procs) {
    $q.Proc.WaitForExit()
    if ($q.Proc.ExitCode -ne 0) { $failed += $q.Job; Write-Host "job $($q.Job) FAILED, see $Parts\job-$($q.Job)-err.log" }
    else { Write-Host "job $($q.Job) finished ($($q.Count) replays)" }
}
if ($failed.Count -gt 0) { throw "FAILED: CloudSim replay jobs $($failed -join ', ')" }
"CloudSim replay finished $(Get-Date -Format s)" | Out-File -Append -Encoding ascii $Record
$replayFiles = @(Get-ChildItem "$Parts\part-*.csv" | ForEach-Object { $_.FullName })

# ---------------------------------------------------------------- 5. comparison
Write-Host "`n############ 5. comparison with the planner ############"
python scripts\compare_replay.py --segments $Seg --replay $replayFiles --out "$Rep\replay-compare.csv" `
    --noise-threshold $Noise
Check "compare_replay.py"
python scripts\ideal_packing_check.py --segments $Seg --compare "$Rep\replay-compare.csv"
Check "ideal_packing_check.py"

# ---------------------------------------------------------------- 6. host simulator check
Write-Host "`n############ 6. host simulator against CloudSim ############"
New-Item -ItemType Directory -Path $Rq4 | Out-Null
java "-Xmx$($HeapGb)g" -cp $cp org.carbonaware.hostsim.HostSimRunner validate $Seg "$Rq4\hostsim-validate.csv"
Check "HostSimRunner validate"
python scripts\check_hostsim.py --segments $Seg --hostsim "$Rq4\hostsim-validate.csv" --replay $replayFiles
Check "check_hostsim.py (the simulator does not reproduce CloudSim on the eval split; RQ4 is not run)"

# ---------------------------------------------------------------- 7. RQ4
Write-Host "`n############ 7. RQ4 consolidation runs ############"
python scripts\make_rq4_runs.py --segments $Seg
Check "make_rq4_runs.py"
Copy-Item "$Seg\rq4-runs.csv" "$Rq4\rq4-runs.csv"
java "-Xmx$($HeapGb)g" -cp $cp org.carbonaware.hostsim.HostSimRunner rq4 $Seg "$Rq4\rq4.csv"
Check "HostSimRunner rq4"
python scripts\analyze_rq4.py --segments $Seg --off "$Rq4\hostsim-validate.csv" --rq4 "$Rq4\rq4.csv" `
    --noise-threshold $Noise
Check "analyze_rq4.py"

"simulator eval run finished $(Get-Date -Format s)" | Out-File -Append -Encoding ascii $Record
Write-Host "`nDone. Results: results\paper-c\capacity-eval-*, $Rep, $Rq4; commit record $Record."
