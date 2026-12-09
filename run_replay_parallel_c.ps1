# ===================================================================
#  Paper C, simulator stage: the 64 policy replays of the training
#  split, run in parallel. Run from the project root after
#  run_replay_c.ps1 has written data\replay-train and the replay with
#  no migration (results\paper-c\replay-train\replay.csv):
#
#      .\run_replay_parallel_c.ps1              (job count chosen from cores and memory)
#      .\run_replay_parallel_c.ps1 -Jobs 4      (or set it)
#
#  Each job is a separate Java process with its own part file in
#  results\paper-c\replay-train\parts and its own log. The replays are
#  independent, so the results are the same as one sequential run.
#  The comparison then reads replay.csv and every part file.
#
#  Stops if any job fails. Refuses to start if the parts folder exists.
# ===================================================================
param([int]$Jobs = 0, [int]$HeapGb = 3)
$ErrorActionPreference = "Stop"
$Seg   = "data\replay-train"
$Out   = "results\paper-c\replay-train"
$Parts = "$Out\parts"

function Check($step) { if ($LASTEXITCODE -ne 0) { throw "FAILED at: $step" } }

if (-not (Test-Path "$Seg\arms.csv")) { throw "$Seg\arms.csv is missing; run run_replay_c.ps1 step 1 first" }
if (-not (Test-Path "$Out\replay.csv")) { throw "$Out\replay.csv is missing" }
$done = Import-Csv "$Out\replay.csv"
if (-not ($done | Where-Object { $_.arm -eq "none" })) { throw "$Out\replay.csv has no row for the replay with no migration" }
if (Test-Path $Parts) { throw "$Parts already exists; remove it first" }

# Policy replays not yet in replay.csv, spread round-robin so that each job
# gets a mix of short and long replays.
$doneArms = @($done | ForEach-Object { $_.arm })
$arms = @(Import-Csv "$Seg\arms.csv" | ForEach-Object { $_.arm } | Where-Object { $doneArms -notcontains $_ })
if ($arms.Count -eq 0) { throw "every replay is already in $Out\replay.csv" }

if ($Jobs -le 0) {
    # Total memory, not free memory: Windows counts its file cache as used.
    $cs = Get-CimInstance Win32_ComputerSystem
    $cores = [int]$cs.NumberOfLogicalProcessors
    $totalGb = [int][math]::Floor([double]$cs.TotalPhysicalMemory / 1GB)
    $byCores = $cores - 1
    $byMem = [int][math]::Floor(($totalGb - 6) / $HeapGb)
    $Jobs = [int][math]::Max(1, [math]::Min([math]::Min($byCores, $byMem), $arms.Count))
    Write-Host "$cores logical cores, $totalGb GB memory in total"
}
Write-Host "$($arms.Count) replays in $Jobs parallel jobs, $HeapGb GB heap each"

Write-Host "`n############ build ############"
mvn -q compile
Check "mvn compile"
mvn -q dependency:build-classpath "-Dmdep.outputFile=target\classpath.txt"
Check "mvn dependency:build-classpath"
$cp = "target\classes;" + (Get-Content "target\classpath.txt" -Raw).Trim()

New-Item -ItemType Directory -Path $Parts | Out-Null
$procs = @()
for ($j = 0; $j -lt $Jobs; $j++) {
    $mine = @()
    for ($i = $j; $i -lt $arms.Count; $i += $Jobs) { $mine += $arms[$i] }
    if ($mine.Count -eq 0) { continue }
    $n = $j + 1
    $argList = @("-Xmx$($HeapGb)g", "-cp", "`"$cp`"", "org.carbonaware.replay.ReplayRunner",
                 $Seg, "$Parts\part-$n.csv", ($mine -join ","))
    $p = Start-Process -FilePath "java" -ArgumentList $argList -NoNewWindow -PassThru `
         -RedirectStandardOutput "$Parts\job-$n.log" -RedirectStandardError "$Parts\job-$n-err.log"
    $null = $p.Handle   # keeps the exit code readable after the process ends
    $procs += [pscustomobject]@{ Job = $n; Proc = $p; Count = $mine.Count }
    Write-Host "job $n started: $($mine.Count) replays, log $Parts\job-$n.log"
}

Write-Host "`nWaiting. Progress: Get-Content $Parts\job-1.log -Wait (or any job number)"
$failed = @()
foreach ($q in $procs) {
    $q.Proc.WaitForExit()
    if ($q.Proc.ExitCode -ne 0) { $failed += $q.Job; Write-Host "job $($q.Job) FAILED, see $Parts\job-$($q.Job)-err.log" }
    else { Write-Host "job $($q.Job) finished ($($q.Count) replays)" }
}
if ($failed.Count -gt 0) { throw "FAILED: jobs $($failed -join ', ')" }

Write-Host "`n############ comparison with the planner ############"
$files = @("$Out\replay.csv") + @(Get-ChildItem "$Parts\part-*.csv" | ForEach-Object { $_.FullName })
python scripts\compare_replay.py --segments $Seg --replay $files
Check "compare_replay.py"

Write-Host "`nDone. Results are in $Out (replay.csv, parts\, replay-compare.csv, replay-compare-order.csv)."
