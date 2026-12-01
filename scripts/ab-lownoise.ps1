param(
  [Parameter(Mandatory=$true)][string]$Baseline,
  [Parameter(Mandatory=$true)][string]$Candidate,
  [Parameter(Mandatory=$true)][string]$Model,
  [string]$BenchArgs = '--requests 32 --tokens 64 --sequences 16 --threads 2',
  [int]$Pairs = 8,
  [string]$Name = 'ab-lownoise',
  [string]$ReportDir = 'reports',
  # Processor affinity mask applied to BOTH binaries (hex, e.g. '0xFFF').
  # Pinning both sides to the same core set removes scheduler-migration
  # drift; leave empty for no pinning.
  [string]$AffinityMask = ''
)
# Low-noise interleaved A/B (wave 119): warmup pass per binary, file
# redirection, affinity pinning for both sides, and a median-of-pairs
# verdict with an explicit sensitivity figure from the paired deltas.
# The verdict is only trusted when the median delta exceeds the paired
# spread (|median| > max |pair delta| - |median|, i.e. the median is
# larger than the deviations around it).
$ErrorActionPreference = 'Continue'
$temp = Join-Path $env:TEMP 'tge-ab'
New-Item -ItemType Directory -Force -Path $temp | Out-Null

function RunOne($exe, $tag, $pair) {
  $out = Join-Path $temp "$Name-$tag-$pair.txt"
  $psi = New-Object System.Diagnostics.ProcessStartInfo
  $psi.FileName = (Resolve-Path $exe).Path
  $psi.Arguments = "bench continuous --model `"$Model`" " + $BenchArgs
  $psi.UseShellExecute = $false
  $psi.RedirectStandardOutput = $true
  $psi.RedirectStandardError = $true
  $proc = [System.Diagnostics.Process]::Start($psi)
  if ($AffinityMask -ne '') {
    # Set right after start (ProcessStartInfo.ProcessorAffinity does not
    # exist on Windows PowerShell 5.1's .NET Framework).
    $proc.ProcessorAffinity = [IntPtr][Convert]::ToInt64($AffinityMask, 16)
  }
  # Async stderr drain: a synchronous ReadToEnd pair can deadlock when the
  # bench's stderr pipe fills while stdout is being read.
  $proc.StandardError.ReadToEndAsync() | Out-Null
  $text = $proc.StandardOutput.ReadToEnd()
  $proc.WaitForExit()
  $text | Out-File $out -Encoding utf8
  $wall = [regex]::Match($text, 'wall\s+:\s*([\d.]+) s').Groups[1].Value
  $tps  = [regex]::Match($text, '([\d.]+) t/s aggregate').Groups[1].Value
  $state = [regex]::Match($text, 'state\s+:\s*(.*)').Groups[1].Value.Trim()
  $first = [regex]::Match($text, 'first\s+:\s*([0-9 ]+)').Groups[1].Value.Trim()
  if (-not $tps) { throw "no t/s in $out" }
  return [pscustomobject]@{ pair=$pair; tag=$tag; tps=[double]$tps;
    wall=[double]$wall; state=$state; first=$first }
}

# Warmup: one untimed run per binary so page-cache and JIT-free cold effects
# do not land in pair 1 (the wave-119 align A/B had a 17.9 s cold outlier).
[void](RunOne $Baseline 'warm' 0)
[void](RunOne $Candidate 'warm' 0)

$rows = @()
for ($p = 1; $p -le $Pairs; $p++) {
  if ($p % 2 -eq 1) { $rows += RunOne $Baseline 'base' $p; $rows += RunOne $Candidate 'cand' $p }
  else { $rows += RunOne $Candidate 'cand' $p; $rows += RunOne $Baseline 'base' $p }
}
$b = @($rows | Where-Object tag -eq 'base' | ForEach-Object tps)
$c = @($rows | Where-Object tag -eq 'cand' | ForEach-Object tps)
$wins = 0; for ($i = 0; $i -lt $Pairs; $i++) { if ($c[$i] -gt $b[$i]) { $wins++ } }
function Median($a) { $s = @($a | Sort-Object); if ($s.Count % 2 -eq 1) { $s[[int](($s.Count-1)/2)] } else { ($s[$s.Count/2 - 1] + $s[$s.Count/2]) / 2 } }
$bm = Median $b; $cm = Median $c
$deltas = @(); for ($i = 0; $i -lt $Pairs; $i++) { $deltas += $c[$i] - $b[$i] }
$medDelta = Median $deltas
$maxDev = 0.0; foreach ($d in $deltas) { $dev = [math]::Abs($d - $medDelta); if ($dev -gt $maxDev) { $maxDev = $dev } }
$noiseOk = [math]::Abs($medDelta) -gt $maxDev
$statesOk = (@($rows | Where-Object { $_.state -notlike 'independent*' }).Count -eq 0)
$firstsOk = ((@($rows | Where-Object tag -eq 'base' | ForEach-Object first) -join '|') -eq
             (@($rows | Where-Object tag -eq 'cand' | ForEach-Object first) -join '|'))
$pct = if ($bm -ne 0) { $medDelta / $bm * 100 } else { 0 }
$res = [pscustomobject]@{
  name=$Name; pairs=$Pairs; affinity=$AffinityMask
  base_median=[math]::Round($bm,2); cand_median=[math]::Round($cm,2)
  median_delta=[math]::Round($medDelta,2); pct=[math]::Round($pct,2)
  wins=$wins; of=$Pairs; max_pair_deviation=[math]::Round($maxDev,2)
  noise_gate_ok=$noiseOk; states_ok=$statesOk; firsts_identical=$firstsOk
  rows=$rows }
$json = $res | ConvertTo-Json -Depth 5
$report = Join-Path $ReportDir "ab-$Name.json"
$json | Out-File -FilePath $report -Encoding utf8
$json
