param(
  [Parameter(Mandatory=$true)][string]$Baseline,
  [Parameter(Mandatory=$true)][string]$Candidate,
  [Parameter(Mandatory=$true)][string]$Model,
  [string]$BenchArgs = '--requests 32 --tokens 64 --sequences 16 --threads 2',
  [int]$Pairs = 3,
  [string]$Name = 'ab',
  [string]$ReportDir = 'reports'
)
# Interleaved A/B with file redirection (wave-115: console pipes inflate the
# wall clock) and a noise gate: the verdict is only trusted when the mean
# delta exceeds the pooled spread. stderr noise from the bench does not fail
# the run; missing numbers do.
$ErrorActionPreference = 'Continue'
$temp = Join-Path $env:TEMP 'tge-ab'
New-Item -ItemType Directory -Force -Path $temp | Out-Null
function RunOne($exe, $tag, $pair) {
  $out = Join-Path $temp "$Name-$tag-$pair.txt"
  & $exe bench continuous --model $Model $BenchArgs.Split(' ') > $out 2> "$out.err"
  $text = Get-Content $out -Raw
  $wall = [regex]::Match($text, 'wall\s+:\s*([\d.]+) s').Groups[1].Value
  $tps  = [regex]::Match($text, '([\d.]+) t/s aggregate').Groups[1].Value
  $state = [regex]::Match($text, 'state\s+:\s*(.*)').Groups[1].Value.Trim()
  $first = [regex]::Match($text, 'first\s+:\s*([0-9 ]+)').Groups[1].Value.Trim()
  if (-not $tps) { throw "no t/s in $out" }
  return [pscustomobject]@{ pair=$pair; tag=$tag; tps=[double]$tps;
    wall=[double]$wall; state=$state; first=$first }
}
$rows = @()
for ($p = 1; $p -le $Pairs; $p++) {
  if ($p % 2 -eq 1) { $rows += RunOne $Baseline 'base' $p; $rows += RunOne $Candidate 'cand' $p }
  else { $rows += RunOne $Candidate 'cand' $p; $rows += RunOne $Baseline 'base' $p }
}
$b = @($rows | Where-Object tag -eq 'base' | ForEach-Object tps)
$c = @($rows | Where-Object tag -eq 'cand' | ForEach-Object tps)
$wins = 0; for ($i = 0; $i -lt $Pairs; $i++) { if ($c[$i] -gt $b[$i]) { $wins++ } }
$bm = ($b | Measure-Object -Average).Average
$cm = ($c | Measure-Object -Average).Average
$bspread = ($b | Measure-Object -Minimum -Maximum); $cspread = ($c | Measure-Object -Minimum -Maximum)
$spread = [math]::Max($bspread.Maximum - $bspread.Minimum, $cspread.Maximum - $cspread.Minimum)
$delta = $cm - $bm
$noiseOk = [math]::Abs($delta) -gt $spread
$statesOk = (@($rows | Where-Object { $_.state -notlike 'independent*' }).Count -eq 0)
$firstsOk = ((@($rows | Where-Object tag -eq 'base' | ForEach-Object first) -join '|') -eq
             (@($rows | Where-Object tag -eq 'cand' | ForEach-Object first) -join '|'))
$pct = $delta / $bm * 100
$res = [pscustomobject]@{
  name=$Name; base_mean=[math]::Round($bm,2); cand_mean=[math]::Round($cm,2)
  pct=[math]::Round($pct,2); wins=$wins; of=$Pairs
  spread=[math]::Round($spread,2); noise_gate_ok=$noiseOk
  states_ok=$statesOk; firsts_identical=$firstsOk; rows=$rows }
$json = $res | ConvertTo-Json -Depth 5
$report = Join-Path $ReportDir "ab-$Name.json"
$json | Out-File -FilePath $report -Encoding utf8
$json