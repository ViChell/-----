$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$gtDir = Join-Path $repoRoot 'evaluation\labels_gt'
$outFile = Join-Path $repoRoot 'evaluation\reviewed_frames.csv'

# Timestamp in seconds -> number of boxes added during manual review.
$addedBySecond = [ordered]@{
    '0'  = 2
    '1'  = 2
    '4'  = 4
    '9'  = 5
    '21' = 3
    '30' = 5
}

$rows = foreach ($entry in $addedBySecond.GetEnumerator()) {
    $second = [int]$entry.Key
    $id = 'eval_{0:D4}' -f $second
    $path = Join-Path $gtDir "$id.txt"
    $lines = @(Get-Content -LiteralPath $path | Where-Object { $_.Trim() })
    $added = [int]$entry.Value

    if ($lines.Count -lt $added) {
        throw "$id has $($lines.Count) saved boxes but $added reported additions."
    }

    [pscustomobject]@{
        frame_id     = $id
        time_seconds = $second
        added        = $added
        final        = $lines.Count
    }
}

$rows | Export-Csv -LiteralPath $outFile -NoTypeInformation -Encoding ascii
$rows | Format-Table -AutoSize
Write-Host "Total added: $(($rows | Measure-Object added -Sum).Sum)"
Write-Host "Total final: $(($rows | Measure-Object final -Sum).Sum)"