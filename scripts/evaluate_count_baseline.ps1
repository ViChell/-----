$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$train = @(Import-Csv (Join-Path $root 'review_log.csv'))
$test = @(Import-Csv (Join-Path $root 'evaluation\reviewed_frames.csv'))

if ($train.Count -ne 21 -or $test.Count -ne 6) {
    throw "Expected 21 training frames and 6 reviewed test frames."
}

$mean = ($train | Measure-Object -Property final -Average).Average
$prediction = [int][Math]::Round($mean)

$rows = foreach ($frame in $test) {
    $actual = [int]$frame.final
    [pscustomobject]@{
        frame_id       = $frame.frame_id
        time_seconds   = [int]$frame.time_seconds
        actual         = $actual
        predicted      = $prediction
        absolute_error = [Math]::Abs($prediction - $actual)
    }
}

$rows | Export-Csv (Join-Path $root 'evaluation\count_baseline.csv') `
    -NoTypeInformation -Encoding ascii
$rows | Format-Table -AutoSize
$mae = ($rows | Measure-Object -Property absolute_error -Average).Average
Write-Host ('Mean absolute error: {0:F2} vehicles per frame' -f $mae)