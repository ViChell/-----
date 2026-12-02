& {
    $ErrorActionPreference = 'Stop'

    $train = @(Import-Csv '.\review_log.csv')
    $val   = @(Import-Csv '.\validation_review_log.csv')

    if ($train.Count -ne 21 -or $val.Count -ne 3) {
        throw "Очікувалося 21 train і 3 val. У журналах: $($train.Count) train, $($val.Count) val."
    }

    $plan = foreach ($split in 'train', 'val') {
        $rows = if ($split -eq 'train') { $train } else { $val }

        foreach ($row in $rows) {
            $id = $row.frame_id
            $clip = if ($split -eq 'val') { 'train_A' } else { $row.clip }
            $image = Get-Item -LiteralPath ".\frames\$clip\$id.jpg"
            $label = Get-Item -LiteralPath ".\manual_review\$id.txt"
            $lines = @(Get-Content -LiteralPath $label.FullName |
                Where-Object { $_.Trim() })

            if ($lines.Count -ne [int]$row.final) {
                throw "$id — у TXT $($lines.Count) рамок, у журналі $($row.final)."
            }

            [pscustomobject]@{
                id    = $id
                split = $split
                image = $image.FullName
                label = $label.FullName
                boxes = $lines.Count
            }
        }
    }

    if (@($plan.id | Sort-Object -Unique).Count -ne $plan.Count) {
        throw 'У журналах є повторний frame_id. Перевір записи перед копіюванням.'
    }

    foreach ($split in 'train', 'val') {
        foreach ($kind in 'images', 'labels') {
            New-Item -ItemType Directory -Force ".\dataset_v1\$kind\$split" | Out-Null
        }
    }

    foreach ($item in $plan) {
        Copy-Item -LiteralPath $item.image -Destination ".\dataset_v1\images\$($item.split)"
        Copy-Item -LiteralPath $item.label -Destination ".\dataset_v1\labels\$($item.split)"
    }

    $plan | Group-Object split | ForEach-Object {
        [pscustomobject]@{
            split  = $_.Name
            images = $_.Count
            boxes  = ($_.Group | Measure-Object boxes -Sum).Sum
        }
    } | Format-Table -AutoSize
}