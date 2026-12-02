$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot

try {
    $meta = Get-Content '.\evaluation\clip_info.json' -Raw | ConvertFrom-Json
    $video = Get-Item -LiteralPath $meta.file
    $ffmpeg = Get-Command ffmpeg -CommandType Application -ErrorAction Stop
    $out = '.\evaluation\frames_1fps'

    if ($meta.average_fps -ne '30/1' -or [int]$meta.decoded_frames -ne 918) {
        throw 'Expected the verified 918-frame clip at 30 fps.'
    }

    New-Item -ItemType Directory -Force $out | Out-Null

    # Decode source frames 0, 30, 60, ..., 900. Number output files from 0.
    $ffmpegArgs = @(
        '-hide_banner', '-loglevel', 'error', '-y'
        '-i', $video.FullName
        '-map', '0:v:0'
        '-vf', 'select=not(mod(n\,30))'
        '-fps_mode', 'vfr'
        '-q:v', '2'
        '-start_number', '0'
        "$out\eval_%04d.jpg"
    )
    & $ffmpeg.Source @ffmpegArgs
    if ($LASTEXITCODE -ne 0) { throw 'Frame extraction failed.' }

    $manifest = foreach ($second in 0..30) {
        $name = 'eval_{0:D4}.jpg' -f $second
        if (-not (Test-Path -LiteralPath "$out\$name" -PathType Leaf)) {
            throw "Missing expected frame: $name"
        }
        [pscustomobject]@{
            file         = $name
            source_frame = $second * 30
            time_seconds = $second
        }
    }

    $manifest | Export-Csv '.\evaluation\frames_1fps.csv' -NoTypeInformation -Encoding ascii
    Write-Host "Prepared $($manifest.Count) frames, from 0 to 30 seconds."
}
finally {
    Pop-Location
}