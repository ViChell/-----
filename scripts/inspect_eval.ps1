$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot

try {
    $video = Get-Item -LiteralPath '.\13722965_2160_3840_30fps.mp4'
    $probe = Get-Command ffprobe -CommandType Application -ErrorAction Stop

    $probeArgs = @(
        '-v', 'error'
        '-select_streams', 'v:0'
        '-count_frames'
        '-show_entries', 'stream=width,height,avg_frame_rate,duration,nb_read_frames'
        '-of', 'json'
        $video.FullName
    )

    $json = & $probe.Source @probeArgs
    if ($LASTEXITCODE -ne 0) { throw 'ffprobe failed.' }

    $stream = ($json | Out-String | ConvertFrom-Json).streams[0]
    $info = [pscustomobject]@{
        file             = $video.Name
        width            = $stream.width
        height           = $stream.height
        average_fps      = $stream.avg_frame_rate
        duration_seconds = $stream.duration
        decoded_frames   = $stream.nb_read_frames
    }

    New-Item -ItemType Directory -Force '.\evaluation' | Out-Null
    $info | ConvertTo-Json | Set-Content '.\evaluation\clip_info.json' -Encoding ascii
    $info | Format-List
}
finally {
    Pop-Location
}