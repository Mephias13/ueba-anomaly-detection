param([int]$SinceUnix)

$ErrorActionPreference = 'Stop'
$start = [DateTimeOffset]::FromUnixTimeSeconds($SinceUnix).LocalDateTime

try {
    $events = Get-WinEvent -FilterHashtable @{LogName = 'Security'; Id = 4688; StartTime = $start } -ErrorAction Stop
}
catch {
    if ($_.Exception.Message -match 'No events were found') {
        '[]'
        exit 0
    }
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 2
}

$paths = @(foreach ($e in $events) {
        $xml = [xml]$e.ToXml()
        ($xml.Event.EventData.Data | Where-Object { $_.Name -eq 'NewProcessName' }).'#text'
    })

ConvertTo-Json -InputObject $paths -Compress
