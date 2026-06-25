# Run the full Baskakov OCR pipeline, then merge batches into one file.
# Usage: ./run_all.ps1 [-Start 1] [-End 890]

param(
    [int]$Start = 1,
    [int]$End = 890
)

if (-not $env:GEMINI_API_KEY) {
    if (Test-Path .env) {
        Get-Content .env | ForEach-Object {
            if ($_ -match '^\s*([^#=]+)=(.*)$') {
                [System.Environment]::SetEnvironmentVariable($matches[1].Trim(), $matches[2].Trim())
            }
        }
    }
}
if (-not $env:GEMINI_API_KEY) {
    Write-Error "GEMINI_API_KEY not set. Put it in .env or `$env:GEMINI_API_KEY."
    exit 1
}

python baskakov_pipeline.py --start $Start --end $End
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python merge_batches.py
