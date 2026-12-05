[CmdletBinding()]
param(
	[ValidateRange(1, 65535)]
	[int]$Port = 8000,
	[switch]$Install,
	[switch]$PrepareOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$venvDir = Join-Path $PSScriptRoot '.venv-ml-v1'
$venvPython = Join-Path $venvDir 'Scripts\python.exe'

function Invoke-ProjectPython {
	param([string[]]$Arguments)

	& $venvPython @Arguments
	if ($LASTEXITCODE -ne 0) {
		throw "Python command failed (exit $LASTEXITCODE). See the output above."
	}
}

Push-Location -LiteralPath $PSScriptRoot
try {
	if (-not $PrepareOnly) {
		$listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $Port)
		try {
			$listener.Start()
		}
		catch {
			throw "Port $Port is unavailable. Open the running app or use: start.cmd -Port 8001"
		}
		finally {
			$listener.Stop()
		}
	}

	if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
		$basePython = ''
		$basePrefix = @()
		$probe = "import struct, sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and struct.calcsize('P') == 8 else 1)"
		foreach ($launcherName in @('py', 'python')) {
			$prefix = @()
			if ($launcherName -eq 'py') { $prefix = @('-3.12') }
			foreach ($launcher in @(Get-Command $launcherName -CommandType Application -ErrorAction SilentlyContinue)) {
				try {
					& $launcher.Source @prefix -c $probe 2>$null
					if ($LASTEXITCODE -eq 0) {
						$basePython = $launcher.Source
						$basePrefix = $prefix
						break
					}
				}
				catch { continue }
			}
			if ($basePython) { break }
		}
		if (-not $basePython) {
			throw 'Install Python 3.12 (64-bit), then run again. See docs/run-windows.md.'
		}

		Write-Host 'Creating Python environment...'
		& $basePython @basePrefix -m venv $venvDir
		if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python environment.' }
	}

	$version = & $venvPython -c "import struct, sys; print(str(sys.version_info.major) + '.' + str(sys.version_info.minor) + '-' + str(struct.calcsize('P') * 8))"
	if ($LASTEXITCODE -ne 0 -or $version -ne '3.12-64') {
		throw 'The existing .venv-ml-v1 must use Python 3.12 (64-bit). See docs/run-windows.md.'
	}

	$signature = Invoke-ProjectPython -Arguments @('-c',
		"import hashlib; from pathlib import Path; print(''.join(hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ('requirements-web.txt', 'configs/ml/requirements.txt')))")
	$stamp = Join-Path $venvDir '.goldsin-requirements'
	$installedSignature = ''
	if (Test-Path -LiteralPath $stamp -PathType Leaf) {
		$installedSignature = (Get-Content -LiteralPath $stamp -Raw).Trim()
	}
	if ($Install -or $installedSignature -ne $signature) {
		Write-Host 'Installing CPU runtime dependencies (internet may be needed)...'
		$cpuPackages = @(Get-Content -LiteralPath 'configs/ml/requirements.txt' |
			Where-Object { $_ -match '^(torch|torchvision)==' })
		if ($cpuPackages.Count -ne 2) { throw 'Expected pinned torch and torchvision dependencies.' }
		Invoke-ProjectPython -Arguments (@('-m', 'pip', 'install', '--disable-pip-version-check',
			'--index-url', 'https://download.pytorch.org/whl/cpu') + $cpuPackages)
		Invoke-ProjectPython -Arguments @('-m', 'pip', 'install', '--disable-pip-version-check',
			'-r', 'requirements-web.txt', '-r', 'configs/ml/requirements.txt')
		Invoke-ProjectPython -Arguments @('-m', 'pip', 'check')
		Set-Content -LiteralPath $stamp -Value $signature -Encoding ASCII
	}

	Write-Host 'Checking the pinned model files...'
	Invoke-ProjectPython -Arguments @('-m', 'ml.release')
	$pin = Get-Content -LiteralPath 'configs/ml/release.json' -Raw | ConvertFrom-Json
	$modelDir = Join-Path (Join-Path $PSScriptRoot '.model-artifacts') $pin.tag
	$frozen = Get-Content -LiteralPath (Join-Path $modelDir 'frozen.json') -Raw | ConvertFrom-Json

	# Ignore stale model settings left in the terminal by previous releases.
	$env:GOLDSIN_WEIGHTS = Join-Path $modelDir 'best.pt'
	$env:GOLDSIN_CONFIDENCE = ([double]$frozen.threshold).ToString([Globalization.CultureInfo]::InvariantCulture)
	$env:GOLDSIN_DEVICE = 'cpu'
	Invoke-ProjectPython -Arguments @('-c',
		"from backend.config import Settings; from backend.detector import verify_pinned_model; import os; settings = Settings.from_env(); verify_pinned_model(settings); settings.data_dir.mkdir(parents=True, exist_ok=True); os.environ.setdefault('YOLO_CONFIG_DIR', str(settings.data_dir)); import fastapi, uvicorn, multipart, ultralytics, torch, torchvision, cv2, numpy, yaml")

	Write-Host "Model: $($pin.tag), confidence: $env:GOLDSIN_CONFIDENCE, device: cpu"
	if ($PrepareOnly) {
		Write-Host 'Preparation complete. Run start.cmd to start the application.'
		return
	}

	Write-Host "Open http://127.0.0.1:$Port in your browser. Press Ctrl+C here to stop."
	Invoke-ProjectPython -Arguments @('-m', 'uvicorn', 'backend.app:app', '--host', '127.0.0.1', '--port', [string]$Port)
}
catch {
	Write-Host ("Startup failed: " + $_.Exception.Message) -ForegroundColor Red
	exit 1
}
finally {
	Pop-Location
}
