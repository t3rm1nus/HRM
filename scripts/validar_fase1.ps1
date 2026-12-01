[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$raizProyecto = Split-Path -Parent $PSScriptRoot

function Escribir-Paso {
    param([string]$Mensaje)

    Write-Host ""
    Write-Host "=== $Mensaje ===" -ForegroundColor Cyan
}

function Invocar-Comando {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Nombre,

        [Parameter(Mandatory = $true)]
        [string]$Ejecutable,

        [string[]]$Argumentos = @()
    )

    Escribir-Paso $Nombre
    & $Ejecutable @Argumentos

    if ($LASTEXITCODE -ne 0) {
        throw "El comando '$Ejecutable $($Argumentos -join ' ')' terminó con código $LASTEXITCODE."
    }
}

function Comprobar-EntornoPython {
    $version = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
    if ($LASTEXITCODE -ne 0) {
        throw "No se ha podido ejecutar Python."
    }

    if ($version.Trim() -ne "3.10") {
        throw "HRM Fase 1 está validada para Python 3.10; versión detectada: $version."
    }

    & python -c "import sys; print('Python:', sys.version); print('Ejecutable:', sys.executable)"
    if ($LASTEXITCODE -ne 0) {
        throw "No se ha podido identificar el intérprete Python."
    }
}

function Validar-Backend {
    Comprobar-EntornoPython
    Invocar-Comando "Integridad de dependencias Python" "python" @("-m", "pip", "check")
    Invocar-Comando "Recopilación de pruebas Python" "python" @("-m", "pytest", "--collect-only", "-q")
    Invocar-Comando "Suite completa Python" "python" @("-m", "pytest", "-q")
}

function Validar-Frontend {
    $directorioFrontend = Join-Path $raizProyecto "frontend"
    $npm = Get-Command "npm" -ErrorAction Stop

    Push-Location $directorioFrontend
    try {
        Invocar-Comando "Instalación reproducible frontend (npm ci)" $npm.Source @("ci")
        Invocar-Comando "Comprobación TypeScript" $npm.Source @("run", "typecheck")
        Invocar-Comando "Pruebas frontend" $npm.Source @("test")
        Invocar-Comando "Pruebas frontend con MSW" $npm.Source @("run", "test:msw")
        Invocar-Comando "Análisis ESLint" $npm.Source @("run", "lint")
        Invocar-Comando "Build de producción" $npm.Source @("run", "build")
    }
    finally {
        Pop-Location
    }
}

try {
    Push-Location $raizProyecto
    try {
        Write-Host "Validación técnica de Fase 1 de HRM" -ForegroundColor Green
        Write-Host "Raíz: $raizProyecto"
        Write-Host "Alcance: pruebas automatizadas; no inicia HRM ni operaciones de trading."

        Validar-Backend
        Validar-Frontend

        Write-Host ""
        Write-Host "VALIDACIÓN FASE 1: TODAS LAS COMPROBACIONES HAN TERMINADO CORRECTAMENTE." -ForegroundColor Green
        exit 0
    }
    finally {
        Pop-Location
    }
}
catch {
    Write-Host ""
    Write-Host "VALIDACIÓN FASE 1 INTERRUMPIDA: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
