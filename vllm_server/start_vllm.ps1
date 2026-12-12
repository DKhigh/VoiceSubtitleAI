param(
    [ValidateSet("2b", "nano")]
    [string]$Model = "2b",
    [int]$Port = 8000,
    [double]$GpuMemUtil = 0.80,
    [switch]$ForceRecreate
)

$ErrorActionPreference = "Stop"

function Format-Elapsed {
    param([double]$Seconds)
    $ts = [TimeSpan]::FromSeconds([Math]::Max(0, [int][Math]::Floor($Seconds)))
    return ("{0:00}:{1:00}" -f ([int]$ts.TotalMinutes), $ts.Seconds)
}

function Write-InlineProgress {
    param(
        [int]$Percent,
        [double]$ElapsedSec,
        [string]$Stage
    )
    $pct = [Math]::Min(100, [Math]::Max(0, $Percent))
    $barWidth = 20
    $filled = [int][Math]::Round(($pct / 100.0) * $barWidth)
    $bar = ("#" * $filled) + ("." * ($barWidth - $filled))
    $elapsed = Format-Elapsed -Seconds $ElapsedSec
    $line = "  [$bar] {0,3}% | 경과 $elapsed | $Stage" -f $pct
    $padded = $line.PadRight(88)
    Write-Host -NoNewline ("`r" + $padded) -ForegroundColor Cyan
}

function Get-VllmLogStage {
    param(
        [string]$Name,
        [int]$PrevPct,
        [string]$PrevStage
    )
    $pct = $PrevPct
    $stage = $PrevStage
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $logs = (docker logs --tail 35 $Name 2>&1 | Out-String)
        if ($logs) {
            if ($logs -match "Application startup complete|Uvicorn running|Starting vLLM API server on") {
                $pct = [Math]::Max($pct, 92)
                $stage = "HTTP API 서버 준비 중..."
            } elseif ($logs -match "Capturing CUDA graphs|Graph capturing|torch\.compile|Compiling a graph|cudagraph") {
                $pct = [Math]::Max($pct, 74)
                $stage = "CUDA Graph 워밍업 중..."
            } elseif ($logs -match "Model loading took|Loading weights took|init engine|KV cache") {
                $pct = [Math]::Max($pct, 60)
                $stage = "KV 캐시 및 엔진 초기화 중..."
            } elseif ($logs -match "Loading safetensors|Starting to load model|Loading model weights") {
                $pct = [Math]::Max($pct, 42)
                $stage = "모델 가중치 VRAM 적재 중..."
            } elseif ($logs -match "Downloading|Fetching \d+ files") {
                $pct = [Math]::Max($pct, 30)
                $stage = "모델 파일 다운로드 중..."
            } elseif ($logs -match "Initializing|vLLM API server|EngineCore|Resolved architecture") {
                $pct = [Math]::Max($pct, 20)
                $stage = "vLLM 엔진 초기화 중..."
            }
        }
    } catch {}
    $ErrorActionPreference = $prevPref
    return @{ Percent = $pct; Stage = $stage }
}

$TotalSw = [System.Diagnostics.Stopwatch]::StartNew()
$Image = "vllm/vllm-openai:cohere-asr-v2"
$ContainerName = "cohere-asr-vllm"
$HfCache = Join-Path $env:USERPROFILE ".cache\huggingface"
$VllmCache = Join-Path $env:USERPROFILE ".cache\vllm"
$TritonCache = Join-Path $env:USERPROFILE ".cache\triton"
foreach ($dir in @($HfCache, $VllmCache, $TritonCache)) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
}

if ($Model -eq "nano") {
    $ModelId = "CohereLabs/cohere-transcribe-2.0-nano-vllm"
    $MaxNumSeqs = 64
    $MaxBatchedTokens = 8192
    $CudaGraphMax = 64
    $CudaGraphSizes = "[1,2,4,8,16,24,32,48,64]"
} else {
    $ModelId = "CohereLabs/cohere-transcribe-2.0-vllm"
    # RTX 5070 Laptop 8GB VRAM 안전 튜닝 (BF16 가중치 ~4.32GB + KV/CUDA Graph 여유분 확보)
    $MaxNumSeqs = 32
    $MaxBatchedTokens = 4096
    $CudaGraphMax = 32
    $CudaGraphSizes = "[1,2,4,8,16,24,32]"
}

# 0) Docker Desktop 자동 기동 및 준비 대기
$dockerReady = $false
$prevPref = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    docker info 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) { $dockerReady = $true }
} catch {}
$ErrorActionPreference = $prevPref

if (-not $dockerReady) {
    Write-Host "[vLLM 0/3] Docker Desktop이 꺼져 있어 자동 실행합니다..." -ForegroundColor Yellow
    $dockerExe = @(
        (Join-Path $env:LOCALAPPDATA "Programs\DockerDesktop\Docker Desktop.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Docker\Docker\Docker Desktop.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Docker\Docker Desktop.exe"),
        (Join-Path $env:ProgramFiles "Docker\Docker\Docker Desktop.exe"),
        (Join-Path $env:ProgramFiles "DockerDesktop\Docker Desktop.exe")
    ) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1

    if (-not $dockerExe) {
        foreach ($regPath in @(
            "HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\Docker Desktop.exe",
            "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\Docker Desktop.exe"
        )) {
            try {
                $val = (Get-ItemProperty -Path $regPath -ErrorAction SilentlyContinue).'(default)'
                if ($val -and (Test-Path $val)) {
                    $dockerExe = $val
                    break
                }
            } catch {}
        }
    }

    if (-not $dockerExe) {
        Write-Host "[ERROR] Docker Desktop 실행 파일을 찾을 수 없습니다." -ForegroundColor Red
        exit 10
    }
    Start-Process -FilePath $dockerExe
    $dockerSw = [System.Diagnostics.Stopwatch]::StartNew()
    for ($w = 0; $w -lt 120; $w++) {
        $estPct = [Math]::Min(95, [int](($dockerSw.Elapsed.TotalSeconds / 30.0) * 90) + 5)
        Write-InlineProgress -Percent $estPct -ElapsedSec $dockerSw.Elapsed.TotalSeconds -Stage "Docker Desktop 엔진 부팅 대기 중..."
        Start-Sleep -Seconds 1
        $prevPref = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            docker info 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) {
                $dockerReady = $true
            }
        } catch {}
        $ErrorActionPreference = $prevPref
        if ($dockerReady) { break }
    }
    if (-not $dockerReady) {
        Write-Host ""
        Write-Host "[ERROR] Docker Desktop 엔진 준비 대기 시간 초과 (120초)." -ForegroundColor Red
        exit 11
    }
    Write-InlineProgress -Percent 100 -ElapsedSec $dockerSw.Elapsed.TotalSeconds -Stage "Docker Desktop 엔진 준비 완료"
    Write-Host ""
}

# 잔여 구버전 데몬(포트 7866)이 켜져 있으면 종료
try {
    $conns = Get-NetTCPConnection -LocalPort 7866 -State Listen -ErrorAction SilentlyContinue
    foreach ($c in $conns) {
        if ($c.OwningProcess -gt 0) {
            Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
        }
    }
} catch {}

# 기존 컨테이너 재사용 가능 여부 확인 (동일 모델 + vLLM 캐시 마운트 보유 시 docker start로 빠른 재기동)
$reusedContainer = $false
if (-not $ForceRecreate) {
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $existingArgs = (docker inspect -f "{{join .Args `" `"}}" $ContainerName 2>$null)
    $existingMounts = (docker inspect -f "{{range .Mounts}}{{.Destination}} {{end}}" $ContainerName 2>$null)
    $existingRunning = (docker inspect -f "{{.State.Running}}" $ContainerName 2>$null)
    $ErrorActionPreference = $prevPref

    $hasSameModel = ($existingArgs -and ($existingArgs -match [regex]::Escape($ModelId)))
    $hasCacheMounts = ($existingMounts -and ($existingMounts -match "/root/\.cache/vllm") -and ($existingMounts -match "/root/\.triton"))

    if ($hasSameModel -and $hasCacheMounts) {
        if ($existingRunning -eq "true") {
            Write-Host "[vLLM 1/3] 기존 컨테이너가 이미 실행 중입니다 ($ContainerName)." -ForegroundColor Green
            $reusedContainer = $true
        } else {
            Write-Host "[vLLM 1/3] 기존 컨테이너 재사용 (캐시 유지): $ContainerName" -ForegroundColor Cyan
            Write-Host "[vLLM 2/3] docker start 실행 중..." -ForegroundColor Cyan
            docker start $ContainerName | Out-Null
            if ($LASTEXITCODE -eq 0) {
                $reusedContainer = $true
            }
        }
    }
}

if (-not $reusedContainer) {
    Write-Host "[vLLM 1/3] 기존 컨테이너 정리 ($ContainerName)..." -ForegroundColor Cyan
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    docker rm -f $ContainerName 2>$null | Out-Null
    $ErrorActionPreference = $prevPref

    $KernelConfig = '{"ir_op_priority":{"rms_norm":["vllm_c","native"],"fused_add_rms_norm":["vllm_c","native"]}}'
    $CompileConfig = "{`"custom_ops`":[`"none`",`"+rotary_embedding`",`"+silu_and_mul`"],`"max_cudagraph_capture_size`":$CudaGraphMax,`"decode_cudagraph_capture_request_sizes`":$CudaGraphSizes}"
    if ($PSVersionTable.PSVersion.Major -lt 7) {
        $KernelConfigArg = $KernelConfig.Replace('"', '\"')
        $CompileConfigArg = $CompileConfig.Replace('"', '\"')
    } else {
        $KernelConfigArg = $KernelConfig
        $CompileConfigArg = $CompileConfig
    }

    # 로컬 HF 캐시에 모델 스냅샷이 이미 있으면 HF_HUB_OFFLINE=1로 불필요한 온라인 조회 생략
    $hfModelDirName = "models--" + ($ModelId -replace "/", "--")
    $hfSnapshotPath = Join-Path $HfCache ("hub\" + $hfModelDirName + "\snapshots")
    $hfOfflineVal = "0"
    if (Test-Path $hfSnapshotPath) {
        $snapItems = Get-ChildItem -Path $hfSnapshotPath -ErrorAction SilentlyContinue
        if ($snapItems -and $snapItems.Count -gt 0) {
            $hfOfflineVal = "1"
        }
    }

    Write-Host "[vLLM 2/3] 새 컨테이너 시작 (캐시 영구 마운트, Offline=$hfOfflineVal): $ModelId" -ForegroundColor Cyan
    docker run -d `
        --name $ContainerName `
        --gpus all `
        --ipc host `
        -p "${Port}:8000" `
        -v "${HfCache}:/root/.cache/huggingface" `
        -v "${VllmCache}:/root/.cache/vllm" `
        -v "${TritonCache}:/root/.triton" `
        -e "TZ=Asia/Seoul" `
        -e "HF_HUB_OFFLINE=$hfOfflineVal" `
        -e VLLM_USE_V2_MODEL_RUNNER=1 `
        -e VLLM_MAX_AUDIO_PREPROCESS_WORKERS=3 `
        -e VLLM_MAX_AUDIO_DECODE_DURATION_S=4000 `
        -e VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=700 `
        -e VLLM_MAX_AUDIO_DECODE_BYTES=536870912 `
        $Image `
        $ModelId `
        --served-model-name cohere `
        --trust-remote-code `
        --max-num-seqs $MaxNumSeqs `
        --max-num-batched-tokens $MaxBatchedTokens `
        --gpu-memory-utilization $GpuMemUtil `
        --kernel-config $KernelConfigArg `
        --compilation-config $CompileConfigArg

    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] docker run 실패 (exit=$LASTEXITCODE)" -ForegroundColor Red
        exit 1
    }
}

Write-Host "[vLLM 3/3] 서버 기동 대기 중 (모델 캐시 로드 및 GPU 워밍업)..." -ForegroundColor Yellow
$HealthUrl = "http://127.0.0.1:$Port/health"
$Ready = $false
$VllmSw = [System.Diagnostics.Stopwatch]::StartNew()
$CurPct = 8
$CurStage = "컨테이너 시작 중..."

for ($i = 0; $i -lt 600; $i++) {
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $running = (docker inspect -f "{{.State.Running}}" $ContainerName 2>$null)
    $ErrorActionPreference = $prevPref

    if ($running -ne "true") {
        Write-Host ""
        Write-Host "[ERROR] 컨테이너가 기동 중 종료되었습니다." -ForegroundColor Red
        exit 2
    }

    $prog = Get-VllmLogStage -Name $ContainerName -PrevPct $CurPct -PrevStage $CurStage
    $CurPct = $prog.Percent
    $CurStage = $prog.Stage
    if ($CurPct -lt 95 -and ($i % 3 -eq 0)) {
        $CurPct = [Math]::Min(95, $CurPct + 1)
    }
    Write-InlineProgress -Percent $CurPct -ElapsedSec $VllmSw.Elapsed.TotalSeconds -Stage $CurStage

    try {
        $resp = Invoke-WebRequest -Uri $HealthUrl -UseBasicParsing -TimeoutSec 1
        if ($resp.StatusCode -eq 200) {
            $Ready = $true
            break
        }
    } catch {
        Start-Sleep -Seconds 1
    }
}

if ($Ready) {
    Write-InlineProgress -Percent 100 -ElapsedSec $VllmSw.Elapsed.TotalSeconds -Stage "서버 준비 완료!"
    Write-Host ""
    $totalFmt = Format-Elapsed -Seconds $TotalSw.Elapsed.TotalSeconds
    $vllmFmt = Format-Elapsed -Seconds $VllmSw.Elapsed.TotalSeconds
    Write-Host "[READY] vLLM Cohere ASR 서버 준비 완료: http://127.0.0.1:$Port (vLLM $vllmFmt / 전체 $totalFmt)" -ForegroundColor Green
    exit 0
} else {
    Write-Host ""
    Write-Host "[ERROR] 서버 기동 대기 시간 초과 (10분)." -ForegroundColor Red
    exit 3
}
