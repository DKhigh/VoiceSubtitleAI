param(
    [ValidateSet("2b", "nano")]
    [string]$Model = "2b",
    [int]$Port = 8000,
    [double]$GpuMemUtil = 0.80
)

$ErrorActionPreference = "Stop"

$Image = "vllm/vllm-openai:cohere-asr-v2"
$ContainerName = "cohere-asr-vllm"
$HfCache = Join-Path $env:USERPROFILE ".cache\huggingface"
if (-not (Test-Path $HfCache)) {
    New-Item -ItemType Directory -Path $HfCache -Force | Out-Null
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
try {
    docker info 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) { $dockerReady = $true }
} catch {}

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
    for ($w = 0; $w -lt 60; $w++) {
        Start-Sleep -Seconds 2
        try {
            docker info 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) {
                $dockerReady = $true
                break
            }
        } catch {}
    }
    if (-not $dockerReady) {
        Write-Host "[ERROR] Docker Desktop 엔진 준비 대기 시간 초과 (120초)." -ForegroundColor Red
        exit 11
    }
    Write-Host "[vLLM 0/3] Docker Desktop 엔진 준비 완료." -ForegroundColor Green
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

Write-Host "[vLLM 1/3] 기존 컨테이너 정리 ($ContainerName)..." -ForegroundColor Cyan
docker rm -f $ContainerName 2>$null | Out-Null

$KernelConfig = '{"ir_op_priority":{"rms_norm":["vllm_c","native"],"fused_add_rms_norm":["vllm_c","native"]}}'
$CompileConfig = "{`"custom_ops`":[`"none`",`"+rotary_embedding`",`"+silu_and_mul`"],`"max_cudagraph_capture_size`":$CudaGraphMax,`"decode_cudagraph_capture_request_sizes`":$CudaGraphSizes}"
if ($PSVersionTable.PSVersion.Major -lt 7) {
    $KernelConfigArg = $KernelConfig.Replace('"', '\"')
    $CompileConfigArg = $CompileConfig.Replace('"', '\"')
} else {
    $KernelConfigArg = $KernelConfig
    $CompileConfigArg = $CompileConfig
}

Write-Host "[vLLM 2/3] 컨테이너 시작: $ModelId (Port=$Port, VRAM=$GpuMemUtil, MaxSeqs=$MaxNumSeqs)" -ForegroundColor Cyan
docker run -d `
    --name $ContainerName `
    --gpus all `
    --ipc host `
    -p "${Port}:8000" `
    -v "${HfCache}:/root/.cache/huggingface" `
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

Write-Host "[vLLM 3/3] 서버 기동 대기 중 (최초 실행 시 이미지/모델 다운로드로 수 분 소요)..." -ForegroundColor Yellow
$HealthUrl = "http://127.0.0.1:$Port/health"
$Ready = $false
for ($i = 0; $i -lt 300; $i++) {
    $running = docker inspect -f "{{.State.Running}}" $ContainerName 2>$null
    if ($running -ne "true") {
        Write-Host "[ERROR] 컨테이너가 기동 중 종료되었습니다." -ForegroundColor Red
        exit 2
    }
    try {
        $resp = Invoke-WebRequest -Uri $HealthUrl -UseBasicParsing -TimeoutSec 2
        if ($resp.StatusCode -eq 200) {
            $Ready = $true
            break
        }
    } catch {
        Start-Sleep -Seconds 2
    }
}

if ($Ready) {
    Write-Host "[READY] vLLM Cohere ASR 서버 준비 완료: http://127.0.0.1:$Port" -ForegroundColor Green
    exit 0
} else {
    Write-Host "[ERROR] 서버 기동 대기 시간 초과 (10분)." -ForegroundColor Red
    exit 3
}
