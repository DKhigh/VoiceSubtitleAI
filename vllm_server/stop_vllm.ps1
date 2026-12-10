$ContainerName = "cohere-asr-vllm"
Write-Host "vLLM 컨테이너 중지 및 제거: $ContainerName" -ForegroundColor Yellow
docker rm -f $ContainerName 2>$null | Out-Null
Write-Host "완료." -ForegroundColor Green
