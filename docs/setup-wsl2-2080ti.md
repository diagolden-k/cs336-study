# WSL2 + RTX 2080 Ti 환경 설정 가이드

RTX 2080 Ti (11GB VRAM, **Turing 아키텍처 / Compute Capability `sm_75`**) 환경에서 CS336을 원활하게 진행하기 위한 체크리스트입니다.

## 1. Windows에서 WSL2 설치 (추후 세팅 시)
PowerShell(관리자 권한)에서 실행:
```powershell
wsl --install -d Ubuntu
```
재부팅 후 Ubuntu 터미널이 열리면 사용자 계정을 생성합니다.

> **중요 (NVIDIA 드라이버):** Windows에 최신 NVIDIA Game Ready / Studio 드라이버가 설치되어 있으면 WSL2 내부에서 GPU가 자동으로 연동됩니다. **WSL2 내부에 별도 Linux용 GPU 드라이버를 설치하지 마세요.**

WSL2 Ubuntu 안에서 GPU 인식 확인:
```bash
nvidia-smi
```

## 2. WSL2 내부 작업 디렉터리 추천
OneDrive나 `/mnt/c/...` 경로는 Python/PyTorch/데이터셋 I/O가 매우 느릴 수 있습니다.  
본격적으로 Assignment 코드를 돌릴 때는 **GitHub에 올린 이 저장소를 WSL2 홈 디렉터리에 클론해서 작업**하는 것을 권장합니다.
```bash
cd ~
git clone https://github.com/<USERNAME>/cs336-study.git
cd cs336-study
```

## 3. `uv` 설치 (CS336 공식 권장 패키지 관리자)
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
uv --version
```

## 4. PyTorch & GPU 동작 확인
과제 레포(`assignment1-basics` 등)를 클론한 뒤 해당 폴더에서 `uv run`을 실행하면 의존성이 자동 설치됩니다.  
단독 확인 시:
```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```
RTX 2080 Ti는 `(7, 5)` (`sm_75`)가 출력되면 정상입니다.

## 5. RTX 2080 Ti (Turing `sm_75`) 사용 시 주의사항
1. **`bfloat16` 대신 `float16` / `float32` 사용**
   - Turing 아키텍처는 네이티브 `bfloat16` Tensor Core를 지원하지 않습니다.
   - 강의/과제 기본 코드가 `torch.bfloat16`으로 되어 있으면 속도가 매우 느려지거나 에러가 날 수 있습니다. 로컬 테스트 시에는 `torch.float16` (+ 필요 시 `GradScaler`) 또는 `torch.float32`로 바꿔서 실행하세요.
2. **VRAM 11GB 한계 관리**
   - Assignment 1의 TinyStories 규모는 충분히 돌아갑니다.
   - OOM(Out of Memory)이 나면 `batch_size`를 줄이고 `gradient_accumulation_steps`로 보완하거나 `context_length`를 낮춰 먼저 동작 검증을 하세요.
3. **Triton / FlashAttention (Assignment 2)**
   - 기본 Triton 커널 작성과 프로파일링은 WSL2 + 2080 Ti에서 학습할 수 있습니다.
   - 다만 최신 FlashAttention 기능, `bf16`, 다중 GPU DDP/FSDP 실험은 **RunPod / Lambda Labs / Vast.ai** 같은 클라우드 GPU를 시간 단위로 잠깐 빌려 실행하는 것이 효율적입니다.
