# Stanford CS336: Language Modeling from Scratch Study Log

Stanford CS336 강의를 수강하며 **이론 정리, 코드 구현, 실험 로그, 회고**를 기록하는 저장소입니다.

## 공식 자료
- 강의 홈페이지: https://cs336.stanford.edu/
- 공식 GitHub: https://github.com/stanford-cs336
- YouTube 강의 재생목록: https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV

## 로컬 개발 환경 & 학습 문서
- **GPU:** NVIDIA GeForce RTX 2080 Ti (11GB VRAM, Turing `sm_75`)
- **OS:** Windows (초기 정리 및 문서화) + WSL2 Ubuntu (본격 구현, Triton/분산 학습)
- **12주 상세 학습 계획:** [docs/study-plan.md](docs/study-plan.md)
- **환경 세팅 가이드:** [docs/setup-wsl2-2080ti.md](docs/setup-wsl2-2080ti.md)
- **클라우드 GPU 활용 가이드:** [docs/cloud-gpu-guide.md](docs/cloud-gpu-guide.md)

## 저장소 구조
```text
cs336-study/
├── README.md                  # 전체 진도표 및 학습 로드맵
├── docs/
│   ├── study-plan.md          # 12주 주차별 상세 학습 계획 및 예산 가이드
│   ├── setup-wsl2-2080ti.md   # WSL2 + RTX 2080 Ti 환경 설정 가이드
│   └── cloud-gpu-guide.md     # 클라우드 GPU 플랫폼 비교 및 활용 전략
├── notes/                     # 강의별 필기 및 수식/개념 정리
│   ├── README.md
│   └── lec00-template.md
├── assignments/               # 과제별 구현 코드 및 회고
│   ├── README.md
│   ├── a1-basics/             # BPE, Transformer, 학습 루프, 디코딩
│   ├── a2-systems/            # 프로파일링, Triton FlashAttention, DDP
│   ├── a3-scaling/            # Scaling Laws 실험
│   ├── a4-data/               # 데이터 필터링 및 중복 제거
│   └── a5-alignment/          # SFT, DPO / RLHF / GRPO
└── experiments/               # 실험 결과 요약 표 및 벤치마크 로그
    └── README.md
```

## 진행률 체크리스트

### Step 0. 사전 준비
- [x] 학습 기록용 폴더 구조 생성 및 Git 초기화
- [ ] GitHub 원격 저장소 생성 및 첫 푸시
- [ ] WSL2 (Ubuntu) + `uv` + PyTorch + `pytest` 세팅

### Step 1. 강의 시청 및 노트 정리
- [ ] Lecture 01: Overview & Tokenization
- [ ] Lecture 02: PyTorch & Resource Accounting
- [ ] Lecture 03: Architectures & Hyperparameters
- [ ] Lecture 04: Mixture of Experts (MoE)
- [ ] Lecture 05: GPUs
- [ ] Lecture 06: Kernels & Triton
- [ ] Lecture 07: Parallelism (1)
- [ ] Lecture 08: Parallelism (2)
- [ ] Lecture 09: Scaling Laws (1)
- [ ] Lecture 10: Inference
- [ ] Lecture 11: Scaling Laws (2)
- [ ] Lecture 12: Evaluation
- [ ] Lecture 13: Data (1)
- [ ] Lecture 14: Data (2)
- [ ] Lecture 15: Alignment — SFT / RLHF
- [ ] Lecture 16: Alignment — RL (PPO / GRPO)
- [ ] Lecture 17: Alignment — Reasoning / 후속 토픽

> 강의 번호와 제목은 기수(Spring 2025 / 이후 개편)에 따라 조금씩 달라질 수 있으니 수강 중인 시점에 맞게 수정하세요.

### Step 2. 과제 (Assignments)
- [ ] **Assignment 1 (`a1-basics`)**: BPE 토크나이저, Transformer, AdamW, 학습 루프, TinyStories 학습
- [ ] **Assignment 2 (`a2-systems`)**: GPU 프로파일링, Triton FlashAttention, DDP/최적화
- [ ] **Assignment 3 (`a3-scaling`)**: FLOPs 예산 기반 Scaling Laws 실험
- [ ] **Assignment 4 (`a4-data`)**: 웹 데이터 정제, 품질 필터링, 중복 제거 파이프라인
- [ ] **Assignment 5 (`a5-alignment`)**: SFT 및 선호도 정렬 (DPO/RLHF/GRPO)

## 첫 커밋 & GitHub 연결 방법
```bash
git add .
git commit -m "chore: initialize cs336 study repository"
git branch -M main
git remote add origin https://github.com/<USERNAME>/cs336-study.git
git push -u origin main
```
