# Stanford CS336 12주 학습 계획 (Study Plan)

- **목표:** Stanford CS336 (*Language Modeling from Scratch*) 전 강의를 완주하고, 5개 핵심 과제를 직접 구현·실험하여 **GitHub 포트폴리오**로 완성한다.
- **권장 페이스:** 주 10~15시간 기준 **12주 로드맵** (본인 일정에 따라 주차별 기간은 유연하게 늘리거나 줄여서 진행).
- **컴퓨팅 전략:**
  - **기본:** 로컬 PC (RTX 2080 Ti 11GB + WSL2 Ubuntu)
  - **보조/심화:** Lightning AI (무료 크레딧) → RunPod / Thunder Compute (A100·H100을 실험할 때만 단기 대여 후 즉시 종료)

---

## 핵심 운영 원칙

1. **구현 우선, 테스트 기반 검증:** 강의만 듣지 않고 매주 반드시 코드와 `pytest` 통과 커밋을 남긴다.
2. **기록 습관화:**
   - 강의 필기 → `notes/lecXX-*.md`
   - 과제 코드 및 회고 → `assignments/aX-*/`
   - 학습 결과(Loss, tokens/s, VRAM) → `experiments/README.md`
3. **비용 통제:** 클라우드 GPU는 코드를 로컬에서 완성·검증한 뒤 **실제 실행할 때만 켜고, 끝나면 즉시 Stop/Terminate**한다. (전체 12주 예상 예산: \$20~\$60 수준으로 충분히 통제 가능)

---

## 주차별 상세 로드맵

### Week 0: 환경 세팅 & GitHub 초기화 (2~3일)
- [ ] GitHub에 `cs336-study` 원격 저장소 생성 및 초기 폴더 구조 푸시
- [ ] Windows에 WSL2 (Ubuntu) 설치 및 `nvidia-smi`로 RTX 2080 Ti 인식 확인
- [ ] WSL2 홈 디렉터리(`~/cs336-study`)에 레포 클론 및 `uv`, PyTorch, `pytest` 동작 확인
- [ ] (선택) Weights & Biases(W&B) 및 Lightning AI 계정 생성
- **완료 기준:** `uv run python -c "import torch; print(torch.cuda.is_available())"`가 `True` 반환, 첫 `git push` 완료

---

### Phase 1. 바닥부터 LLM 만들기 (`Assignment 1: Basics`)

#### Week 1: 개요, 자원 계산 & BPE 토크나이저
- **강의:** Lecture 01 (Overview & Tokenization), Lecture 02 (PyTorch & Resource Accounting)
- **구현 (`a1-basics`):**
  - 공식 `stanford-cs336/assignment1-basics` 구조 파악
  - Byte-Pair Encoding (BPE) 토크나이저 학습 및 인코딩/디코딩 구현
  - 병목 프로파일링 및 속도 최적화
- **환경:** 로컬 RTX 2080 Ti / CPU (WSL2)
- **산출물:** `notes/lec01-*.md`, `notes/lec02-*.md`, BPE 단위 테스트 통과 커밋

#### Week 2: 모던 Transformer 아키텍처 구현
- **강의:** Lecture 03 (Architectures & Hyperparameters), Lecture 04 (Mixture of Experts)
- **구현 (`a1-basics`):**
  - `Linear`, `Embedding`, `RMSNorm`, `SwiGLU` 구현
  - `RoPE` (Rotary Positional Embedding), Scaled Dot-Product Attention, Causal Multi-Head Self-Attention 구현
  - Transformer Block 및 전체 Transformer LM 조립
- **환경:** 로컬 RTX 2080 Ti (WSL2)
- **산출물:** `notes/lec03-*.md`, `notes/lec04-*.md`, 모델 아키텍처 단위 테스트 전체 통과

#### Week 3: 옵티마이저, 학습 루프 & TinyStories 실제 학습
- **강의:** 복습 및 Assignment 1 디버깅
- **구현 (`a1-basics`):**
  - Cross-Entropy Loss, `AdamW`, Cosine Learning Rate Schedule, Gradient Clipping 구현
  - 데이터 로더, 체크포인팅, 텍스트 생성(Temperature, Top-p Sampling) 구현
  - **TinyStories 데이터셋으로 실제 언어 모델 학습** (`fp16` 또는 `fp32` 사용 — 2080 Ti 주의사항 참고)
- **환경:** 로컬 RTX 2080 Ti (필요 시 RunPod/Vast.ai RTX 4090 단기 대여)
- **산출물:** `assignments/a1-basics/` 회고, `experiments/README.md`에 Loss 곡선·생성 샘플·VRAM 기록

---

### Phase 2. GPU 시스템 최적화 & 분산 학습 (`Assignment 2: Systems`)

#### Week 4: GPU 아키텍처 & 프로파일링
- **강의:** Lecture 05 (GPUs), Lecture 06 (Kernels & Triton)
- **구현 (`a2-systems`):**
  - PyTorch Profiler / NVIDIA Nsight Systems를 이용한 연산·메모리 병목 측정
  - Mixed Precision (`fp16` / `bf16`) 및 `torch.compile` 성능 비교
- **환경:** 로컬 WSL2 (기본 프로파일링) + 클라우드 A100 단기 대여 (`bf16` 벤치마크)
- **산출물:** `notes/lec05-*.md`, `notes/lec06-*.md`, 모델 연산 병목 분석 노트

#### Week 5: Triton 커널 & FlashAttention 구현
- **강의:** Lecture 06 복습 및 FlashAttention 논문/수식 정리
- **구현 (`a2-systems`):**
  - Triton 기초 커널 작성 및 Tiling / SRAM 활용 이해
  - **FlashAttention-2 스타일 Forward / Backward** 구현 및 PyTorch 표준 Attention과 속도·메모리 비교
- **환경:** **RunPod 또는 Thunder Compute (A100 80GB / H100)** — 실험 시간만 대여
- **산출물:** FlashAttention 테스트 통과 커밋, 시퀀스 길이별 메모리/속도 벤치마크 표

#### Week 6: 분산 학습 (DDP & Optimizer State Sharding)
- **강의:** Lecture 07 (Parallelism 1), Lecture 08 (Parallelism 2)
- **구현 (`a2-systems`):**
  - `torch.distributed` (NCCL / Gloo) 통신 프리미티브 벤치마킹 (`all-reduce` 등)
  - Naive DDP → Bucketed/Overlapped DDP 구현
  - Optimizer State Sharding (ZeRO-1 스타일) 구현 및 메모리 절감 측정
- **환경:** 단일 GPU/CPU(Gloo)로 로직 검증 후, **RunPod 2~4x GPU 인스턴스**에서 짧은 시간 NCCL 벤치마크
- **산출물:** `notes/lec07-*.md`, `notes/lec08-*.md`, `assignments/a2-systems/` 회고

---

### Phase 3. 스케일링 법칙 & 데이터 엔지니어링 (`Assignment 3 & 4`)

#### Week 7: Scaling Laws & 추론(Inference) 최적화
- **강의:** Lecture 09 (Scaling Laws 1), Lecture 10 (Inference), Lecture 11 (Scaling Laws 2)
- **구현 (`a3-scaling`):**
  - Chinchilla 스타일 Scaling Laws 수식 정리
  - 주어진 FLOPs 예산 하에서 소규모 실험 설계 → IsoFLOPs 곡선 피팅 → 최적 모델 크기($N$)와 토큰 수($D$) 예측
- **환경:** 로컬 CPU/GPU (실험 분석 및 곡선 피팅)
- **산출물:** `notes/lec09~11`, `assignments/a3-scaling/` 스케일링 예측 리포트

#### Week 8: 모델 평가 & 웹 데이터 필터링 파이프라인
- **강의:** Lecture 12 (Evaluation), Lecture 13 (Data 1)
- **구현 (`a4-data`):**
  - Common Crawl(WARC/WET)에서 텍스트 추출
  - 언어 식별(fastText), 휴리스틱 품질 필터링, 유해 콘텐츠/PII 마스킹 파이프라인 구축
- **환경:** 로컬 WSL2 (디스크 여유 공간 확보, 대용량 데이터는 `.gitignore` 유지)
- **산출물:** `notes/lec12-*.md`, `notes/lec13-*.md`, 데이터 필터링 모듈 및 단위 테스트

#### Week 9: 데이터 중복 제거 & 정제 효과 검증
- **강의:** Lecture 14 (Data 2)
- **구현 (`a4-data`):**
  - Exact Line Deduplication 및 MinHash + LSH 기반 Fuzzy Deduplication 구현
  - 필터링된 데이터셋으로 소형 언어 모델을 학습시켜 데이터 품질 개선 효과(Validation Loss / Downstream) 검증
- **환경:** 로컬 RTX 2080 Ti 또는 클라우드 GPU 단기 대여
- **산출물:** `notes/lec14-*.md`, `assignments/a4-data/` 회고 및 필터링 전후 비교 표

---

### Phase 4. 포스트 트레이닝 / 정렬 (`Assignment 5: Alignment`)

#### Week 10: Supervised Fine-Tuning (SFT) & 평가
- **강의:** Lecture 15 (Alignment — SFT / RLHF)
- **구현 (`a5-alignment`):**
  - Instruction Following / Reasoning 데이터셋 포맷팅 및 SFT 학습 루프 구현
  - 제로샷/퓨샷 평가 하네스(예: GSM8K, MMLU 등) 구현 및 베이스라인 측정
- **환경:** RunPod / Thunder Compute (A100 80GB 단기 대여)
- **산출물:** `notes/lec15-*.md`, SFT 베이스라인 성능 기록

#### Week 11: 선호도 정렬 (DPO / RL / GRPO)
- **강의:** Lecture 16 (Alignment — RL / PPO / GRPO), Lecture 17 (Reasoning / 후속 토픽)
- **구현 (`a5-alignment`):**
  - DPO 또는 GRPO/RL 기반 정렬 알고리즘 구현
  - SFT 모델 대비 정렬 후 모델의 벤치마크 점수 및 정성적 출력 변화 비교
- **환경:** RunPod / Thunder Compute (A100 80GB / H100 단기 대여)
- **산출물:** `notes/lec16~17`, `assignments/a5-alignment/` 회고 및 실험 비교 표

---

### Phase 5. 마무리 & 포트폴리오화

#### Week 12: 총정리 및 GitHub 레포 완성
- [ ] `README.md` 전체 체크리스트 완료 처리 및 핵심 실험 결과 요약 추가
- [ ] `experiments/` 주요 Loss 곡선·벤치마크 표·트러블슈팅 기록 정리
- [ ] 전체 완주 회고글 1편 작성 (`docs/retrospective.md` 또는 기술 블로그 연동)
- [ ] 불필요한 임시 파일 점검 후 최종 `git push`

---

## 추천 주간 루틴 & Git 커밋 규칙

### 주간 루틴 예시 (주 12시간 기준)
- **월~화 (3시간):** 해당 주차 강의 1~2편 시청 + `notes/` 마크다운 정리
- **수~금 (5시간):** 로컬 환경에서 과제 핵심 모듈 구현 + `pytest` 단위 테스트 통과
- **토~일 (4시간):** 실제 학습/벤치마크 실행(로컬 또는 클라우드 GPU 단기 대여) + `experiments/` 기록 + 주간 회고 커밋

### Git 커밋 컨벤션
- `notes: add lecture 01 tokenization summary`
- `feat(a1): implement BPE tokenizer training and encoding`
- `fix(a1): resolve fp16 overflow in attention softmax on 2080ti`
- `exp(a1): log TinyStories 17M baseline training results`
- `docs: update weekly progress in README`

---

## 예상 클라우드 GPU 예산 가이드 (선택적 사용)

| 구간 | 로컬 (RTX 2080 Ti) 활용 | 클라우드 GPU 사용 시점 | 예상 비용 |
| --- | --- | --- | --- |
| Week 1~3 (A1) | 90~100% 로컬 처리 | 더 빠른 TinyStories 학습 원할 때만 (4090, 2~5시간) | \$0 ~ \$3 |
| Week 4~6 (A2) | 프로파일링·코드 작성 로컬 | FlashAttention(`bf16`)·다중 GPU DDP (A100, 5~10시간) | \$8 ~ \$18 |
| Week 7~9 (A3~A4) | 90% 로컬 처리 | 정제 데이터 학습 검증 (4090/A100, 2~4시간) | \$2 ~ \$6 |
| Week 10~11 (A5) | 코드·평가 스크립트 로컬 | SFT·DPO/GRPO 학습 (A100, 6~12시간) | \$10 ~ \$20 |
| **합계** | | | **약 \$20 ~ \$47** |
