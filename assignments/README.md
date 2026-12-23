# Assignments

공식 과제 저장소(`https://github.com/stanford-cs336`)를 기준으로 구현 코드와 회고를 정리합니다.

| 폴더 | 공식 과제 | 핵심 내용 | RTX 2080 Ti (11GB) 활용 팁 |
| --- | --- | --- | --- |
| `a1-basics/` | `assignment1-basics` | BPE 토크나이저, Transformer, AdamW, 학습/디코딩 | 단위 테스트 및 TinyStories 학습까지 로컬에서 충분 (`fp16` 또는 `fp32` 사용) |
| `a2-systems/` | `assignment2-systems` | 프로파일링, Triton FlashAttention, DDP | WSL2 필수. 단일 GPU 프로파일링/작은 커널 테스트는 로컬 가능, 벤치마크/다중 GPU는 클라우드 GPU 권장 |
| `a3-scaling/` | `assignment3-scaling` | Scaling Laws 실험 | 소규모 실험 설계 후 API/예산 맞춰 실행 |
| `a4-data/` | `assignment4-data` | 데이터 필터링, 중복 제거 | CPU/디스크 여유 공간이 중요 (대용량 데이터는 `.gitignore` 대상) |
| `a5-alignment/` | `assignment5-alignment` | SFT, DPO/RLHF/GRPO | 소형 모델 실험은 양자화/소형 배치로 로컬 테스트 가능, 본격 학습은 클라우드 GPU 권장 |

> **Tip:** 공식 과제 레포를 그대로 내부에 중첩 `git clone` 하면 Git 서브모듈 문제가 생길 수 있으므로, 별도 폴더에 클론해서 작업한 뒤 내가 작성한 코드/노트/회고만 옮기거나 공식 레포의 `.git`을 제거하고 가져오는 방식을 추천합니다.
