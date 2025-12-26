## Contextual Multi-armed Bandit: Pseudo-code

아래는 **선형 보상(Linear reward)** 가정 하의 대표적인 컨텍스트 밴딧 알고리즘(예: LinUCB, Linear Thompson Sampling)의 공통 흐름과, 각 알고리즘별 핵심 업데이트를 pseudo-code로 정리한 것입니다.

### 문제 설정(선형 컨텍스트 밴딧)

- **입력**: 매 시점 \(t=1,\dots,T\)에 컨텍스트 \(x_t \in \mathbb{R}^d\)
- **행동(팔)**: \(a \in \{1,\dots,K\}\)
- **보상 모형(예시)**: \(r_t = x_t^\top \theta_{a_t} + \epsilon_t\), \(\epsilon_t \sim \mathcal{N}(0,\sigma^2)\)
- **목표**: 누적 regret 최소화  
  \(\text{Regret}(T)=\sum_{t=1}^T \left(\max_a x_t^\top \theta_a - x_t^\top \theta_{a_t}\right)\)

---

### 공통 루프(알고리즘 뼈대)

```text
입력: 팔 개수 K, 차원 d, horizon T
초기화: 각 팔 a에 대해 추정기 상태(예: A_a, b_a 또는 사후분포 파라미터)

for t = 1..T:
  컨텍스트 x_t 관측
  for a = 1..K:
    a의 점수 score[a] 계산 (UCB 혹은 샘플링 기반)
  a_t = argmax_a score[a]
  보상 r_t 관측
  선택한 팔 a_t의 추정기 상태 업데이트
end
```

---

### LinUCB (Disjoint 모델) pseudo-code

각 팔마다 별도의 선형모형을 두고, UCB(상한 신뢰구간)로 탐색을 수행합니다.

```text
하이퍼파라미터: 정규화 λ>0, 탐색계수 α>0
초기화 (각 팔 a):
  A_a = λ I_d
  b_a = 0_d

for t = 1..T:
  x_t 관측
  for a = 1..K:
    θ̂_a = A_a^{-1} b_a
    s_a = sqrt( x_t^T A_a^{-1} x_t )
    p_a = x_t^T θ̂_a + α s_a
  a_t = argmax_a p_a
  r_t 관측
  A_{a_t} = A_{a_t} + x_t x_t^T
  b_{a_t} = b_{a_t} + r_t x_t
end
```

---

### Linear Thompson Sampling (Disjoint) pseudo-code

각 팔의 선형모형 파라미터에 대한 가우시안 사후분포에서 샘플링하여 행동을 선택합니다.

```text
하이퍼파라미터: 정규화 λ>0, 샘플링 스케일 v>0
초기화 (각 팔 a):
  A_a = λ I_d
  b_a = 0_d

for t = 1..T:
  x_t 관측
  for a = 1..K:
    θ̂_a = A_a^{-1} b_a
    Σ_a = v^2 A_a^{-1}
    θ~_a ~ Normal(θ̂_a, Σ_a)
    p_a = x_t^T θ~_a
  a_t = argmax_a p_a
  r_t 관측
  A_{a_t} = A_{a_t} + x_t x_t^T
  b_{a_t} = b_{a_t} + r_t x_t
end
```

---

## 시뮬레이션 코드

이 저장소에는 위 알고리즘을 **선형-가우시안 환경**에서 비교하는 간단한 시뮬레이터가 포함되어 있습니다.

- 실행:

```bash
python3 contextual_bandit_sim.py --algo linucb --T 2000 --K 5 --d 10 --runs 50
python3 contextual_bandit_sim.py --algo thompson --T 2000 --K 5 --d 10 --runs 50
```

