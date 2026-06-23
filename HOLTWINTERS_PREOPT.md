# Holt-Winters 优化前操作清单（Go 实现指南）

本文档梳理了 Python statsmodels `ExponentialSmoothing`（[model.py](../statsmodels/tsa/holtwinters/model.py)）
在调用 `scipy.optimize.minimize`（底层也是 Fortran L-BFGS-B）**之前**所做的所有工作。
你的 `go-lbfgsb` 项目只封装了 L-BFGS-B 算法本身——**以下全部内容都需要在 Go 侧自己实现**。

---

## 目录

1. [整体流程概览](#1-整体流程概览)
2. [数据预处理](#2-数据预处理)
3. [初始值计算](#3-初始值计算)
4. [参数选择掩码](#4-参数选择掩码)
5. [边界构建与交叉约束](#5-边界构建与交叉约束)
6. [参数空间变换](#6-参数空间变换)
7. [暴力网格搜索（起始点）](#7-暴力网格搜索起始点)
8. [目标函数（9 种模型变体）](#8-目标函数9-种模型变体)
9. [优化调用架构](#9-优化调用架构)
10. [后处理：SSE/AIC/BIC/AICc/预测](#10-后处理sseaicbicaicc预测)
11. [Go go-lbfgsb 提供什么 vs 你需要什么](#11-go-go-lbfgsb-提供什么-vs-你需要什么)

---

## 1. 整体流程概览

```
原始数据 y
  │
  ├─► Box-Cox 变换（可选）                         §2
  │
  ├─► 计算初始值 l0, b0, s0                        §3
  │
  ├─► 构建参数选择掩码 sel[6+m]                     §4
  │
  ├─► 构建边界 bounds + 交叉约束检查                §5
  │
  ├─► 暴力网格搜索找好的起始点（可选）               §7
  │
  ├─► 参数空间变换：约束 → 无约束                    §6
  │
  ├─► 调用 L-BFGS-B 优化目标函数（9种之一）          §8 ← 这里用到 go-lbfgsb
  │
  ├─► 参数空间逆变换：无约束 → 约束                  §6
  │
  ├─► 计算拟合值、残差、SSE                          §10
  │
  ├─► 计算 AIC / AICc / BIC                         §10
  │
  └─► 预测（可选）                                   §10
```

---

## 2. 数据预处理

### 2.1 数据校验

```go
// 参考 model.py:229-231
func ValidateEndog(y []float64) error {
    if len(y) == 0 {
        return errors.New("endog must be non-empty")
    }
    // 乘法模型要求数据全正
    if trend == "mul" || seasonal == "mul" {
        for _, v := range y {
            if v <= 0 {
                return errors.New("endog must be strictly positive for multiplicative components")
            }
        }
    }
    return nil
}
```

### 2.2 Box-Cox 变换（可选）

> 参考 model.py:325-336 `_boxcox()`

| mode | 行为 |
|------|------|
| `false` / `nil` | 不变换，`lambda = NaN` |
| `true` | 用 `scipy.stats.boxcox` 同时估计 lambda 并变换 |
| `"log"` | 固定 `lambda = 0`（即 `log(y)`） |
| `float` | 固定给定的 lambda 值做 Box-Cox |

**Go 侧需要实现**：
- Box-Cox 变换：`y_transformed = (y^lambda - 1) / lambda`（`lambda != 0`），或 `log(y)`（`lambda == 0`）
- 逆变换（预测时需要）：`inv_boxcox(y, lambda)`
- 如果 `lambda` 需要自动估计，还要实现对数似然最大化搜索

### 2.3 seasonal_periods 推断

```go
// 参考 model.py:254-266
// 需要从数据频率自动推断 m（例如季度 m=4，周度 m=7）
// 如果不提供 freq，用户必须手动指定 seasonal_periods
```

---

## 3. 初始值计算

> 参考 model.py:1161-1232 `initial_values()`

根据 `initialization_method` 不同，有 4 种方案。**最需要实现的是 `heuristic`**。

### 3.1 方法一览

| 方法 | 说明 | 复杂度 |
|------|------|--------|
| `known` | 用户直接提供 l0, b0, s0 | 无 |
| `legacy-heuristic` | statsmodels 0.11 旧兼容逻辑 | 低 |
| `heuristic` | 使用 statsmodels 的 `_initialization_heuristic` | 中 |
| `estimated` | 把初始值也作为优化参数一起估计 | 高 |
| `simple` | 简化启发式（数据量少时回退） | 低 |

### 3.2 简单初始化

```go
// 参考 model.py:430-438 _initialize_simple()
// 对应 ets.py 中的 _initialization_simple()
func InitializeSimple(y []float64, hasTrend, hasSeasonal bool, seasonPeriod int) (l0, b0 float64, s0 []float64) {
    l0 = y[0]
    if hasTrend {
        // 简单差分或比率
        if trend == "mul" {
            b0 = y[1] / y[0]
        } else {
            b0 = y[1] - y[0]
        }
    }
    if hasSeasonal {
        s0 = make([]float64, seasonPeriod)
        if seasonal == "mul" {
            for i := 0; i < seasonPeriod; i++ {
                s0[i] = y[i] / l0
            }
        } else {
            for i := 0; i < seasonPeriod; i++ {
                s0[i] = y[i] - l0
            }
        }
    }
    return
}
```

### 3.3 启发式初始化（无季节 + 有趋势）

```go
// 参考 model.py:1221-1230
// 无季节性时很简单：
//   l0 = y[0]
//   b0 = y[1] - y[0]   (additive trend)
//   b0 = y[1] / y[0]   (multiplicative trend)
//   s0 = []
```

### 3.4 启发式初始化（有季节性）

```go
// 参考 model.py:1211-1220
// 有季节性时：
//   l0 = mean(y[0], y[m], y[2m], ...)  即取每个周期第一个点的均值
//   b0 = (lead - lag) / m 的平均值（additive）或指数平均（multiplicative）
//     其中 lead  = y[m:2m], lag = y[0:m]
//   s0 = y[:m] - l0 (additive) 或 y[:m] / l0 (multiplicative)
```

**⚠️ 如果要完整支持 `estimated` 初始化方法**，还需要把这些初始值也作为优化参数，这会增加 `1 + 1 + m` 个维度到优化问题上。

---

## 4. 参数选择掩码

> 参考 model.py:780-790

`sel` 是一个 `bool` 数组，表示**哪些参数需要优化**。固定长度的参数向量 `p[6+m]`：

```
p[0] = alpha        (smoothing_level)
p[1] = beta         (smoothing_trend)
p[2] = gamma        (smoothing_seasonal)
p[3] = l0           (initial_level)
p[4] = b0           (initial_trend)
p[5] = phi          (damping_trend)
p[6..5+m] = s0[...] (initial_seasonal, m 个)
```

### 4.1 sel 构建规则

```go
sel := make([]bool, 6+m)
sel[0] = alpha == nil                    // smoothing_level 未指定→需优化
sel[1] = hasTrend && beta == nil         // 有趋势且未固定→需优化
sel[2] = hasSeasonal && gamma == nil     // 有季节且未固定→需优化
sel[3] = estimateLevel                   // 是否估计 initial_level
sel[4] = estimateTrend                   // 是否估计 initial_trend
sel[5] = dampedTrend && phi == nil       // 有阻尼且未固定→需优化
sel[6:] = [hasSeasonal && estimateSeasonal] * m  // 是否估计初始季节分量
```

### 4.2 fix_params 机制

```go
// 参考 model.py:338-405, 632-657 _update_for_fixed()
// 用户可以通过 fix_params() 锁定某些参数值
// 需要从 sel 中移除被固定的参数，并用固定值替换默认初始值
```

### 4.3 优化参数数量

```
n_params_to_optimize = sum(sel)  // 可能为 0~6+m
```

实际传给 L-BFGS-B 的向量长度是 `sum(sel)`，需要在**每轮目标函数调用时**从紧凑向量 `x` 映射回完整参数 `p`。

---

## 5. 边界构建与交叉约束

> 参考 model.py:659-707 `_construct_bounds()`

### 5.1 默认边界

```
p[0] alpha:  (0.0, 1.0)
p[1] beta:   (0.0, 1.0)
p[2] gamma:  (0.0, 1.0)
p[3] l0:     (lb, +inf)   // multiplicative 时 lb=0，否则 lb=-inf
p[4] b0:     (lb, +inf)   // multiplicative trend 时 lb=0，否则 lb=-inf
p[5] phi:    (0.8, 0.995)
p[6..]: s0:  (lb, +inf)   // multiplicative seasonal 时 lb=0，否则 lb=-inf
```

### 5.2 交叉约束（**这是关键逻辑，SciPy 原生不支持**）

L-BFGS-B 只支持独立 box bounds `lb_i <= x_i <= ub_i`，但 Holt-Winters 有**交叉约束**：

| 约束 | 含义 |
|------|------|
| `beta <= alpha` | 趋势平滑参数不能超过水平平滑参数 |
| `gamma <= 1 - alpha` | 季节平滑参数不能超过 `1-alpha` |

```go
// 参考 model.py:529-540 _check_bound_feasibility()
// 必须在构建 bounds 时就确保可行性
if bounds[1][1] > alpha {         // beta 上界不能超过当前 alpha
    bounds[1] = [bounds[1][0], alpha]
}
if bounds[2][1] > (1 - alpha) {   // gamma 上界不能超过 1-alpha
    bounds[2] = [bounds[2][0], 1 - alpha]
}
```

**⚠️ 问题**：在优化过程中 `alpha` 会变化（L-BFGS-B 在无约束空间搜索），所以这些交叉约束**不能**直接在 box bounds 层面表达。

**statsmodels 的解决方案**：把 alpha/beta/gamma 变换到 [0,1] 无约束空间后，通过这些参数变换函数来隐式处理约束（见 [§6](#6-参数空间变换)）。

### 5.3 用户自定义边界覆盖

```go
// 参考 model.py:672-675
// 用户可通过参数 bounds 覆盖默认值
// 例如 bounds = {"smoothing_level": (0.1, 0.9)}
for i, name := range orderedNames {
    if userBound, ok := userBounds[name]; ok {
        bounds[i] = userBound
    }
}
```

---

## 6. 参数空间变换

> 参考 _exponential_smoothers.pyx:90-126 `to_restricted`、_smoothers.py:107-140 `to_unrestricted`

这是所有优化前操作中**最关键的部分**。

L-BFGS-B 的 box bounds 只能限制独立变量 `lb <= x <= ub`，但 Holt-Winters 需要 `beta<=alpha` 和 `gamma<=1-alpha`。statsmodels 通过对 `alpha/beta/gamma` 做**线性重缩放**来间接满足约束。

### 6.1 无约束 → 约束空间（优化后还原）

```python
# to_restricted — 参考 _smoothers.py:68-104
# 输入：a,b,g ∈ (0,1)，纯数字无单位
# 输出：满足 bounds 和交叉约束的真实参数
def to_restricted(p, sel, bounds):
    a, b, g = p[:3]
    if sel[0]:
        lb = max(LOWER_BOUND, bounds[0,0])  # LOWER_BOUND ≈ 1.49e-8
        ub = min(1 - LOWER_BOUND, bounds[0,1])
        a = lb + a * (ub - lb)              # a 缩放到 (lb, ub)
    if sel[1]:
        lb = bounds[1,0]
        ub = min(a, bounds[1,1])            # 上界由 alpha 决定！
        b = lb + b * (ub - lb)
    if sel[2]:
        lb = bounds[2,0]
        ub = min(1.0 - a, bounds[2,1])      # 上界由 1-alpha 决定！
        g = lb + g * (ub - lb)
    return a, b, g
```

**Go 实现**：
```go
func ToRestricted(p []float64, sel []bool, bounds [][2]float64) (a, b, g float64) {
    const lowerBound = 1.49e-8  // sqrt(epsilon)
    a, b, g = p[0], p[1], p[2]
    if sel[0] {
        lb := math.Max(lowerBound, bounds[0][0])
        ub := math.Min(1.0-lowerBound, bounds[0][1])
        a = lb + a*(ub-lb)
    }
    if sel[1] {
        lb := bounds[1][0]
        ub := math.Min(a, bounds[1][1])
        b = lb + b*(ub-lb)
    }
    if sel[2] {
        lb := bounds[2][0]
        ub := math.Min(1.0-a, bounds[2][1])
        g = lb + g*(ub-lb)
    }
    return
}
```

### 6.2 约束 → 无约束空间（优化前准备）

```python
# to_unrestricted — 参考 _smoothers.py:107-140
# 输入：真实参数
# 输出：∈ (0,1)，送入 L-BFGS-B
def to_unrestricted(p, sel, bounds):
    a, b, g = p[:3]
    if sel[0]:
        lb = max(LOWER_BOUND, bounds[0,0])
        ub = min(1 - LOWER_BOUND, bounds[0,1])
        a = (a - lb) / (ub - lb)
    if sel[1]:
        lb = bounds[1,0]
        ub = min(p[0], bounds[1,1])        # 注意用原始 p[0]，不是变换后的 a
        b = (b - lb) / (ub - lb)
    if sel[2]:
        lb = bounds[2,0]
        ub = min(1.0 - p[0], bounds[2,1])  # 同上
        g = (g - lb) / (ub - lb)
    return a, b, g
```

**⚠️ 关键细节**：`to_unrestricted` 中 beta/gamma 的 `ub` 用的是**原始 p[0]**（变换前的 alpha），不是变换后的 a。这是故意的——先基于原始 alpha 计算上界，再把 beta/gamma 映射进去。

### 6.3 优化循环中的使用方式

```
优化开始前：
  紧凑参数 x (长度 = sum(sel))
    ↓
  展开到完整参数 p[6+m]（sel 标记的位置填入 x）
    ↓
  p[:3] = to_unrestricted(p, sel, bounds)   ← 真实参数→(0,1)
    ↓
  取 x = p[sel]                              ← 提取紧凑向量
    ↓
  传入 L-BFGS-B（无约束空间内优化）

目标函数每次调用时（在目标函数内部）：
  紧凑向量 x (L-BFGS-B 提供)
    ↓
  展开到 p[sel] = x
    ↓
  to_restricted(p, sel, bounds)              ← (0,1)→真实参数
    ↓
  用真实参数计算指数平滑残差 → 返回 SSE
```

---

## 7. 暴力网格搜索（起始点）

> 参考 model.py:543-617 `_setup_brute()`、model.py:720-746 `_get_starting_values()`

在真正跑 L-BFGS-B 之前，statsmodels 可以先用**网格搜索**找一个好的起始点（默认 `use_brute=True`）。

### 7.1 什么时候做暴力搜索

```python
if start_params is None and use_brute and np.any(sel[:3]):
    # 只在 alpha/beta/gamma 至少有一个需要优化时才做
```

### 7.2 网格构造逻辑

```go
// 参考 model.py:543-617
// 关键约束：
//   - 总点数 ≈ 87 / sum(sel[:3])  即参数越少，每个参数上点数越多
//   - 始终遵守 beta <= alpha, gamma <= 1 - alpha
//   - 边距：从 bounds ± 0.5% step 开始

func SetupBrute(sel []bool, bounds [][3]float64, alpha float64) [][]float64 {
    ns := 87 / (boolToInt(sel[0]) + boolToInt(sel[1]) + boolToInt(sel[2]))
    // ... 分 4 种情况：
    // 1. sel[0]=false (alpha固定) → 简单 meshgrid
    // 2. sel[0]=true, sel[1]=false, sel[2]=false → 只有 alpha，单维 linspace
    // 3. sel[0]=true, sel[1]=true, sel[2]=true → 三维组合，每点生成不同密度的网格
    // 4. sel[0]=true, 只有一个辅助参数 → 二维组合
    //
    // 对每个 alpha 值：
    //   beta  的可用空间 = [b_lb, min(b_ub, alpha)]
    //   gamma 的可用空间 = [g_lb, min(g_ub, 1-alpha)]
    //   beta  点数 ∝ sqrt(alpha) * ns
    //   gamma 点数 ∝ sqrt(1-alpha) * ns
}
```

### 7.3 网格搜索执行

```go
// 伪代码，参考 model.py:731-739
bestVal := math.Inf(1)
var bestParams []float64
for _, point := range gridPoints {
    val := objectiveFunction(point)   // SSE
    if val < bestVal {
        bestVal = val
        bestParams = point
    }
}
// 用 bestParams 作为 L-BFGS-B 的起始点
```

---

## 8. 目标函数（9 种模型变体）

> 参考 _exponential_smoothers.pyx（Cython 实现）和 _smoothers.py（纯 Python 回退）

### 8.1 模型映射

| trend | seasonal | Cython 函数 | Python 回退 |
|-------|----------|-------------|-------------|
| None  | None     | `holt__` | `holt__` |
| "mul" | None     | `holt_mul_dam` | `holt_mul_dam` |
| "add" | None     | `holt_add_dam` | `holt_add_dam` |
| None  | "add"    | `holt_win__add` | `holt_win__add` |
| None  | "mul"    | `holt_win__mul` | `holt_win__mul` |
| "add" | "add"    | `holt_win_add_add_dam` | `holt_win_add_add_dam` |
| "add" | "mul"    | `holt_win_add_mul_dam` | `holt_win_add_mul_dam` |
| "mul" | "mul"    | `holt_win_mul_mul_dam` | `holt_win_mul_mul_dam` |
| "mul" | "add"    | `holt_win_mul_add_dam` | `holt_win_mul_add_dam` |

### 8.2 目标函数签名

所有目标函数的接口相同：

```go
// 输入：紧凑参数向量 x（长度=sum(sel)，值在 (0,1) 无约束空间）
// 输出：残差向量 err[0..n-1]，然后优化器最小化 err·err = SSE
type SmoothingFunc func(x []float64, args *HoltWintersArgs) []float64
```

### 8.3 目标函数内部结构（以 Additive + Additive + Damped + Additive Seasonal 为例）

```go
// 参考 _exponential_smoothers.pyx:276-303 holt_win_add_add_dam()
func HoltWinAddAddDam(x []float64, args *HoltWintersArgs) []float64 {
    // 1. 展开紧凑参数到完整向量
    idx := 0
    for i, sel := range args.Xi {
        if sel {
            args.P[i] = x[idx]
            idx++
        }
    }
    // 2. 参数逆变换（无约束空间→真实约束参数）
    if args.Transform {
        alpha, beta, gamma = toRestricted(args.P, args.Xi, args.Bounds)
    }
    // 3. 取初始值
    l0, b0, phi := args.P[3], args.P[4], args.P[5]
    s0 := args.P[6:]
    // 4. 预计算
    alphac := 1 - alpha
    betac := 1 - beta
    gammac := 1 - gamma
    // 5. 指数平滑递推（n 步）
    lvl[0] = l0
    b[0] = b0
    s[:m] = s0
    err[0] = y[0] - (l0 + phi*b0 + s0)
    for i := 1; i < n; i++ {
        lvl[i] = alpha*y[i-1] - alpha*s[i-1] + alphac*(lvl[i-1] + phi*b[i-1])
        b[i]   = beta*(lvl[i]-lvl[i-1]) + betac*phi*b[i-1]
        s[i+m-1] = gamma*y[i-1] - gamma*(lvl[i-1]+phi*b[i-1]) + gammac*s[i-1]
        err[i] = y[i] - (lvl[i] + phi*b[i] + s[i])
    }
    return err  // 残差向量
}
```

### 8.4 9 种模型的递推公式

所有公式使用以下符号：
- `y[t]` 观测值，`l[t]` 水平，`b[t]` 趋势，`s[t]` 季节，`m` 周期
- `α` alpha，`β` beta，`γ` gamma，`φ` phi（阻尼）
- `α*` = 1-α，`β*` = 1-β，`γ*` = 1-γ

#### (None, None) — Simple Exponential Smoothing

```
err[t] = y[t] - l[t]
l[t]   = α·y[t-1] + α*·l[t-1]
```

#### (A, None) & (Ad, None) — Additive Trend / Additive Damped

```
err[t] = y[t] - (l[t] + φ·b[t])
l[t]   = α·y[t-1] + α*·(l[t-1] + φ·b[t-1])
b[t]   = β·(l[t] - l[t-1]) + β*·φ·b[t-1]
```

#### (M, None) & (Md, None) — Multiplicative Trend / Multiplicative Damped

```
err[t] = y[t] - l[t]·b[t]^φ
l[t]   = α·y[t-1] + α*·(l[t-1]·b[t-1]^φ)
b[t]   = β·(l[t]/l[t-1]) + β*·b[t-1]^φ
```

#### (None, A) — Additive Seasonal（无趋势）

```
err[t]     = y[t] - (l[t] + s[t])
l[t]       = α·y[t-1] - α·s[t-1] + α*·l[t-1]
s[t+m-1]   = γ·y[t-1] - γ·l[t-1] + γ*·s[t-1]
```

#### (None, M) — Multiplicative Seasonal（无趋势）

```
err[t]     = y[t] - l[t]·s[t]
l[t]       = α·y[t-1]/s[t-1] + α*·l[t-1]
s[t+m-1]   = γ·y[t-1]/l[t-1] + γ*·s[t-1]
```

#### (A, A) & (Ad, A) — Additive Trend + Additive Seasonal

```
err[t]     = y[t] - (l[t] + φ·b[t] + s[t])
l[t]       = α·y[t-1] - α·s[t-1] + α*·(l[t-1] + φ·b[t-1])
b[t]       = β·(l[t]-l[t-1]) + β*·φ·b[t-1]
s[t+m-1]   = γ·y[t-1] - γ·(l[t-1]+φ·b[t-1]) + γ*·s[t-1]
```

#### (A, M) & (Ad, M) — Additive Trend + Multiplicative Seasonal

```
err[t]     = y[t] - (l[t] + φ·b[t])·s[t]
l[t]       = α·y[t-1]/s[t-1] + α*·(l[t-1] + φ·b[t-1])
b[t]       = β·(l[t]-l[t-1]) + β*·φ·b[t-1]
s[t+m-1]   = γ·y[t-1]/(l[t-1]+φ·b[t-1]) + γ*·s[t-1]
```

#### (M, M) & (Md, M) — Multiplicative Trend + Multiplicative Seasonal

```
err[t]     = y[t] - l[t]·b[t]^φ·s[t]
l[t]       = α·y[t-1]/s[t-1] + α*·(l[t-1]·b[t-1]^φ)
b[t]       = β·(l[t]/l[t-1]) + β*·b[t-1]^φ
s[t+m-1]   = γ·y[t-1]/(l[t-1]·b[t-1]^φ) + γ*·s[t-1]
```

#### (M, A) & (Md, A) — Multiplicative Trend + Additive Seasonal

```
err[t]     = y[t] - (l[t]·φ·b[t] + s[t])
l[t]       = α·y[t-1] - α·s[t-1] + α*·(l[t-1]·b[t-1]^φ)
b[t]       = β·(l[t]/l[t-1]) + β*·b[t-1]^φ
s[t+m-1]   = γ·y[t-1] - γ·(l[t-1]·b[t-1]^φ) + γ*·s[t-1]
```

> ⚠️ **注意** (M, Ad) 模型中 phi 的传递方式：趋势用 `b^φ`，但 level 更新和预报时 l 和 phi*b 的交互因趋势类型而异。详见 [Cython 源码](_exponential_smoothers.pyx:422-450)。

---

## 9. 优化调用架构

### 9.1 目标函数包装器

statsmodels 用 SSE = `err·err` 作为优化目标：

```go
// 参考 model.py:81-88
func OptWrapper(f SmoothingFunc) func([]float64, *HoltWintersArgs) float64 {
    return func(x []float64, args *HoltWintersArgs) float64 {
        err := f(x, args)
        var sse float64
        for _, e := range err {
            sse += e * e
        }
        return sse
    }
}
```

### 9.2 L-BFGS-B 调用

```go
// 直接使用你已有的 go-lbfgsb 接口
func Optimize(params []float64, sel []bool, bounds [][2]float64,
              objective func([]float64) float64,
              gradient func([]float64) []float64) ([]float64, error) {

    // 只提取 sel=true 的参数
    var initial []float64
    for i, s := range sel {
        if s {
            initial = append(initial, params[i])
        }
    }

    // 构建边界（只取 sel=true 的对应边界）
    var relevantBounds [][2]float64
    for i, s := range sel {
        if s {
            relevantBounds = append(relevantBounds, bounds[i])
        }
    }

    // 创建 solver
    solver := lbfgsb.New(len(initial))
    solver.SetBounds(relevantBounds)
    solver.SetFTolerance(1e-6)
    solver.SetGTolerance(1e-6)

    // 运行优化
    minimum, status := solver.Minimize(
        lbfgsb.GeneralObjectiveFunction{
            Function: objective,
            Gradient: gradient,  // 你需要提供解析梯度！
        },
        initial,
    )

    if status.Code != lbfgsb.SUCCESS {
        return nil, fmt.Errorf("optimization failed: %v", status)
    }

    return minimum.X, nil
}
```

### 9.3 ⚠️ 梯度计算

**Python statsmodels 不使用解析梯度**——它依赖 `scipy.optimize.minimize(method="L-BFGS-B")` 内置的有限差分近似。但 **go-lbfgsb 需要你显式提供梯度**。

选项：
1. **手动实现所有 9 种模型的解析梯度**（正确但工作量极大）
2. **实现有限差分梯度**（简单但每步需要 `n+1` 次函数求值）

```go
// 有限差分梯度（简单方案）
func FiniteDifferenceGradient(f func([]float64) float64, x []float64) []float64 {
    grad := make([]float64, len(x))
    h := 1e-8
    for i := range x {
        orig := x[i]
        x[i] = orig + h
        fplus := f(x)
        x[i] = orig - h
        fminus := f(x)
        grad[i] = (fplus - fminus) / (2 * h)
        x[i] = orig
    }
    return grad
}
```

### 9.4 Compact ↔ Full 参数映射

优化器操作的紧凑向量 `x`（长度 `sum(sel)`）需要和目标函数内部的全参向量 `p`（长度 `6+m`）互相转换。

```go
// 紧凑 → 完整
func Expand(x []float64, p []float64, sel []bool) {
    idx := 0
    for i := range p {
        if sel[i] {
            p[i] = x[idx]
            idx++
        }
    }
}

// 完整 → 紧凑
func Compact(p []float64, sel []bool) []float64 {
    x := make([]float64, 0, countTrue(sel))
    for i, s := range sel {
        if s {
            x = append(x, p[i])
        }
    }
    return x
}
```

---

## 10. 后处理：SSE/AIC/BIC/AICc/预测

> 参考 model.py:1236-1453 `_predict()`

优化完成后，需要：

### 10.1 用最终参数跑完整递推

```go
// 用优化后的参数重新跑一遍完整的指数平滑递推
// 产出：fitted values, level, trend, seasonal, residuals
type FitResult struct {
    Fitted    []float64  // 拟合值
    Level     []float64  // 水平序列
    Trend     []float64  // 趋势序列
    Seasonal  []float64  // 季节序列
    Residuals []float64  // 残差
    SSE       float64
    AIC       float64
    AICc      float64
    BIC       float64
}
```

### 10.2 信息准则

```go
n := float64(len(y))
k := m*hasSeasonal + 2*hasTrend + 2 + 1*damped  // 参数个数
sse := residuals.T @ residuals

aic  = n * math.Log(sse/n) + k*2
bic  = n * math.Log(sse/n) + k*math.Log(n)

dof := n - k - 3
if dof > 0 {
    aicc = aic + (2*(k+2)*(k+3))/dof
} else {
    aicc = math.Inf(1)
}
```

### 10.3 去偏

```go
// 参考 model.py:1391
if removeBias {
    meanResid := mean(residuals)
    for i := range fitted {
        fitted[i] += meanResid
    }
}
```

### 10.4 Box-Cox 逆变换

```go
// 如果用了 Box-Cox，预测值需要逆变换回原始尺度
for i := range fitted {
    fitted[i] = InvBoxCox(fitted[i], lambda)
}
```

---

## 11. Go go-lbfgsb 提供什么 vs 你需要什么

### go-lbfgsb 已有的（不需要重新实现）

| 功能 | 状态 |
|------|------|
| Fortran L-BFGS-B 算法 | ✅ 已封装 |
| Box bounds `lb <= x <= ub` | ✅ 通过 `SetBounds()` |
| 容差设置 `fTolerance`, `gTolerance` | ✅ |
| 近似大小 `approximationSize` | ✅ |
| 目标函数 + 梯度回调 | ✅ `FunctionWithGradient` 接口 |
| 迭代日志回调 | ✅ `OptimizationIterationLogger` |
| 退出状态码 | ✅ `ExitStatus` |
| 跨平台编译 | ✅ darwin/linux/windows |

### 你需要在 Go 侧实现的（完整清单）

| # | 功能模块 | 复杂度 | 对应 Python 位置 |
|---|---------|--------|-----------------|
| 1 | Box-Cox 变换/逆变换 | 中 | model.py:325-336 |
| 2 | 数据校验（正值、非空） | 低 | model.py:244-249 |
| 3 | seasonal_periods 推断 | 低 | model.py:256-265 |
| 4 | 初始值计算（heuristic/simple/known） | 中 | model.py:407-468 |
| 5 | 参数选择掩码 `sel` 构建 | 低 | model.py:780-790 |
| 6 | `fix_params` 机制 | 中 | model.py:632-657 |
| 7 | 默认边界构建 | 低 | model.py:659-707 |
| 8 | 用户自定义边界合并 | 低 | model.py:672-675 |
| 9 | 交叉约束检查 | 中 | model.py:529-540 |
| 10 | `to_unrestricted`（参数→无约束空间） | **高** | _smoothers.py:107-140 |
| 11 | `to_restricted`（无约束→参数空间） | **高** | _smoothers.py:68-104 |
| 12 | 暴力网格搜索 `_setup_brute` | **高** | model.py:543-617 |
| 13 | 9 种指数平滑递推目标函数 | **极高** | _exponential_smoothers.pyx |
| 14 | 紧凑↔完整参数映射 | 低 | model.py:148-149 |
| 15 | 有限差分梯度（或 9 种解析梯度） | 中/高 | 无（SciPy 内置） |
| 16 | SSE / AIC / AICc / BIC 计算 | 低 | model.py:1378-1388 |
| 17 | 拟合值/残差/水平/趋势/季节 产出 | 中 | model.py:1236-1453 |
| 18 | 去偏（remove_bias） | 低 | model.py:1390-1391 |
| 19 | 参数格式化输出（类似 pandas DataFrame） | 低 | model.py:1405-1453 |
| 20 | OOP 风格的模型 API（类似 `ExponentialSmoothing` 类） | 中 | model.py:116-293 |

### 实现顺序建议

```
Phase 1 — 核心骨架（可以先跑通）
  2. 数据校验
  3. seasonal_periods 推断
  5. sel 构建
  7. 默认边界
  9. 交叉约束检查
  10+11. 参数空间变换
  14. 参数映射
  4. 初始值计算（simple 先做）
  8. simple/ses 目标函数（9种中最简单的一个）

Phase 2 — 目标函数（逐个添加）
  13. 逐步实现 9 种模型
  15. 有限差分梯度

Phase 3 — 优化提升
  12. 网格搜索起始点
  4. 完整 heuristic 初始化

Phase 4 — 后处理
  16-19. 统计量、预测、格式化
  1. Box-Cox
  6. fix_params

Phase 5 — API 封装
  20. 完整的 Go API
  15. 解析梯度（性能优化）
```

---

## 参考文件索引

| 文件 | 内容 |
|------|------|
| `statsmodels/tsa/holtwinters/model.py` | 主模型类 `ExponentialSmoothing`，含 `_optimize_parameters` 全流程 |
| `statsmodels/tsa/holtwinters/_exponential_smoothers.pyx` | Cython 实现的目标函数（性能优化版） |
| `statsmodels/tsa/holtwinters/_smoothers.py` | 纯 Python 回退实现的目标函数 + 参数变换 |
| `statsmodels/tsa/exponential_smoothing/ets.py` | 另一套 ETS 实现（state space 框架） |
| `go-lbfgsb/lbfgsb.go` | Go L-BFGS-B 求解器对象 |
| `go-lbfgsb/optim.go` | Go 优化接口类型定义 |
| `go-lbfgsb/lbfgsb_unix.go` | Unix/macOS 的 CGo 绑定 |
| `go-lbfgsb/src/lbfgsb.f` | 原始 Fortran L-BFGS-B 算法 |
