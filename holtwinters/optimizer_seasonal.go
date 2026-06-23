package holtwinters

import "math"

// OptimizeSeasonal optimizes S-type models by trying multiple strategies:
//  1. α=β=γ=0 + optimal seasonal via classical decomposition
//  2. Grid-searched α,β,γ + optimal seasonal
//
// This handles the case where statsmodels finds α≈0,β≈0,γ≈0 as optimal —
// with zero smoothing, the model reduces to fixed seasonal pattern, and
// the optimal seasonal values are the average seasonal deviations.
func OptimizeSeasonal(y []float64, c Config) OptimizeResult {
	if !c.HasSeasonal() {
		return Optimize(y, c, nil, 20)
	}
	m := c.SeasonalPeriods
	hasTrend := c.HasTrend()

	// Compute classical seasonal decomposition (optimal when α=β=γ=0)
	clsLevel, clsTrend, clsSeasonal := classicalDecomposition(y, c)

	// Try multiple configs, keep best
	type candidate struct {
		alpha, beta, gamma float64
		level, trend       float64
		seasonal           []float64
	}
	var candidates []candidate

	// Candidate 1: α=β=γ=0 + classical decomposition
	candidates = append(candidates, candidate{
		alpha: 0, beta: 0, gamma: 0,
		level: clsLevel, trend: clsTrend, seasonal: clsSeasonal,
	})

	// Candidate 2: grid search params + classical decomposition seasonal
	grid := GridSearch(y, c, 20)
	candidates = append(candidates, candidate{
		alpha: grid.Alpha, beta: grid.Beta, gamma: grid.Gamma,
		level: clsLevel, trend: clsTrend, seasonal: clsSeasonal,
	})

	// Candidate 3: grid search params + heuristic seasonal
	initLevel, initTrend, initSeasonal := InitValues(y, c)
	candidates = append(candidates, candidate{
		alpha: grid.Alpha, beta: grid.Beta, gamma: grid.Gamma,
		level: initLevel, trend: initTrend, seasonal: initSeasonal,
	})

	// Find best
	bestSSE := math.Inf(1)
	var best candidate
	for _, cand := range candidates {
		phi := 0.99
		if !c.DampedTrend {
			phi = 1.0
		}
		seas := make([]float64, m)
		copy(seas, cand.seasonal)
		params := Params{
			Alpha: cand.alpha, Beta: cand.beta, Gamma: cand.gamma, Phi: phi,
			InitialLevel: cand.level, InitialTrend: cand.trend, InitialSeasonal: seas,
		}
		raw := engine(y, params, c, 0)
		sse := sumSquaredErrors(y, raw.fittedValues)
		if sse < bestSSE {
			bestSSE = sse
			best = cand
		}
	}

	phi := 0.99
	if !c.DampedTrend {
		phi = 1.0
	}
	seas := make([]float64, m)
	copy(seas, best.seasonal)
	params := Params{
		Alpha: best.alpha, Beta: best.beta, Gamma: best.gamma, Phi: phi,
		InitialLevel: best.level, InitialTrend: best.trend, InitialSeasonal: seas,
	}

	mask := make([]bool, 6+m)
	for i := range mask {
		mask[i] = true
	}
	if !hasTrend {
		mask[1], mask[4] = false, false
	}
	if !c.DampedTrend {
		mask[5] = false
	}

	raw := engine(y, params, c, 0)
	sse := sumSquaredErrors(y, raw.fittedValues)

	return OptimizeResult{Params: params, Mask: mask, SSE: sse, GridSSE: grid.SSE}
}

// classicalDecomposition computes optimal level, trend, seasonal for α=β=γ=0.
//
// When smoothing is zero, the Holt-Winters model is:
//
//	fitted[t] = level + trend*t + seasonal[t % m]
//
// This is a classical seasonal decomposition. We solve it by:
//  1. Computing overall level as mean of data
//  2. Detrending with simple linear regression
//  3. Computing seasonal averages of residuals
func classicalDecomposition(y []float64, c Config) (level, trend float64, seasonal []float64) {
	n := len(y)
	m := c.SeasonalPeriods
	hasTrend := c.HasTrend()

	// Simple linear regression for level and trend
	// y[t] ≈ level + trend*t
	tBar := float64(n-1) / 2.0
	yBar := 0.0
	for _, v := range y {
		yBar += v
	}
	yBar /= float64(n)

	if hasTrend && n >= 2*m {
		num, den := 0.0, 0.0
		for t := 0; t < n; t++ {
			dt := float64(t) - tBar
			num += dt * (y[t] - yBar)
			den += dt * dt
		}
		if den > 0 {
			trend = num / den
			level = yBar - trend*tBar
		} else {
			level = yBar
		}
	} else {
		level = yBar
	}

	// Compute seasonal pattern from detrended residuals
	seasonal = make([]float64, m)
	if c.Seasonal == SeasonalAdd {
		counts := make([]float64, m)
		for t := 0; t < n; t++ {
			j := t % m
			residual := y[t] - (level + trend*float64(t))
			seasonal[j] += residual
			counts[j]++
		}
		for j := 0; j < m; j++ {
			if counts[j] > 0 {
				seasonal[j] /= counts[j]
			}
		}
		// Normalize to zero mean
		sMean := 0.0
		for _, s := range seasonal {
			sMean += s
		}
		sMean /= float64(m)
		for j := range seasonal {
			seasonal[j] -= sMean
		}
	} else {
		// Multiplicative: average of ratios
		counts := make([]float64, m)
		for t := 0; t < n; t++ {
			j := t % m
			pred := level + trend*float64(t)
			if pred > 0 {
				seasonal[j] += y[t] / pred
				counts[j]++
			}
		}
		for j := 0; j < m; j++ {
			if counts[j] > 0 {
				seasonal[j] /= counts[j]
			} else {
				seasonal[j] = 1.0
			}
		}
		// For multiplicative, the seasonal values in statsmodels are multiplicative factors
		// But our Params.InitialSeasonal for mul is stored as multiplicative factor
		// Already correct
	}

	return level, trend, seasonal
}

// OptimizeBest runs multiple optimizers and returns the best result.
//
// Tries:
//   - Zero-smoothing variants (α=β=γ=0) with different initial-value strategies
//   - L-BFGS (good for smooth surfaces, L and M types)
//   - Standard grid+NelderMead (good for L, M)
//   - Seasonal decomposition (good for S with α≈0)
//   - Dense grid search with boundary points (catches edge cases)
//
// For seasonal models, always evaluates the α=β=γ=0 candidate since
// that is the optimal solution for very short seasonal series (S-type).
// Multiple initial-value strategies are tried because with α=β=γ=0 the
// entire fitted series depends solely on initial level, trend and seasonal.
//
// Returns the result with the lowest SSE.
func OptimizeBest(y []float64, c Config) OptimizeResult {
	hasTrend := c.HasTrend()
	hasSeasonal := c.HasSeasonal()
	initLevel, initTrend, initSeasonal := InitValues(y, c)

	// === Candidate 0: α=β=γ=0 variants ===
	// With zero smoothing, the fitted values depend entirely on initial
	// (level, trend, seasonal).  We try multiple initialization strategies
	// and keep the one with lowest SSE:
	//
	//   - PythonInit: exact replica of statsmodels _initialization_simple /
	//     _initialization_heuristic.  This should match Python's α=0 result.
	//   - OptimalZeroSmoothingInit: OLS solution (analytically optimal for α=0).
	//   - classicalDecomposition: linear detrend + seasonal averaging.
	//   - InitValues: simple first-few-seasons heuristic.
	//
	// Each is tried with both φ=1.0 (undamped, matches classical decomposition)
	// and φ=0.99 (damped).
	var best OptimizeResult
	best.SSE = math.Inf(1)

	tryZeroCandidate := func(lvl, tr float64, seas []float64, phi float64) {
		cand := evaluateCandidateWithPhi(y, c, 0, 0, 0, lvl, tr, seas, phi)
		if cand.SSE < best.SSE {
			best = cand
		}
	}

	if hasSeasonal {
		// PythonInit values (matches statsmodels exactly)
		m := c.SeasonalPeriods
		pyLvl, pyTr, pySeas := PythonInit(y, m, hasTrend, c.Trend, c.Seasonal)
		tryZeroCandidate(pyLvl, pyTr, pySeas, 1.0)
		tryZeroCandidate(pyLvl, pyTr, pySeas, 0.99)

		// OLS-optimal values (analytical minimum for α=0)
		optLvl, optTr, optSeas := OptimalZeroSmoothingInit(y, c)
		tryZeroCandidate(optLvl, optTr, optSeas, 1.0)
		tryZeroCandidate(optLvl, optTr, optSeas, 0.99)

		// Classical decomposition
		clsLvl, clsTr, clsSeas := classicalDecomposition(y, c)
		tryZeroCandidate(clsLvl, clsTr, clsSeas, 1.0)
		tryZeroCandidate(clsLvl, clsTr, clsSeas, 0.99)

		// InitValues
		tryZeroCandidate(initLevel, initTrend, initSeasonal, 1.0)
		tryZeroCandidate(initLevel, initTrend, initSeasonal, 0.99)
	} else {
		// Holt-only or level-only: try α=β=0 candidates
		best.SSE = math.Inf(1)
		// InitValues
		tryZeroCandidate(initLevel, initTrend, nil, 1.0)
		tryZeroCandidate(initLevel, initTrend, nil, 0.99)
		// OLS-optimal level/trend (detrend)
		t := make([]float64, len(y))
		for i := range t {
			t[i] = float64(i)
		}
		olsLvl, olsTr := fitTwoParamOLS(y, t)
		tryZeroCandidate(olsLvl, olsTr, nil, 1.0)
		tryZeroCandidate(olsLvl, olsTr, nil, 0.99)
	}

	// === Candidate 1: L-BFGS (best general-purpose optimizer) ===
	altLBFGS := OptimizeLBFGS(y, c, 20)
	if altLBFGS.SSE < best.SSE {
		best = altLBFGS
	}

	// === Candidate 1b: Fortran L-BFGS-B (matches Python statsmodels exactly) ===
	altFortran := OptimizeFortran(y, c, 20)
	if altFortran.SSE < best.SSE {
		best = altFortran
	}

	// === Candidate 2: NelderMead ===
	altNM := Optimize(y, c, nil, 20)
	if altNM.SSE < best.SSE {
		best = altNM
	}

	// === Candidate 3: Seasonal decomposition strategies ===
	if hasSeasonal {
		altSeasonal := OptimizeSeasonal(y, c)
		if altSeasonal.SSE < best.SSE {
			best = altSeasonal
		}
	}

	// === Candidate 4: Denser grid search (50 points) for boundary optima ===
	if hasSeasonal {
		grid := GridSearch(y, c, 50)
		cand := gridToResult(y, c, grid, initLevel, initTrend, initSeasonal)
		if cand.SSE < best.SSE {
			best = cand
		}
		// Also try classicalDecomp seasonal + grid search α,β,γ
		clsLevel, clsTrend, clsSeasonal := classicalDecomposition(y, c)
		cand = gridToResult(y, c, grid, clsLevel, clsTrend, clsSeasonal)
		if cand.SSE < best.SSE {
			best = cand
		}
	} else if hasTrend {
		grid := GridSearch(y, c, 50)
		nSmooth := 2 // α, β
		altDense := refineNelderMead(y, c, grid, initLevel, initTrend, initSeasonal, nSmooth)
		if altDense.SSE < best.SSE {
			best = altDense
		}
	} else {
		grid := GridSearch(y, c, 50)
		cand := gridToResult(y, c, grid, initLevel, initTrend, initSeasonal)
		if cand.SSE < best.SSE {
			best = cand
		}
	}

	return best
}

// evaluateCandidateWithPhi is like evaluateCandidate but allows overriding phi.
func evaluateCandidateWithPhi(y []float64, c Config, alpha, beta, gamma, level, trend float64, seasonal []float64, phiOverride float64) OptimizeResult {
	phi := phiOverride
	m := c.SeasonalPeriods
	seas := make([]float64, m)
	copy(seas, seasonal)

	params := Params{
		Alpha: alpha, Beta: beta, Gamma: gamma, Phi: phi,
		InitialLevel: level, InitialTrend: trend, InitialSeasonal: seas,
	}

	mask := make([]bool, 6+m)
	for i := range mask {
		mask[i] = true
	}
	if !c.HasTrend() {
		mask[1], mask[4] = false, false
	}
	if !c.HasSeasonal() {
		mask[2] = false
	}
	if !c.DampedTrend {
		mask[5] = false
	}

	raw := engine(y, params, c, 0)
	sse := sumSquaredErrors(y, raw.fittedValues)

	return OptimizeResult{Params: params, Mask: mask, SSE: sse, GridSSE: sse}
}

// evaluateCandidate builds an OptimizeResult for a single (α,β,γ) triple.
// Used to quickly check boundary candidates (e.g., α=β=γ=0).
func evaluateCandidate(y []float64, c Config, alpha, beta, gamma, level, trend float64, seasonal []float64) OptimizeResult {
	phi := 0.99
	if !c.DampedTrend {
		phi = 1.0
	}
	return evaluateCandidateWithPhi(y, c, alpha, beta, gamma, level, trend, seasonal, phi)
}
