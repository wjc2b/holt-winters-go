package holtwinters

import (
	"gonum.org/v1/gonum/mat"
)

// PythonInitSimple replicates statsmodels' _initialization_simple.
//
// Ref: statsmodels/tsa/exponential_smoothing/initialization.py:9
//
// For non-seasonal models: level = y[0], trend = y[1]-y[0] (add) or y[1]/y[0] (mul).
// For seasonal models:
//   - level = mean of first complete season
//   - trend = mean of season-to-season differences divided by m
//   - seasonal = first season's deviation from level
func PythonInitSimple(y []float64, m int, hasTrend bool, trend TrendType, seasonal SeasonalType) (level, trendOut float64, seasonalOut []float64) {
	nobs := len(y)

	if m <= 0 || !(seasonal == SeasonalAdd || seasonal == SeasonalMul) {
		// Non-seasonal
		level = y[0]
		if hasTrend {
			if trend == TrendMul {
				trendOut = y[1] / y[0]
			} else {
				trendOut = y[1] - y[0]
			}
		}
		return
	}

	if nobs < 2*m {
		// Fallback for extremely short series
		level = y[0]
		for i := 0; i < nobs; i++ {
			level += y[i]
		}
		level /= float64(nobs)
		seasonalOut = make([]float64, m)
		for j := 0; j < m && j < nobs; j++ {
			seasonalOut[j] = y[j] - level
		}
		return
	}

	// level = mean of first complete season
	level = 0.0
	for i := 0; i < m; i++ {
		level += y[i]
	}
	level /= float64(m)

	// trend = mean of (y[m:2m] - y[:m]) / m
	if hasTrend {
		var sumDiff float64
		count := 0
		for i := m; i < 2*m && i < nobs; i++ {
			sumDiff += (y[i] - y[i-m]) / float64(m)
			count++
		}
		if count > 0 {
			trendOut = sumDiff / float64(count)
		}
	}

	// seasonal = first season's deviation from level
	seasonalOut = make([]float64, m)
	if seasonal == SeasonalMul {
		for j := 0; j < m; j++ {
			seasonalOut[j] = y[j] / level
		}
	} else {
		for j := 0; j < m; j++ {
			seasonalOut[j] = y[j] - level
		}
	}

	return
}

// PythonInitHeuristic replicates statsmodels' _initialization_heuristic.
//
// Ref: statsmodels/tsa/exponential_smoothing/initialization.py:44
//
// For seasonal models:
//   1. Compute centered moving average of window=m over first k_cycles seasons
//   2. For even m, apply an additional 2-period MA to center
//   3. Detrend: y - MA (add) or y / MA (mul)
//   4. Average detrended values by seasonal index → initial_seasonal
//   5. Normalize seasonal to zero mean (add) or unit mean (mul)
//   6. Replace data with the MA trend component
//
// For level/trend:
//   7. OLS regression on first 10 trend values: trend = level + trend*t
//   8. level = β₀, trend = β₁ (add) or 1 + β₁/β₀ (mul)
func PythonInitHeuristic(y []float64, m int, hasTrend bool, trend TrendType, seasonal SeasonalType) (level, trendOut float64, seasonalOut []float64) {
	nobs := len(y)

	if nobs < 10 {
		// Too few obs for heuristic — fall back to simple
		return PythonInitSimple(y, m, hasTrend, trend, seasonal)
	}

	if seasonal == SeasonalAdd || seasonal == SeasonalMul {
		if nobs < 2*m {
			return PythonInitSimple(y, m, hasTrend, trend, seasonal)
		}

		// min_obs = 10 + 2 * (m // 2)
		minObs := 10 + 2*(m/2)
		if nobs < minObs {
			return PythonInitSimple(y, m, hasTrend, trend, seasonal)
		}

		// k_cycles = max(min(5, nobs // m), ceil(min_obs / m))
		kCycles := 5
		if nobs/m < kCycles {
			kCycles = nobs / m
		}
		minK := (minObs + m - 1) / m // ceil(min_obs / m)
		if minK > kCycles {
			kCycles = minK
		}

		nUse := m * kCycles
		if nUse > nobs {
			nUse = nobs
		}

		// 1. Centered moving average of window=m
		ma := make([]float64, nUse)
		maValid := make([]bool, nUse)
		half := m / 2

		for i := 0; i < nUse; i++ {
			if i-half < 0 || i+half > nUse {
				continue
			}
			sum := 0.0
			count := 0
			// For odd m: window is [i-half, i+half]
			// For even m: window is [i-half, i+half-1] then centered later
			start := i - half
			end := i + half
			if m%2 == 0 {
				end = i + half - 1
			}
			for t := start; t <= end && t < nUse; t++ {
				sum += y[t]
				count++
			}
			if count > 0 {
				ma[i] = sum / float64(count)
				maValid[i] = true
			}
		}

		// 2. For even m: additional 2-period MA to center
		if m%2 == 0 {
			ma2 := make([]float64, nUse)
			ma2Valid := make([]bool, nUse)
			for i := 0; i < nUse-1; i++ {
				if maValid[i] && maValid[i+1] {
					ma2[i] = (ma[i] + ma[i+1]) / 2.0
					ma2Valid[i] = true
				}
			}
			ma, maValid = ma2, ma2Valid
		}

		// 3. Detrend
		detrended := make([]float64, nUse)
		detrendedValid := make([]bool, nUse)
		for i := 0; i < nUse; i++ {
			if maValid[i] {
				if seasonal == SeasonalMul {
					detrended[i] = y[i] / ma[i]
				} else {
					detrended[i] = y[i] - ma[i]
				}
				detrendedValid[i] = true
			}
		}

		// 4. Average seasonal effect
		seasonalOut = make([]float64, m)
		counts := make([]float64, m)
		for i := 0; i < nUse; i++ {
			if detrendedValid[i] {
				j := i % m
				seasonalOut[j] += detrended[i]
				counts[j]++
			}
		}
		for j := 0; j < m; j++ {
			if counts[j] > 0 {
				seasonalOut[j] /= counts[j]
			}
		}

		// 5. Normalize
		if seasonal == SeasonalMul {
			meanS := 0.0
			for _, s := range seasonalOut {
				meanS += s
			}
			meanS /= float64(m)
			for j := range seasonalOut {
				seasonalOut[j] /= meanS
			}
		} else {
			meanS := 0.0
			for _, s := range seasonalOut {
				meanS += s
			}
			meanS /= float64(m)
			for j := range seasonalOut {
				seasonalOut[j] -= meanS
			}
		}

		// 6. Replace data with trend component for level/trend estimation
		trendVals := make([]float64, 0)
		for i := 0; i < nUse; i++ {
			if maValid[i] {
				trendVals = append(trendVals, ma[i])
			}
		}
		// Use first 10 values of trend
		nTrend := 10
		if len(trendVals) < nTrend {
			nTrend = len(trendVals)
		}
		if nTrend >= 2 {
			yTrend := trendVals[:nTrend]
			// OLS: yTrend[t] = level + trend * (t+1)  (indices 1..10 in Python)
			level, trendOut = fitLevelTrendOLS(yTrend)
		} else {
			level = trendVals[0]
		}
	} else {
		// Non-seasonal: level and trend from first 10 observations
		n10 := 10
		if nobs < n10 {
			n10 = nobs
		}
		y10 := y[:n10]
		level, trendOut = fitLevelTrendOLS(y10)
		if !hasTrend {
			trendOut = 0
		}
	}

	return
}

// fitLevelTrendOLS fits y[t] = level + trend*(t+1) on the given slice.
// Returns (level, trend). For multiplicative trend: trend = 1 + β₁/β₀.
func fitLevelTrendOLS(y []float64) (level, trend float64) {
	n := len(y)
	if n < 2 {
		return y[0], 0
	}

	// Design matrix: [1, t+1] for t = 0..n-1
	X := mat.NewDense(n, 2, nil)
	for t := 0; t < n; t++ {
		X.Set(t, 0, 1.0)
		X.Set(t, 1, float64(t+1))
	}

	var XtX mat.SymDense
	XtX.SymOuterK(1.0, X)

	var Xty mat.VecDense
	Xty.ReuseAsVec(2)
	for j := 0; j < 2; j++ {
		var sum float64
		for i := 0; i < n; i++ {
			sum += X.At(i, j) * y[i]
		}
		Xty.SetVec(j, sum)
	}

	var chol mat.Cholesky
	if !chol.Factorize(&XtX) {
		// Fallback
		level = y[0]
		if n >= 2 {
			trend = (y[n-1] - y[0]) / float64(n)
		}
		return
	}

	var beta mat.VecDense
	beta.ReuseAsVec(2)
	err := chol.SolveVecTo(&beta, &Xty)
	if err != nil {
		level = y[0]
		return
	}

	level = beta.AtVec(0)
	trend = beta.AtVec(1)
	return
}

// isHeuristicInit returns true if the heuristic initialization should be used
// (matches Python's _initialize logic in model.py:424-428).
//
//	heuristic when: nobs >= 10 + 2 * (seasonal_periods // 2)
//	simple     when: nobs <  10 + 2 * (seasonal_periods // 2)
func isHeuristicInit(nobs, m int) bool {
	return nobs >= 10+2*(m/2)
}

// PythonInit computes initial values using the SAME logic as Python statsmodels.
// It selects between _initialization_simple and _initialization_heuristic
// based on data length, mirroring ExponentialSmoothing._initialize().
func PythonInit(y []float64, m int, hasTrend bool, trend TrendType, seasonal SeasonalType) (level, trendOut float64, seasonalOut []float64) {
	if isHeuristicInit(len(y), m) {
		return PythonInitHeuristic(y, m, hasTrend, trend, seasonal)
	}
	return PythonInitSimple(y, m, hasTrend, trend, seasonal)
}
