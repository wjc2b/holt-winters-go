package holtwinters

import (
	"math"
)

// OptimalZeroSmoothingInit computes optimal initial values for α=β=γ=0.
//
// Strategy: detrend the data using the known structure of the engine at α=0,
// then compute seasonal averages from residuals.  This two-step approach
// avoids the identifiability issues that arise when fitting level, trend,
// and all seasonal dummies simultaneously (they are collinear for short series).
//
// Engine recurrence with α=β=γ=0:
//
//	b[t] = φᵗ · b[0]
//	lvl[t] = lvl[0] + b[0] · Σ_{k=1}^{t} φᵏ
//	s[t] = s[t % m]
//	fitted[t] = lvl[t] + b[t] + s[t%m]
//
// Define C_t = φᵗ + Σ_{k=1}^{t} φᵏ. Then:
//
//	fitted[t] = lvl[0] + b[0]·C_t + s[t%m]
//
// Step 1: Fit y[t] ≈ lvl + tr·C_t via OLS (2 params, ignores seasonal).
// Step 2: Seasonal[t%m] = mean(y[t] - (lvl + tr·C_t)) over each period.
// Step 3: Normalize seasonal to zero mean.
//
// Tries both φ=1.0 and φ=0.99, keeps the result with lower engine SSE.
func OptimalZeroSmoothingInit(y []float64, c Config) (level, trend float64, seasonal []float64) {
	m := c.SeasonalPeriods
	if m <= 0 {
		m = 1
	}
	n := len(y)

	phiValues := []float64{1.0}
	if c.DampedTrend {
		phiValues = append(phiValues, 0.99)
	}

	bestSSE := math.Inf(1)
	var bestLevel, bestTrend float64
	var bestSeasonal []float64

	for _, phi := range phiValues {
		// Step 1: Compute C_t
		C := make([]float64, n)
		var cumPhi float64
		for t := 0; t < n; t++ {
			cumPhi += math.Pow(phi, float64(t+1))
			C[t] = math.Pow(phi, float64(t)) + cumPhi
		}

		// Fit y[t] = lvl + tr * C[t] via simple 2-param OLS
		lvl, tr := fitTwoParamOLS(y, C)

		// Step 2: Compute seasonal from residuals
		seas := make([]float64, m)
		counts := make([]float64, m)
		for t := 0; t < n; t++ {
			j := t % m
			residual := y[t] - (lvl + tr*C[t])
			seas[j] += residual
			counts[j]++
		}
		for j := 0; j < m; j++ {
			if counts[j] > 0 {
				seas[j] /= counts[j]
			}
		}

		// Step 3: Normalize seasonal to zero mean
		sMean := 0.0
		for _, s := range seas {
			sMean += s
		}
		sMean /= float64(m)
		for j := range seas {
			seas[j] -= sMean
		}

		// Evaluate via actual engine
		params := Params{
			Alpha: 0, Beta: 0, Gamma: 0, Phi: phi,
			InitialLevel: lvl, InitialTrend: tr, InitialSeasonal: seas,
		}
		raw := engine(y, params, c, 0)
		sse := sumSquaredErrors(y, raw.fittedValues)

		if sse < bestSSE {
			bestSSE = sse
			bestLevel = lvl
			bestTrend = tr
			bestSeasonal = make([]float64, m)
			copy(bestSeasonal, seas)
		}
	}

	return bestLevel, bestTrend, bestSeasonal
}

// fitTwoParamOLS solves y[t] = β₀ + β₁·x[t] via simple OLS.
func fitTwoParamOLS(y, x []float64) (beta0, beta1 float64) {
	n := len(y)
	if n < 2 {
		return y[0], 0
	}

	var sx, sy, sxx, sxy float64
	for i := 0; i < n; i++ {
		sx += x[i]
		sy += y[i]
		sxx += x[i] * x[i]
		sxy += x[i] * y[i]
	}

	denom := float64(n)*sxx - sx*sx
	if math.Abs(denom) < 1e-15 {
		// Near-singular: fall back to simple mean
		beta0 = sy / float64(n)
		return beta0, 0
	}

	beta0 = (sy*sxx - sx*sxy) / denom
	beta1 = (float64(n)*sxy - sx*sy) / denom
	return beta0, beta1
}
