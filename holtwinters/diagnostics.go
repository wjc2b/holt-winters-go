package holtwinters

import "math"

// ComputeDiagnostics calculates SSE, AIC, AICc, and BIC from residuals.
//
//	k = m * has_seasonal + 2 * has_trend + 2 + 1 * damped
//	AIC  = n * log(SSE/n) + 2k
//	AICc = AIC + 2(k+2)(k+3) / (n - k - 3)
//	BIC  = n * log(SSE/n) + k * log(n)
func ComputeDiagnostics(errors []float64, nobs int, k int) (sse, aic, aicc, bic float64) {
	n := float64(nobs)

	// SSE
	sse = 0.0
	for _, e := range errors {
		sse += e * e
	}

	if n <= 1 || sse == 0 {
		return sse, math.Inf(1), math.Inf(1), math.Inf(1)
	}

	mse := sse / n
	logMSE := math.Log(mse)

	aic = n*logMSE + 2*float64(k)

	dofEff := n - float64(k) - 3
	if dofEff > 0 {
		aiccPenalty := (2 * float64(k+2) * float64(k+3)) / dofEff
		aicc = aic + aiccPenalty
	} else {
		aicc = math.Inf(1)
	}

	bic = n*logMSE + float64(k)*math.Log(n)

	return sse, aic, aicc, bic
}

// ComputeK returns the number of estimated parameters for the model.
//
//	k = m * hasSeasonal + 2 * hasTrend + 2 + damped
func ComputeK(c Config) int {
	k := 2 // level + alpha
	if c.HasTrend() {
		k += 2 // beta + trend initial
	}
	if c.HasSeasonal() {
		k += c.SeasonalPeriods // gamma + seasonal initials
	}
	if c.DampedTrend {
		k += 1 // phi
	}
	return k
}

// ComputeResiduals computes residuals = data - fitted.
// If removeBias is true, the mean of residuals is added back to fitted.
func ComputeResiduals(data, fitted []float64, removeBias bool) (residuals []float64, biasCorrected []float64) {
	residuals = make([]float64, len(data))
	biasCorrected = make([]float64, len(fitted))
	copy(biasCorrected, fitted)

	for i := range data {
		residuals[i] = data[i] - fitted[i]
	}

	if removeBias {
		bias := 0.0
		for _, r := range residuals {
			bias += r
		}
		bias /= float64(len(residuals))
		for i := range biasCorrected {
			biasCorrected[i] += bias
		}
		// Recompute residuals after bias correction
		for i := range data {
			residuals[i] = data[i] - biasCorrected[i]
		}
	}

	return residuals, biasCorrected
}
