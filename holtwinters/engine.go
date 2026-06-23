package holtwinters

import "math"

// engine runs the core Holt-Winters recursive computation.
// It implements all 9 model combinations by dispatching on trend/seasonal types.
//
// Parameters:
//   - y: the time series data (already Box-Cox transformed if applicable)
//   - p: model parameters (alpha, beta, gamma, phi, initial values)
//   - c: model configuration
//   - h: forecast horizon (0 = in-sample only, >0 = forecast h steps ahead)
func engine(y []float64, p Params, c Config, h int) rawResult {
	nobs := len(y)
	m := c.SeasonalPeriods
	hasTrend := c.HasTrend()
	hasSeasonal := c.HasSeasonal()
	damped := c.DampedTrend

	alpha := p.Alpha
	beta := p.Beta
	gamma := p.Gamma
	phi := p.Phi
	if !damped {
		phi = 1.0
	}

	alphac := 1 - alpha
	betac := 1 - beta
	gammac := 1 - gamma

	// Pre-compute alpha*y and gamma*y
	yAlpha := make([]float64, nobs)
	for i := range y {
		yAlpha[i] = alpha * y[i]
	}

	var yGamma []float64
	if hasSeasonal {
		yGamma = make([]float64, nobs)
		for i := range y {
			yGamma[i] = gamma * y[i]
		}
	}

	// Allocate state vectors
	lvl := make([]float64, nobs+h+1)
	b := make([]float64, nobs+h+1)
	s := make([]float64, nobs+h+m+1)

	lvl[0] = p.InitialLevel
	b[0] = p.InitialTrend
	copy(s[:m], p.InitialSeasonal)

	// Pre-compute phi_h for forecast horizon
	phiH := makePhiH(phi, h, damped)

	// Run the recursive loop based on seasonal type
	if c.Seasonal == SeasonalMul {
		runMultiplicativeSeasonal(yAlpha, yGamma, lvl, b, s, alpha, alphac, beta, betac, gamma, gammac, phi, nobs, m, hasTrend, c.Trend)
	} else if c.Seasonal == SeasonalAdd {
		runAdditiveSeasonal(yAlpha, yGamma, lvl, b, s, alpha, alphac, beta, betac, gamma, gammac, phi, nobs, m, hasTrend, c.Trend)
	} else {
		runNoSeasonal(yAlpha, lvl, b, alpha, alphac, beta, betac, phi, nobs, hasTrend, c.Trend)
	}

	// Forecast initialization — broadcast last level forward
	for i := nobs; i <= nobs+h; i++ {
		lvl[i] = lvl[nobs]
	}
	if hasTrend {
		// Dampen in-sample trend
		for i := 0; i < nobs; i++ {
			b[i] = dampen(b[i], phi, c.Trend)
		}
		// Dampen forecast trend with phi_h
		b[nobs] = dampen(b[nobs], phiH[0], c.Trend)
		for j := 1; j <= h; j++ {
			b[nobs+j] = dampen(b[nobs], phiH[j], c.Trend)
		}
	}

	// Seasonal forecast: cycle the last m seasonal values
	if hasSeasonal {
		for j := 0; j <= h+1; j++ {
			s[nobs+m-1+j] = s[(nobs-1)+j%m]
		}
	}

	// Compute trended values and fitted
	trendVals := make([]float64, nobs+h+1)
	for i := range trendVals {
		trendVals[i] = trended(lvl[i], b[i], c.Trend)
	}

	var fitted []float64
	if hasSeasonal {
		fitted = make([]float64, nobs+h+1)
		if c.Seasonal == SeasonalMul {
			for i := range fitted {
				fitted[i] = trendVals[i] * s[i]
			}
		} else {
			for i := range fitted {
				fitted[i] = trendVals[i] + s[i]
			}
		}
	} else {
		fitted = trendVals
	}

	// Extract level and trend (1-indexed in Python, so lvl[1:nobs+1])
	level := make([]float64, nobs)
	copy(level, lvl[1:nobs+1])

	trendOut := make([]float64, nobs)
	copy(trendOut, b[1:nobs+1])

	seasonOut := make([]float64, nobs)
	if hasSeasonal {
		copy(seasonOut, s[m:nobs+m])
	}

	// Split fitted into in-sample and forecast
	fittedVals := make([]float64, nobs)
	copy(fittedVals, fitted[:nobs])

	var forecast []float64
	if h > 0 {
		forecast = make([]float64, h)
		copy(forecast, fitted[nobs:nobs+h])
	}

	return rawResult{
		fittedValues: fittedVals,
		forecast:     forecast,
		level:        level,
		trend:        trendOut,
		season:       seasonOut,
		lvl:          lvl,
		b:            b,
		s:            s,
	}
}

// rawResult holds the raw engine output before diagnostics.
type rawResult struct {
	fittedValues []float64
	forecast     []float64
	level        []float64
	trend        []float64
	season       []float64
	lvl          []float64
	b            []float64
	s            []float64
}

// makePhiH pre-computes cumulative dampening for the forecast horizon.
//   - damped: phiH[j] = Σ_{k=1}^{j+1} φ^k  (used as exponent for mul or multiplier for add)
//   - not damped: phiH[j] = j+1
func makePhiH(phi float64, h int, damped bool) []float64 {
	phiH := make([]float64, h+2)
	if damped {
		var cumSum float64
		for j := 1; j <= h+2; j++ {
			cumSum += math.Pow(phi, float64(j))
			phiH[j-1] = cumSum
		}
	} else {
		for j := 1; j <= h+2; j++ {
			phiH[j-1] = float64(j)
		}
	}
	return phiH
}

// --- Helper functions matching statsmodels semantics ---

// trended combines level and trend based on trend type.
//
//	"mul": lvl * b
//	"add": lvl + b
//	none:  lvl
func trended(lvl, bv float64, trend TrendType) float64 {
	switch trend {
	case TrendMul:
		return lvl * bv
	case TrendAdd:
		return lvl + bv
	default:
		return lvl
	}
}

// detrend computes the change between two levels based on trend type.
//
//	"mul": lvl / prev
//	"add": lvl - prev
//	none:  0
func detrend(lvl, prev float64, trend TrendType) float64 {
	switch trend {
	case TrendMul:
		return lvl / prev
	case TrendAdd:
		return lvl - prev
	default:
		return 0
	}
}

// dampen applies the damping factor to the trend.
//
//	"mul": bv ^ phi
//	"add": bv * phi
//	none:  0
func dampen(bv, phi float64, trend TrendType) float64 {
	switch trend {
	case TrendMul:
		return math.Pow(bv, phi)
	case TrendAdd:
		return bv * phi
	default:
		return 0
	}
}

// --- Recursive loop implementations ---

// runMultiplicativeSeasonal implements the loop for multiplicative seasonal models.
// From statsmodels _predict, seasonal == "mul" branch.
func runMultiplicativeSeasonal(
	yAlpha, yGamma []float64,
	lvl, b, s []float64,
	alpha, alphac, beta, betac, gamma, gammac, phi float64,
	nobs, m int,
	hasTrend bool,
	trend TrendType,
) {
	for i := 1; i <= nobs; i++ {
		// Level: lvl[i] = yAlpha[i-1]/s[i-1] + alphac * trended(lvl[i-1], dampen(b[i-1], phi))
		lvl[i] = yAlpha[i-1]/s[i-1] + alphac*trended(lvl[i-1], dampen(b[i-1], phi, trend), trend)

		// Trend
		if hasTrend {
			b[i] = beta*detrend(lvl[i], lvl[i-1], trend) + betac*dampen(b[i-1], phi, trend)
		}

		// Seasonal: s[i+m-1] = yGamma[i-1] / trended(lvl[i-1], dampen(b[i-1], phi)) + gammac * s[i-1]
		s[i+m-1] = yGamma[i-1]/trended(lvl[i-1], dampen(b[i-1], phi, trend), trend) + gammac*s[i-1]
	}
}

// runAdditiveSeasonal implements the loop for additive seasonal models.
// From statsmodels _predict, seasonal == "add" branch.
func runAdditiveSeasonal(
	yAlpha, yGamma []float64,
	lvl, b, s []float64,
	alpha, alphac, beta, betac, gamma, gammac, phi float64,
	nobs, m int,
	hasTrend bool,
	trend TrendType,
) {
	for i := 1; i <= nobs; i++ {
		// Level: lvl[i] = yAlpha[i-1] - alpha*s[i-1] + alphac * trended(lvl[i-1], dampen(b[i-1], phi))
		lvl[i] = yAlpha[i-1] - alpha*s[i-1] + alphac*trended(lvl[i-1], dampen(b[i-1], phi, trend), trend)

		// Trend
		if hasTrend {
			b[i] = beta*detrend(lvl[i], lvl[i-1], trend) + betac*dampen(b[i-1], phi, trend)
		}

		// Seasonal: s[i+m-1] = yGamma[i-1] - gamma*trended(lvl[i-1], dampen(b[i-1], phi)) + gammac * s[i-1]
		s[i+m-1] = yGamma[i-1] - gamma*trended(lvl[i-1], dampen(b[i-1], phi, trend), trend) + gammac*s[i-1]
	}
}

// runNoSeasonal implements the loop for models without a seasonal component.
// From statsmodels _predict, no seasonal branch.
func runNoSeasonal(
	yAlpha []float64,
	lvl, b []float64,
	alpha, alphac, beta, betac, phi float64,
	nobs int,
	hasTrend bool,
	trend TrendType,
) {
	for i := 1; i <= nobs; i++ {
		// Level: lvl[i] = yAlpha[i-1] + alphac * trended(lvl[i-1], dampen(b[i-1], phi))
		lvl[i] = yAlpha[i-1] + alphac*trended(lvl[i-1], dampen(b[i-1], phi, trend), trend)

		// Trend
		if hasTrend {
			b[i] = beta*detrend(lvl[i], lvl[i-1], trend) + betac*dampen(b[i-1], phi, trend)
		}
	}
}
