// Package holtwinters — grid search and initial value heuristics.
//
// This file is extracted from optimizer.go with all gonum/optimize references
// removed.  It provides the grid search and initial value computation needed
// by the Fortran L-BFGS-B optimizer.

package holtwinters

import "math"

// OptimizeResult bundles the output of parameter optimization.
type OptimizeResult struct {
	Params  Params
	Mask    []bool
	SSE     float64
	GridSSE float64
}

// GridSearchResult holds the best parameters found by grid search.
type GridSearchResult struct {
	Alpha float64
	Beta  float64
	Gamma float64
	SSE   float64
}

// GridSearch performs brute-force grid search for α,β,γ.
//
// Uses boundary-focused grid points and enforces the cross-constraints
// β ≤ α and γ ≤ 1-α within the search.
func GridSearch(y []float64, c Config, nPoints int) GridSearchResult {
	if nPoints <= 0 {
		nPoints = 20
	}
	hasTrend := c.HasTrend()
	hasSeasonal := c.HasSeasonal()
	initLevel, initTrend, initSeasonal := InitValues(y, c)

	best := GridSearchResult{Alpha: 0.5, Beta: 0.1, Gamma: 0.05, SSE: math.Inf(1)}
	alphaGrid := buildGrid(0.0, 1.0, nPoints)
	for _, alpha := range alphaGrid {
		var betaGrid []float64
		if hasTrend {
			betaGrid = buildGrid(0.0, alpha, maxInt(2, nPoints/2))
		} else {
			betaGrid = []float64{0.0}
		}
		for _, beta := range betaGrid {
			if hasTrend && beta > alpha {
				continue
			}
			var gammaGrid []float64
			if hasSeasonal {
				ub := 1 - alpha
				if ub <= 0 {
					gammaGrid = []float64{0.0}
				} else {
					gammaGrid = buildGrid(0.0, ub, maxInt(2, nPoints/2))
				}
			} else {
				gammaGrid = []float64{0.0}
			}
			for _, gamma := range gammaGrid {
				if hasSeasonal && gamma > 1-alpha {
					continue
				}
				params := Params{
					Alpha: alpha, Beta: beta, Gamma: gamma, Phi: 0.99,
					InitialLevel: initLevel, InitialTrend: initTrend, InitialSeasonal: initSeasonal,
				}
				raw := engine(y, params, c, 0)
				sse := sumSquaredErrors(y, raw.fittedValues)
				if sse < best.SSE {
					best.Alpha, best.Beta, best.Gamma, best.SSE = alpha, beta, gamma, sse
				}
			}
		}
	}
	return best
}

// buildGrid creates a grid of parameter values with dense coverage near
// boundaries (0 and 1), which are common optima for smoothing parameters.
func buildGrid(lb, ub float64, nPoints int) []float64 {
	points := []float64{lb}
	addIfInRange := func(v float64) {
		if v > lb && v < ub {
			points = append(points, v)
		}
	}
	// Dense boundary coverage: very small values are often optimal for S-type
	addIfInRange(0.0)   // ensure exact zero is always included
	addIfInRange(1e-10)
	addIfInRange(1e-8)
	addIfInRange(1e-6)
	addIfInRange(1e-4)
	addIfInRange(1e-3)
	addIfInRange(0.01)
	// Dense coverage near 1.0 (undampened)
	addIfInRange(0.99)
	addIfInRange(0.999)
	lo := math.Max(0.02, lb)
	hi := math.Min(0.98, ub)
	if hi > lo && nPoints > 0 {
		step := (hi - lo) / float64(nPoints)
		for i := 0; i <= nPoints; i++ {
			p := lo + float64(i)*step
			if p > hi {
				p = hi
			}
			dup := false
			for _, e := range points {
				if math.Abs(p-e) < 1e-10 {
					dup = true
					break
				}
			}
			if !dup {
				points = append(points, p)
			}
		}
	}
	return points
}

// InitValues computes heuristic initial values for level, trend, and seasonal.
//
// Based on statsmodels _initialization_simple / heuristic.
func InitValues(y []float64, c Config) (level float64, trend float64, seasonal []float64) {
	nobs := len(y)
	hasTrend := c.HasTrend()
	hasSeasonal := c.HasSeasonal()
	m := c.SeasonalPeriods

	if hasSeasonal {
		sum := 0.0
		count := 0
		for i := 0; i < nobs; i += m {
			sum += y[i]
			count++
		}
		level = sum / float64(count)
		if hasTrend && nobs >= 2*m {
			leadSum, lagSum := 0.0, 0.0
			for i := m; i < 2*m && i < nobs; i++ {
				leadSum += y[i]
			}
			for i := 0; i < m && i < nobs; i++ {
				lagSum += y[i]
			}
			lead := leadSum / float64(minInt(m, nobs-m))
			lag := lagSum / float64(minInt(m, nobs))
			if c.Trend == TrendMul {
				trend = math.Exp((math.Log(lead) - math.Log(lag)) / float64(m))
			} else {
				trend = (lead - lag) / float64(m)
			}
		}
		seasonal = make([]float64, m)
		if c.Seasonal == SeasonalMul {
			for i := 0; i < m && i < nobs; i++ {
				seasonal[i] = y[i] / level
			}
		} else {
			for i := 0; i < m && i < nobs; i++ {
				seasonal[i] = y[i] - level
			}
		}
	} else if hasTrend {
		level = y[0]
		if nobs >= 2 {
			if c.Trend == TrendMul {
				trend = y[1] / y[0]
			} else {
				trend = y[1] - y[0]
			}
		}
	} else {
		level = y[0]
	}
	return level, trend, seasonal
}

// sumSquaredErrors computes Σ(y[i]-fitted[i])².
func sumSquaredErrors(y, fitted []float64) float64 {
	sse := 0.0
	for i := range y {
		diff := y[i] - fitted[i]
		sse += diff * diff
	}
	return sse
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
