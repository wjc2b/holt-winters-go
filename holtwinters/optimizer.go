package holtwinters

import (
	"math"
	"math/rand"
	"sync"

	"gonum.org/v1/gonum/optimize"
)

// --- Parameter transforms (logit/sigmoid) ---

func ToRestricted(x float64) float64 {
	return 1.0 / (1.0 + math.Exp(-x))
}

func ToUnrestricted(x float64) float64 {
	const eps = 1e-15
	if x <= eps {
		x = eps
	}
	if x >= 1-eps {
		x = 1 - eps
	}
	return math.Log(x / (1 - x))
}

// --- Grid search ---

type GridSearchResult struct {
	Alpha float64
	Beta  float64
	Gamma float64
	SSE   float64
}

// GridSearch performs brute-force search with boundary-focused points.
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

// --- Optimization ---

type OptimizeResult struct {
	Params  Params
	Mask    []bool
	SSE     float64
	GridSSE float64
}

// Optimize fits model parameters.
//
// Strategy:
//   - L (1 param): dense grid search (50 points)
//   - M (2 params): grid search + multi-start NelderMead
//   - S (3 params): grid search only (boundary optima dominate, NelderMead diverges)
func Optimize(y []float64, c Config, fixedParams *Params, gridPoints int) OptimizeResult {
	return OptimizeAuto(y, c)
}

// OptimizeAuto selects optimization strategy based on model type.
func OptimizeAuto(y []float64, c Config) OptimizeResult {
	hasTrend := c.HasTrend()
	hasSeasonal := c.HasSeasonal()
	initLevel, initTrend, initSeasonal := InitValues(y, c)

	nSmooth := 1
	if hasTrend {
		nSmooth++
	}
	if hasSeasonal {
		nSmooth++
	}

	// Grid search
	grid := GridSearch(y, c, 20)
	if !hasTrend && !hasSeasonal {
		// L: denser grid
		grid = GridSearch(y, c, 50)
	}

	if hasSeasonal {
		// S: grid search only
		return gridToResult(y, c, grid, initLevel, initTrend, initSeasonal)
	}

	// M or L: NelderMead refinement on smoothing params
	return refineNelderMeadConcurrent(y, c, grid, initLevel, initTrend, initSeasonal, nSmooth)
}

// refineNelderMead runs multi-start NelderMead on smoothing params (α,β,γ only).
func refineNelderMead(y []float64, c Config, grid GridSearchResult,
	initLevel, initTrend float64, initSeasonal []float64, nParams int) OptimizeResult {

	hasTrend := c.HasTrend()

	// Map grid to unconstrained space
	x0 := make([]float64, nParams)
	x0[0] = ToUnrestricted(grid.Alpha)
	if hasTrend {
		x0[1] = ToUnrestricted(grid.Beta)
	}

	objFunc := func(x []float64) float64 {
		alpha := ToRestricted(x[0])
		beta := 0.0
		if hasTrend {
			beta = ToRestricted(x[1])
			if beta > alpha {
				beta = alpha
			}
		}
		phi := 0.99
		if !c.DampedTrend {
			phi = 1.0
		}
		params := Params{
			Alpha: alpha, Beta: beta, Gamma: 0, Phi: phi,
			InitialLevel: initLevel, InitialTrend: initTrend, InitialSeasonal: initSeasonal,
		}
		raw := engine(y, params, c, 0)
		return sumSquaredErrors(y, raw.fittedValues)
	}

	// Multi-start
	nStarts := 1 + nParams*4
	var mu sync.Mutex
	bestSSE := math.Inf(1)
	bestX := make([]float64, nParams)
	copy(bestX, x0)

	runNM := func(startX []float64) {
		problem := optimize.Problem{Func: objFunc}
		settings := &optimize.Settings{
			MajorIterations: 200,
			Converger: &optimize.FunctionConverge{
				Absolute:   1e-12,
				Iterations: 30,
			},
		}
		result, err := optimize.Minimize(problem, startX, settings, &optimize.NelderMead{})
		if err != nil {
			return
		}
		mu.Lock()
		if result.F < bestSSE {
			bestSSE = result.F
			copy(bestX, result.X)
		}
		mu.Unlock()
	}

	for i := 0; i < nStarts; i++ {
		var startX []float64
		if i == 0 {
			startX = x0
		} else {
			startX = make([]float64, nParams)
			for j := range startX {
				startX[j] = rand.Float64()*6.0 - 3.0
			}
		}
		runNM(startX)
	}

	optAlpha := ToRestricted(bestX[0])
	optBeta := 0.0
	if hasTrend {
		optBeta = ToRestricted(bestX[1])
		if optBeta > optAlpha {
			optBeta = optAlpha
		}
	}
	return gridToResult(y, c, GridSearchResult{Alpha: optAlpha, Beta: optBeta, Gamma: 0, SSE: bestSSE},
		initLevel, initTrend, initSeasonal)
}

// gridToResult converts grid/optimization output to OptimizeResult.
func gridToResult(y []float64, c Config, grid GridSearchResult,
	initLevel, initTrend float64, initSeasonal []float64) OptimizeResult {

	hasTrend := c.HasTrend()
	hasSeasonal := c.HasSeasonal()
	m := c.SeasonalPeriods

	phi := 0.99
	if !c.DampedTrend {
		phi = 1.0
	}

	params := Params{
		Alpha: grid.Alpha, Beta: grid.Beta, Gamma: grid.Gamma, Phi: phi,
		InitialLevel: initLevel, InitialTrend: initTrend, InitialSeasonal: initSeasonal,
	}

	mask := make([]bool, 6+m)
	for i := range mask {
		mask[i] = true
	}
	if !hasTrend {
		mask[1], mask[4] = false, false
	}
	if !hasSeasonal {
		mask[2] = false
	}
	if !c.DampedTrend {
		mask[5] = false
	}

	raw := engine(y, params, c, 0)
	sse := sumSquaredErrors(y, raw.fittedValues)

	return OptimizeResult{Params: params, Mask: mask, SSE: sse, GridSSE: grid.SSE}
}

// --- Initial value heuristics ---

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

// --- Utility ---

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
