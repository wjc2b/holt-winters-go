// Package holtwinters — Fortran L-BFGS-B optimizer backend.
//
// This file implements the complete statsmodels-compatible optimization pipeline
// using go-lbfgsb (CGo-wrapped Fortran L-BFGS-B).  The pipeline matches
// statsmodels.tsa.holtwinters.model.ExponentialSmoothing._optimize_parameters:
//
//   1. Grid search for starting α,β,γ                    (§7 HOLTWINTERS_PREOPT.md)
//   2. Parameter selection mask sel[6+m]                   (§4)
//   3. Build box bounds for L-BFGS-B                       (§5)
//   4. Compact → full parameter mapping                    (§4.3)
//   5. to_restricted: linear rescaling with cross-constraints  (§6)
//   6. Finite-difference gradient                          (§9.3)
//   7. Fortran L-BFGS-B via go-lbfgsb
//   8. Convert result to Params
//
// Key difference from optimizer_lbfgs.go (gonum):
//   - Uses the SAME Fortran code as scipy.optimize.minimize
//   - Linear rescaling (to_restricted) instead of sigmoid/logit
//   - Cross-constraints beta≤alpha, gamma≤1-alpha via dynamic upper bounds

package holtwinters

import (
	"math"

	"github.com/linj/holtwinters/holtwinters/lbfgsb"
)

// ---------------------------------------------------------------------------
// Constants matching Python statsmodels
// ---------------------------------------------------------------------------

const (
	// lBound matches Python: np.sqrt(np.finfo(float).eps) ≈ 1.49e-8.
	// Used as lower bound for smoothing parameters to prevent numerical issues.
	lBound = 1.49e-8

	// Default phi bounds from model.py:699.
	defaultPhiLower = 0.8
	defaultPhiUpper = 0.995
)

// ---------------------------------------------------------------------------
// Parameter layout
// ---------------------------------------------------------------------------

// layout describes the mapping between the compact parameter vector
// (what L-BFGS-B sees) and the full parameter vector p[6+m].
type layout struct {
	nSmooth int // number of smoothing params: 1 (α), 2 (α+β), or 3 (α+β+γ)

	// Offsets in the compact vector.  -1 means "not present".
	offAlpha    int // always 0
	offBeta     int
	offGamma    int
	offLevel    int
	offTrend    int
	offPhi      int
	offSeasonal int // -1 if no seasonal; start of m seasonal values otherwise

	nCompact int // total compact vector length = sum(sel)
}

func buildLayout(c Config) layout {
	var l layout

	// Initialize all optional offsets to -1 (not present)
	l.offBeta = -1
	l.offGamma = -1
	l.offTrend = -1
	l.offPhi = -1
	l.offSeasonal = -1

	// Smoothing params
	l.nSmooth = 1
	if c.HasTrend() {
		l.nSmooth++
	}
	if c.HasSeasonal() {
		l.nSmooth++
	}

	l.offAlpha = 0

	next := 1
	if c.HasTrend() {
		l.offBeta = next
		next++
	}
	if c.HasSeasonal() {
		l.offGamma = next
		next++
	}

	// Level (always optimized in "estimated" mode)
	l.offLevel = next
	next++

	// Trend
	if c.HasTrend() {
		l.offTrend = next
		next++
	}

	// Phi (damping)
	if c.DampedTrend {
		l.offPhi = next
		next++
	}

	// Seasonal
	if c.HasSeasonal() {
		l.offSeasonal = next
		next += c.SeasonalPeriods
	}

	l.nCompact = next
	return l
}

// ---------------------------------------------------------------------------
// to_restricted — linear rescaling matching _smoothers.py:68-104
// ---------------------------------------------------------------------------
//
// L-BFGS-B optimizes each parameter in (0,1).  Inside the objective function,
// to_restricted maps them to their actual constrained ranges:
//
//	alpha → (lBound, 1-lBound)
//	beta  → (lBound, min(alpha_real, user_ub))
//	gamma → (lBound, min(1-alpha_real, user_ub))
//
// The dynamic upper bounds enforce the cross-constraints β≤α and γ≤1-α.

func toRestricted(alpha01, beta01, gamma01 float64, l *layout, bounds [][2]float64) (alpha, beta, gamma float64) {
	// --- alpha ---
	lbA := math.Max(lBound, bounds[l.offAlpha][0])
	ubA := math.Min(1.0-lBound, bounds[l.offAlpha][1])
	alpha = lbA + alpha01*(ubA-lbA)

	// --- beta ---
	if l.offBeta >= 0 {
		lbB := math.Max(lBound, bounds[l.offBeta][0])
		ubB := math.Min(alpha, bounds[l.offBeta][1]) // ≤ alpha
		if ubB < lbB {
			ubB = lbB
		}
		beta = lbB + beta01*(ubB-lbB)
	}

	// --- gamma ---
	if l.offGamma >= 0 {
		lbG := math.Max(lBound, bounds[l.offGamma][0])
		ubG := math.Min(1.0-alpha, bounds[l.offGamma][1]) // ≤ 1-alpha
		if ubG < lbG {
			ubG = lbG
		}
		gamma = lbG + gamma01*(ubG-lbG)
	}

	return
}

// ---------------------------------------------------------------------------
// Bounds construction
// ---------------------------------------------------------------------------

// buildBounds returns the box bounds for each dimension of the compact vector.
// Smooth params: (0,1).  Phi: (0.8, 0.995).  Level/trend/seasonal: unbounded
// for additive models, (0,∞) for multiplicative.
func buildBounds(c Config, l layout, dataScale float64) [][2]float64 {
	b := make([][2]float64, l.nCompact)

	// Smooth params: (0, 1) — solver sees these in unrestricted space
	for j := 0; j < l.nSmooth; j++ {
		b[j][0] = 0.0
		b[j][1] = 1.0
	}

	// Level: unbounded (additive) or strictly positive (multiplicative)
	if c.Trend == TrendMul || c.Seasonal == SeasonalMul {
		b[l.offLevel][0] = lBound
		b[l.offLevel][1] = math.Inf(1)
	} else {
		b[l.offLevel][0] = math.Inf(-1)
		b[l.offLevel][1] = math.Inf(1)
	}

	// Trend: same logic
	if l.offTrend >= 0 {
		if c.Trend == TrendMul {
			b[l.offTrend][0] = lBound
			b[l.offTrend][1] = math.Inf(1)
		} else {
			b[l.offTrend][0] = math.Inf(-1)
			b[l.offTrend][1] = math.Inf(1)
		}
	}

	// Phi: (0.8, 0.995)
	if l.offPhi >= 0 {
		b[l.offPhi][0] = defaultPhiLower
		b[l.offPhi][1] = defaultPhiUpper
	}

	// Seasonal: same as level logic
	if l.offSeasonal >= 0 {
		seasLB := math.Inf(-1)
		if c.Seasonal == SeasonalMul {
			seasLB = lBound
		}
		for j := l.offSeasonal; j < l.offSeasonal+c.SeasonalPeriods; j++ {
			b[j][0] = seasLB
			b[j][1] = math.Inf(1)
		}
	}

	return b
}

// ---------------------------------------------------------------------------
// OptimizeFortran — main entry point
// ---------------------------------------------------------------------------

// OptimizeFortran optimizes the Holt-Winters model using the Fortran L-BFGS-B
// solver via go-lbfgsb.  This is the most faithful Go replica of statsmodels'
// _optimize_parameters pipeline.
//
// Parameters:
//   - y: transformed time series data (Box-Cox already applied if configured)
//   - c: model configuration
//   - gridPoints: number of points per dimension for grid search (default 20)
func OptimizeFortran(y []float64, c Config, gridPoints int) OptimizeResult {
	if gridPoints <= 0 {
		gridPoints = 20
	}

	hasTrend := c.HasTrend()
	hasSeasonal := c.HasSeasonal()
	m := c.SeasonalPeriods

	// 1. Compute initial values via heuristic (matches Python statsmodels)
	initLevel, initTrend, initSeasonal := PythonInit(y, m, hasTrend, c.Trend, c.Seasonal)

	// 2. Grid search for α,β,γ starting point
	grid := GridSearch(y, c, gridPoints)

	// 3. Build parameter layout
	l := buildLayout(c)

	// 4. Data scale for reasonable level/trend bounds
	dataRange := maxVal(y) - minVal(y)
	if dataRange == 0 {
		dataRange = 1
	}
	bounds := buildBounds(c, l, dataRange)

	// 5. Build compact starting vector
	x0 := make([]float64, l.nCompact)

	// α,β,γ: map from actual value to (0,1)
	// The grid returns values in their natural range; we need to invert to_restricted.
	// For the starting point, map alpha back to (0,1):
	//   alpha_01 = (alpha_grid - lb) / (ub - lb)
	{
		lbA := math.Max(lBound, bounds[l.offAlpha][0])
		ubA := math.Min(1.0-lBound, bounds[l.offAlpha][1])
		x0[l.offAlpha] = (grid.Alpha - lbA) / (ubA - lbA)
		// Clamp to (0,1)
		x0[l.offAlpha] = clamp01(x0[l.offAlpha])
	}

	if l.offBeta >= 0 {
		lbB := math.Max(lBound, bounds[l.offBeta][0])
		ubB := math.Min(grid.Alpha, bounds[l.offBeta][1]) // use grid alpha as ref
		if ubB < lbB {
			ubB = lbB
		}
		x0[l.offBeta] = (grid.Beta - lbB) / (ubB - lbB)
		x0[l.offBeta] = clamp01(x0[l.offBeta])
	}

	if l.offGamma >= 0 {
		lbG := math.Max(lBound, bounds[l.offGamma][0])
		ubG := math.Min(1.0-grid.Alpha, bounds[l.offGamma][1])
		if ubG < lbG {
			ubG = lbG
		}
		x0[l.offGamma] = (grid.Gamma - lbG) / (ubG - lbG)
		x0[l.offGamma] = clamp01(x0[l.offGamma])
	}

	// Level, trend
	x0[l.offLevel] = initLevel
	if l.offTrend >= 0 {
		x0[l.offTrend] = initTrend
	}

	// Phi: default to 0.99 (undamped-ish starting point)
	if l.offPhi >= 0 {
		x0[l.offPhi] = 0.99
	}

	// Seasonal: initial heuristic values
	if l.offSeasonal >= 0 {
		copy(x0[l.offSeasonal:l.offSeasonal+m], initSeasonal)
	}

	// 6. Build objective function (closure over y, c, l, bounds)
	objective := makeFortranObjective(y, c, l, bounds)

	// 7. Build finite-difference gradient
	fdGrad := makeFDGradientFortran(objective, l.nCompact)

	// 8. Create go-lbfgsb solver
	solver := lbfgsb.NewLbfgsb(l.nCompact)
	solver.SetBounds(bounds)
	solver.SetFTolerance(1e-6)
	solver.SetGTolerance(1e-6)

	// 9. Run L-BFGS-B
	gof := lbfgsb.GeneralObjectiveFunction{
		Function: objective,
		Gradient: fdGrad,
	}

	// Try multiple starts for robustness, keep best.
	// Select nStarts based on model complexity: more params = more starts.
	nStarts := 3
	if hasSeasonal && hasTrend {
		nStarts = 8
	} else if hasSeasonal {
		nStarts = 6
	} else if hasTrend {
		nStarts = 6
	}

	bestSSE := math.Inf(1)
	bestX := make([]float64, l.nCompact)
	copy(bestX, x0)

	for start := 0; start < nStarts; start++ {
		x := make([]float64, l.nCompact)
		copy(x, x0)

		switch {
		case start == 0:
			// Start 0: grid optimum, no perturbation
		case start == 1:
			// Start 1: zero smoothing (α=β=γ=0) — often optimal for short series
			for j := 0; j < l.nSmooth; j++ {
				x[j] = 0.01 // near zero, maps to ≈lBound
			}
			optLvl, optTr, optSeas := OptimalZeroSmoothingInit(y, c)
			x[l.offLevel] = optLvl
			if l.offTrend >= 0 {
				x[l.offTrend] = optTr
			}
			if l.offSeasonal >= 0 {
				copy(x[l.offSeasonal:l.offSeasonal+m], optSeas)
			}
		case start%2 == 0:
			// Even starts: near-grid perturbation
			perturbFortranStart(x, l, dataRange, start)
		default:
			// Odd starts: wide random jump (escape local minima)
			if l.nSmooth > 0 {
				x[0] = simpleHash(float64(start) * 13.7)
			}
			if l.offBeta >= 0 {
				x[l.offBeta] = simpleHash(float64(start) * 17.3)
			}
			if l.offGamma >= 0 {
				x[l.offGamma] = simpleHash(float64(start) * 19.1)
			}
			x[l.offLevel] += (simpleHash(float64(start)*23.7) - 0.5) * dataRange
			if l.offTrend >= 0 {
				x[l.offTrend] += (simpleHash(float64(start)*29.3) - 0.5) * dataRange * 0.1
			}
		}

		minimum, status := solver.Minimize(gof, x)

		if status.Code != lbfgsb.SUCCESS && status.Code != lbfgsb.APPROXIMATE && status.Code != lbfgsb.WARNING {
			// Try objective at final position even on error
			fval := objective(x)
			if !math.IsInf(fval, 1) && !math.IsNaN(fval) && fval < bestSSE {
				bestSSE = fval
				copy(bestX, x)
			}
			continue
		}

		if minimum.F < bestSSE {
			bestSSE = minimum.F
			copy(bestX, minimum.X)
		}
	}

	// 10. Convert best compact vector to Params
	params := compactToParams(bestX, c, l, bounds)

	return gridToResultFull(y, c, params, bestSSE)
}

// ---------------------------------------------------------------------------
// Objective function
// ---------------------------------------------------------------------------

func makeFortranObjective(y []float64, c Config, l layout, bounds [][2]float64) func([]float64) float64 {
	return func(x []float64) float64 {
		params := compactToParams(x, c, l, bounds)
		raw := engine(y, params, c, 0)
		return sumSquaredErrors(y, raw.fittedValues)
	}
}

// compactToParams converts a compact vector to a Params struct.
func compactToParams(x []float64, c Config, l layout, bounds [][2]float64) Params {
	m := c.SeasonalPeriods

	// Extract smoothing params from (0,1) space
	alpha01 := x[l.offAlpha]
	beta01 := 0.0
	gamma01 := 0.0
	if l.offBeta >= 0 {
		beta01 = x[l.offBeta]
	}
	if l.offGamma >= 0 {
		gamma01 = x[l.offGamma]
	}

	// Apply to_restricted to get actual constrained values
	alpha, beta, gamma := toRestricted(alpha01, beta01, gamma01, &l, bounds)

	// Phi
	phi := 1.0
	if l.offPhi >= 0 {
		phi = x[l.offPhi]
	}

	// Seasonal
	var seasonal []float64
	if l.offSeasonal >= 0 {
		seasonal = make([]float64, m)
		copy(seasonal, x[l.offSeasonal:l.offSeasonal+m])
	}

	// Trend
	trend := 0.0
	if l.offTrend >= 0 {
		trend = x[l.offTrend]
	}

	return Params{
		Alpha:           alpha,
		Beta:            beta,
		Gamma:           gamma,
		Phi:             phi,
		InitialLevel:    x[l.offLevel],
		InitialTrend:    trend,
		InitialSeasonal: seasonal,
	}
}

// ---------------------------------------------------------------------------
// Finite-difference gradient
// ---------------------------------------------------------------------------

func makeFDGradientFortran(objFunc func([]float64) float64, n int) func([]float64) []float64 {
	const h = 1e-7
	return func(x []float64) []float64 {
		grad := make([]float64, n)
		xCopy := make([]float64, n)
		copy(xCopy, x)
		for i := 0; i < n; i++ {
			orig := xCopy[i]
			xCopy[i] = orig + h
			fplus := objFunc(xCopy)
			xCopy[i] = orig - h
			fminus := objFunc(xCopy)
			grad[i] = (fplus - fminus) / (2 * h)
			xCopy[i] = orig
		}
		return grad
	}
}

// ---------------------------------------------------------------------------
// Multi-start perturbation
// ---------------------------------------------------------------------------

// perturbFortranStart adds controlled noise to the starting point for
// multi-start diversity.
func perturbFortranStart(x []float64, l layout, dataScale float64, seed int) {
	factor := float64(seed) * 0.25
	// Perturb smooth params (in 0,1 space) — small noise
	for j := 0; j < l.nSmooth; j++ {
		noise := (simpleHash(float64(j+1)*float64(seed)*1.7) - 0.5) * 0.2 * factor
		x[j] = clamp01(x[j] + noise)
	}
	// Perturb level
	if !math.IsInf(math.Abs(x[l.offLevel]), 0) {
		x[l.offLevel] += (simpleHash(float64(seed)*3.1) - 0.5) * dataScale * 0.2 * factor
	}
	// Perturb trend
	if l.offTrend >= 0 && !math.IsInf(math.Abs(x[l.offTrend]), 0) {
		x[l.offTrend] += (simpleHash(float64(seed)*5.3) - 0.5) * dataScale * 0.02 * factor
	}
	// Perturb phi
	if l.offPhi >= 0 {
		noise := (simpleHash(float64(seed)*7.7) - 0.5) * 0.05 * factor
		x[l.offPhi] = clamp(x[l.offPhi]+noise, defaultPhiLower, defaultPhiUpper)
	}
	// Perturb seasonal
	if l.offSeasonal >= 0 {
		end := x[l.offSeasonal:]
		for j := range end {
			end[j] += (simpleHash(float64(j+1)*float64(seed)*11.3) - 0.5) * dataScale * 0.1 * factor
		}
	}
}

// simpleHash is a fast deterministic hash for perturbation diversity.
// Not cryptographic — just enough to avoid correlated perturbations.
func simpleHash(f float64) float64 {
	x := f*2654435761 + 0.5
	return x - math.Floor(x)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

func clamp01(v float64) float64 {
	if v < 0.01 {
		return 0.01
	}
	if v > 0.99 {
		return 0.99
	}
	return v
}

func clamp(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func minVal(y []float64) float64 {
	m := math.Inf(1)
	for _, v := range y {
		if v < m {
			m = v
		}
	}
	return m
}

func maxVal(y []float64) float64 {
	m := math.Inf(-1)
	for _, v := range y {
		if v > m {
			m = v
		}
	}
	return m
}

// gridToResultFull converts final optimized parameters to an OptimizeResult.
// Moved from optimizer_lbfgs.go for the Fortran-only build.
func gridToResultFull(y []float64, c Config, params Params, sse float64) OptimizeResult {
	hasTrend := c.HasTrend()
	hasSeasonal := c.HasSeasonal()
	m := c.SeasonalPeriods

	mask := make([]bool, 6+m)
	for i := range mask {
		mask[i] = true
	}
	if !hasTrend {
		mask[1] = false
		mask[4] = false
	}
	if !hasSeasonal {
		mask[2] = false
	}
	if !c.DampedTrend {
		mask[5] = false
	}

	return OptimizeResult{Params: params, Mask: mask, SSE: sse, GridSSE: sse}
}
