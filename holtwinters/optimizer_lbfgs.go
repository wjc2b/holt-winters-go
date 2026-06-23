package holtwinters

import (
	"math"
	"math/rand"
	"runtime"
	"sync"

	"gonum.org/v1/gonum/optimize"
)

// OptimizerType selects the optimization algorithm used by Fit.
type OptimizerType string

const (
	OptimizerDefault    OptimizerType = ""
	OptimizerNelderMead OptimizerType = "nelder-mead"
	OptimizerLBFGS      OptimizerType = "lbfgs"
	OptimizerFortran    OptimizerType = "fortran"
	OptimizerBest       OptimizerType = "best"
)

// --- Full-parameter L-BFGS optimizer (matching Python statsmodels) ---
//
// Python statsmodels _optimize_parameters optimizes the FULL parameter vector
// in a single L-BFGS-B run:
//
//	[α, β, γ, level, trend, φ, s₀, ..., s_{m-1}]
//
// where level, trend, and all seasonal values are optimized jointly with the
// smoothing parameters.  Previous Go version only optimized α,β,γ and kept
// level/trend/seasonal fixed at InitValues — this missed the fact that Python's
// optimizer adjusts initial values to squeeze out lower SSE.
//
// The engine is LINEAR in (level, trend, seasonal) when α,β,γ are fixed, so
// the joint gradient is straightforward:
//
//	∂SSE/∂level   = -2·Σ res[t]
//	∂SSE/∂trend   = -2·Σ res[t]·C_t     (C_t = φᵗ + Σ φᵏ)
//	∂SSE/∂s[j]    = -2·Σ_{t%m=j} res[t]
//	∂SSE/∂φ       = finite-difference
//	∂SSE/∂α,β,γ   = forward-mode AD (existing)
//
// Unconstrained parameter layout (additive models):
//
//	[0]                    x_α      sigmoid → [0, 1]
//	[1]  (if hasTrend)     x_β      sigmoid → [0, 1]
//	[2]  (if hasSeasonal)  x_γ      sigmoid → [0, 1]
//	[nSmooth]              level    identity (unbounded)
//	[+1] (if hasTrend)     trend    identity (unbounded)
//	[+1] (if damped)       x_φ      sigmoid → [0.8, 0.995]
//	[+1..+m] (if seasonal) s[0..m-1] identity (unbounded)

func OptimizeLBFGS(y []float64, c Config, gridPoints int) OptimizeResult {
	if gridPoints <= 0 {
		gridPoints = 20
	}

	hasTrend := c.HasTrend()
	hasSeasonal := c.HasSeasonal()
	damped := c.DampedTrend
	m := c.SeasonalPeriods
	initLevel, initTrend, initSeasonal := InitValues(y, c)

	// Grid search for starting α,β,γ
	grid := GridSearch(y, c, gridPoints)

	// --- Build parameter layout ---
	// Offsets into the unconstrained parameter vector
	offAlpha := 0
	offBeta := -1
	offGamma := -1
	offLevel := 1
	if hasTrend {
		offBeta = 1
		offLevel++
	}
	if hasSeasonal {
		offGamma = offLevel - 1 // before level
		if offBeta >= 0 {
			offGamma = offBeta + 1
		} else {
			offGamma = 1
		}
		offLevel = offGamma + 1
	}
	offTrend := -1
	if hasTrend {
		offTrend = offLevel
		offLevel++
	}
	offPhi := -1
	if damped {
		offPhi = offLevel
		offLevel++
	}
	offSeasonal := -1
	if hasSeasonal {
		offSeasonal = offLevel
	}

	nSmooth := 1
	if hasTrend {
		nSmooth++
	}
	if hasSeasonal {
		nSmooth++
	}
	nParams := nSmooth + 1 // smoothing + level
	if hasTrend {
		nParams++ // trend
	}
	if damped {
		nParams++ // phi
	}
	if hasSeasonal {
		nParams += m // seasonal
	}

	// Build starting point
	x0 := make([]float64, nParams)
	x0[offAlpha] = ToUnrestricted(grid.Alpha)
	if offBeta >= 0 {
		x0[offBeta] = ToUnrestricted(grid.Beta)
	}
	if offGamma >= 0 {
		x0[offGamma] = ToUnrestricted(grid.Gamma)
	}
	x0[offLevel] = initLevel
	if offTrend >= 0 {
		x0[offTrend] = initTrend
	}
	if offPhi >= 0 {
		// φ ∈ [0.8, 0.995], map to [0,1] via φ = 0.8 + 0.195·σ(x)
		phi01 := (0.99 - 0.8) / 0.195
		x0[offPhi] = ToUnrestricted(phi01)
	}
	if offSeasonal >= 0 {
		copy(x0[offSeasonal:offSeasonal+m], initSeasonal)
	}

	// Objective: unconstrained params → SSE
	objFunc := func(x []float64) float64 {
		params, _ := unpackFullParams(x, c, offAlpha, offBeta, offGamma, offLevel, offTrend, offPhi, offSeasonal)
		raw := engine(y, params, c, 0)
		return sumSquaredErrors(y, raw.fittedValues)
	}

	// Gradient
	var gradFunc func(grad, x []float64)
	if supportsAnalyticalGrad(c) {
		gradFunc = func(grad, x []float64) {
			computeFullGradient(y, c, x, grad, offAlpha, offBeta, offGamma, offLevel, offTrend, offPhi, offSeasonal)
		}
	} else {
		gradFunc = makeFDGradient(objFunc, nParams)
	}

	// L-BFGS settings
	settings := &optimize.Settings{
		GradientThreshold: 1e-10,
		MajorIterations:   5000,
		Converger: &optimize.FunctionConverge{
			Absolute: 1e-14, Relative: 0, Iterations: 500,
		},
	}

	// Concurrent multi-start via goroutines.
	// Each goroutine pulls a perturbed start point from a channel and runs L-BFGS.
	// Total starts: 2 × GOMAXPROCS, bounded to [4, 24].
	nWorkers := runtime.GOMAXPROCS(0)
	nStarts := nWorkers * 2
	if nStarts < 4 {
		nStarts = 4
	}
	if nStarts > 24 {
		nStarts = 24
	}

	var mu sync.Mutex
	bestSSE := math.Inf(1)
	bestX := make([]float64, nParams)
	copy(bestX, x0)
	dataStd := stddev(y)

	// Generate start points
	startCh := make(chan []float64, nStarts)
	startCh <- x0 // first = grid optimum
	for i := 1; i < nStarts; i++ {
		sx := make([]float64, nParams)
		copy(sx, x0)
		// Diverse perturbations: mixture of grid-nearby and fully random.
		// For small nParams (L/M type), also try completely random points
		// to escape the basin around the grid optimum (which tends to trap α at ~0.039).
		if i <= nStarts/2 {
			// Near-grid perturbations
			scale := 0.5 + float64(i)*0.5
			for j := 0; j < nParams; j++ {
				if j < nSmooth || (offPhi >= 0 && j == offPhi) {
					sx[j] = x0[j] + rand.NormFloat64()*scale
				} else {
					sx[j] = x0[j] + rand.NormFloat64()*dataStd*0.05
				}
			}
		} else {
			// Fully random starts (escape grid basin)
			for j := 0; j < nParams; j++ {
				if j < nSmooth || (offPhi >= 0 && j == offPhi) {
					sx[j] = rand.NormFloat64() * 3.0 // wide exploration
				} else {
					sx[j] = rand.NormFloat64() * dataStd * 0.5
				}
			}
		}
		startCh <- sx
	}
	close(startCh)

	var wg sync.WaitGroup
	for w := 0; w < nWorkers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for sx := range startCh {
				problem := optimize.Problem{Func: objFunc, Grad: gradFunc}
				x := make([]float64, nParams)
				copy(x, sx)

				result, err := optimize.Minimize(problem, x, settings, &optimize.LBFGS{Store: 10})
				localSSE := math.Inf(1)
				localX := make([]float64, nParams)
				if err != nil {
					lastLoss := objFunc(x)
					if math.IsInf(lastLoss, 1) || math.IsNaN(lastLoss) {
						continue
					}
					localSSE = lastLoss
					copy(localX, x)
				} else {
					localSSE = result.F
					copy(localX, result.X)
				}

				mu.Lock()
				if localSSE < bestSSE {
					bestSSE = localSSE
					copy(bestX, localX)
				}
				mu.Unlock()
			}
		}()
	}
	wg.Wait()

	// Convert best back to constrained params
	params, _ := unpackFullParams(bestX, c, offAlpha, offBeta, offGamma, offLevel, offTrend, offPhi, offSeasonal)

	return gridToResultFull(y, c, params, bestSSE)
}

// unpackFullParams extracts all constrained parameters from the unconstrained vector.
func unpackFullParams(x []float64, c Config, offAlpha, offBeta, offGamma, offLevel, offTrend, offPhi, offSeasonal int) (Params, float64) {
	m := c.SeasonalPeriods

	params := Params{
		Alpha: ToRestricted(x[offAlpha]),
		Phi:   1.0,
	}
	if c.DampedTrend {
		if offPhi >= 0 {
			phi01 := ToRestricted(x[offPhi])
			params.Phi = 0.8 + 0.195*phi01
		} else {
			params.Phi = 0.99
		}
	}
	if offBeta >= 0 {
		params.Beta = ToRestricted(x[offBeta])
	}
	if offGamma >= 0 {
		params.Gamma = ToRestricted(x[offGamma])
	}
	params.InitialLevel = x[offLevel]
	if offTrend >= 0 {
		params.InitialTrend = x[offTrend]
	}
	if offSeasonal >= 0 {
		params.InitialSeasonal = make([]float64, m)
		copy(params.InitialSeasonal, x[offSeasonal:offSeasonal+m])
	}

	return params, 0 // phi returned separately for legacy callers
}

// computeFullGradient computes the gradient of SSE w.r.t. all unconstrained params.
func computeFullGradient(y []float64, c Config, x, grad []float64, offAlpha, offBeta, offGamma, offLevel, offTrend, offPhi, offSeasonal int) {
	m := c.SeasonalPeriods
	nobs := len(y)

	// Extract params
	params, phi := unpackFullParams(x, c, offAlpha, offBeta, offGamma, offLevel, offTrend, offPhi, offSeasonal)
	_ = phi
	_ = m

	// Run engine once
	raw := engine(y, params, c, 0)
	res := make([]float64, nobs)
	for t := 0; t < nobs; t++ {
		res[t] = raw.fittedValues[t] - y[t]
	}

	// === Smoothing parameter gradients (existing forward-mode AD) ===
	smoothOnly := make([]float64, 3) // max 3 params
	// Pack just the smoothing x values
	sx := make([]float64, 0, 3)
	sx = append(sx, x[offAlpha])
	if offBeta >= 0 {
		sx = append(sx, x[offBeta])
	}
	if offGamma >= 0 {
		sx = append(sx, x[offGamma])
	}
	// We need a version of computeSmoothGradient that uses the actual init values
	// from params (not static initLevel/initTrend/initSeasonal)
	computeSmoothGradientFull(y, c, params, sx, smoothOnly)

	// Map back to full grad indices
	grad[offAlpha] = smoothOnly[0]
	si := 1
	if offBeta >= 0 {
		grad[offBeta] = smoothOnly[si]
		si++
	}
	if offGamma >= 0 {
		grad[offGamma] = smoothOnly[si]
		si++
	}

	// === Level gradient: ∂SSE/∂level = -2·Σ res[t] ===
	var sumRes float64
	for t := 0; t < nobs; t++ {
		sumRes += res[t]
	}
	grad[offLevel] = -2 * sumRes

	// === Trend gradient: ∂SSE/∂trend = -2·Σ res[t]·C_t ===
	if offTrend >= 0 {
		C := computeCt(nobs, params.Phi)
		var sumResC float64
		for t := 0; t < nobs; t++ {
			sumResC += res[t] * C[t]
		}
		grad[offTrend] = -2 * sumResC
	}

	// === Seasonal gradients: ∂SSE/∂s[j] = -2·Σ_{t%m=j} res[t] ===
	if offSeasonal >= 0 {
		for j := 0; j < m; j++ {
			var sumResJ float64
			for t := 0; t < nobs; t++ {
				if t%m == j {
					sumResJ += res[t]
				}
			}
			grad[offSeasonal+j] = -2 * sumResJ
		}
	}

	// === Phi gradient: finite difference ===
	if offPhi >= 0 {
		const eps = 1e-6
		xPlus := make([]float64, len(x))
		copy(xPlus, x)
		xPlus[offPhi] += eps
		paramsPlus, _ := unpackFullParams(xPlus, c, offAlpha, offBeta, offGamma, offLevel, offTrend, offPhi, offSeasonal)
		rawPlus := engine(y, paramsPlus, c, 0)
		ssePlus := sumSquaredErrors(y, rawPlus.fittedValues)

		xMinus := make([]float64, len(x))
		copy(xMinus, x)
		xMinus[offPhi] -= eps
		paramsMinus, _ := unpackFullParams(xMinus, c, offAlpha, offBeta, offGamma, offLevel, offTrend, offPhi, offSeasonal)
		rawMinus := engine(y, paramsMinus, c, 0)
		sseMinus := sumSquaredErrors(y, rawMinus.fittedValues)

		grad[offPhi] = (ssePlus - sseMinus) / (2 * eps)
	}
}

// computeCt returns C_t = φᵗ + Σ_{k=1}^{t} φᵏ for each time step.
// Used by both gradient computation and OLS initialization.
func computeCt(nobs int, phi float64) []float64 {
	C := make([]float64, nobs)
	var cumPhi float64
	for t := 0; t < nobs; t++ {
		cumPhi += math.Pow(phi, float64(t+1))
		C[t] = math.Pow(phi, float64(t)) + cumPhi
	}
	return C
}

// stddev returns the sample standard deviation of the slice.
func stddev(y []float64) float64 {
	if len(y) < 2 {
		return 1.0
	}
	mean := 0.0
	for _, v := range y {
		mean += v
	}
	mean /= float64(len(y))
	sumSq := 0.0
	for _, v := range y {
		d := v - mean
		sumSq += d * d
	}
	return math.Sqrt(sumSq / float64(len(y)-1))
}

// gridToResultFull converts optimization output to OptimizeResult using the
// actual optimized parameters (not just grid α,β,γ).
func gridToResultFull(y []float64, c Config, params Params, sse float64) OptimizeResult {
	hasTrend := c.HasTrend()
	hasSeasonal := c.HasSeasonal()
	m := c.SeasonalPeriods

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

	return OptimizeResult{Params: params, Mask: mask, SSE: sse, GridSSE: sse}
}

// computeSmoothGradientFull is like computeSmoothGradient but uses the params
// from the full parameter vector (with actual initial values).
func computeSmoothGradientFull(y []float64, c Config, p Params, x []float64, grad []float64) {
	hasTrend := c.HasTrend()
	hasSeasonal := c.HasSeasonal()
	alpha, beta, gamma := p.Alpha, p.Beta, p.Gamma
	phi := p.Phi
	alphac := 1 - alpha
	betac := 1 - beta
	gammac := 1 - gamma

	nobs := len(y)
	raw := engine(y, p, c, 0)
	lvl := raw.lvl
	bRaw := raw.b
	sRaw := raw.s
	m := c.SeasonalPeriods

	res := make([]float64, nobs)
	for t := 0; t < nobs; t++ {
		res[t] = raw.fittedValues[t] - y[t]
	}

	forwardPropagate := func(dl, db, ds []float64, directLvl, directB, directS func(int) float64) {
		for t := 1; t <= nobs; t++ {
			if hasSeasonal {
				dl[t] = directLvl(t) - alpha*ds[t-1] + alphac*(dl[t-1]+phi*db[t-1])
			} else {
				dl[t] = directLvl(t) + alphac*(dl[t-1]+phi*db[t-1])
			}
			if hasTrend {
				db[t] = directB(t) + beta*(dl[t]-dl[t-1]) + betac*phi*db[t-1]
			}
			if hasSeasonal {
				ds[t+m-1] = directS(t) - gamma*(dl[t-1]+phi*db[t-1]) + gammac*ds[t-1]
			}
		}
	}

	// ∂L/∂α
	{
		dl := make([]float64, nobs+1)
		db := make([]float64, nobs+1)
		ds := make([]float64, nobs+m)
		forwardPropagate(dl, db, ds,
			func(t int) float64 {
				if hasSeasonal {
					return y[t-1] - sRaw[t-1] - (lvl[t-1] + phi*bRaw[t-1])
				}
				return y[t-1] - (lvl[t-1] + phi*bRaw[t-1])
			},
			func(t int) float64 { return 0 },
			func(t int) float64 { return 0 },
		)
		grad[0] = accumulateSmoothGrad(res, dl, db, ds, hasTrend, hasSeasonal, nobs) * alpha * (1 - alpha)
	}

	si := 1
	if hasTrend {
		dl := make([]float64, nobs+1)
		db := make([]float64, nobs+1)
		ds := make([]float64, nobs+m)
		forwardPropagate(dl, db, ds,
			func(t int) float64 { return 0 },
			func(t int) float64 { return (lvl[t] - lvl[t-1]) - phi*bRaw[t-1] },
			func(t int) float64 { return 0 },
		)
		grad[si] = accumulateSmoothGrad(res, dl, db, ds, hasTrend, hasSeasonal, nobs) * beta * (1 - beta)
		si++
	}
	if hasSeasonal {
		dl := make([]float64, nobs+1)
		db := make([]float64, nobs+1)
		ds := make([]float64, nobs+m)
		forwardPropagate(dl, db, ds,
			func(t int) float64 { return 0 },
			func(t int) float64 { return 0 },
			func(t int) float64 { return (y[t-1] - lvl[t-1] - phi*bRaw[t-1]) - sRaw[t-1] },
		)
		grad[si] = accumulateSmoothGrad(res, dl, db, ds, hasTrend, hasSeasonal, nobs) * gamma * (1 - gamma)
	}
}

// computeSmoothGradient is the legacy interface for tests.
// It computes gradients for smoothing parameters only (α,β,γ) with fixed initial values.
func computeSmoothGradient(y []float64, c Config, initLevel, initTrend float64, initSeasonal []float64, x []float64, grad []float64) {
	// Build a temporary params with the caller's fixed initial values
	alpha, beta, gamma := smoothingFromX(x, c.HasTrend(), c.HasSeasonal())
	phi := 0.99
	if !c.DampedTrend {
		phi = 1.0
	}
	p := Params{
		Alpha: alpha, Beta: beta, Gamma: gamma, Phi: phi,
		InitialLevel: initLevel, InitialTrend: initTrend, InitialSeasonal: initSeasonal,
	}
	computeSmoothGradientFull(y, c, p, x, grad)
}

// --- Below: unchanged helper functions from original optimizer_lbfgs.go ---

func smoothingFromX(x []float64, hasTrend, hasSeasonal bool) (alpha, beta, gamma float64) {
	alpha = ToRestricted(x[0])
	pi := 1
	if hasTrend {
		beta = ToRestricted(x[pi])
		pi++
	}
	if hasSeasonal {
		gamma = ToRestricted(x[pi])
	}
	return
}

func makeFDGradient(objFunc func([]float64) float64, nParams int) func(grad, x []float64) {
	const eps = 1e-7
	return func(grad, x []float64) {
		xPlus := make([]float64, nParams)
		xMinus := make([]float64, nParams)
		for i := 0; i < nParams; i++ {
			copy(xPlus, x)
			copy(xMinus, x)
			xPlus[i] += eps
			xMinus[i] -= eps
			grad[i] = (objFunc(xPlus) - objFunc(xMinus)) / (2 * eps)
		}
	}
}

func supportsAnalyticalGrad(c Config) bool {
	if c.Trend == TrendMul || c.Seasonal == SeasonalMul {
		return false
	}
	return true
}

func accumulateSmoothGrad(res, dl, db, ds []float64, hasTrend, hasSeasonal bool, nobs int) float64 {
	var sum float64
	for t := 0; t < nobs; t++ {
		dFitted := dl[t]
		if hasTrend {
			dFitted += db[t]
		}
		if hasSeasonal {
			dFitted += ds[t]
		}
		sum += res[t] * dFitted
	}
	return 2 * sum
}
