package holtwinters

import (
	"math"
	"math/rand"
	"runtime"
	"sync"

	"gonum.org/v1/gonum/optimize"
)

// refineNelderMeadConcurrent runs multi-start NelderMead on smoothing params
// using goroutines for parallel execution.  Each worker pulls a start point
// from a channel, runs NelderMead to convergence, and updates the global best.
func refineNelderMeadConcurrent(y []float64, c Config, grid GridSearchResult,
	initLevel, initTrend float64, initSeasonal []float64, nParams int) OptimizeResult {

	hasTrend := c.HasTrend()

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

	nWorkers := runtime.GOMAXPROCS(0)
	nStarts := nWorkers * 3
	if nStarts < 4 {
		nStarts = 4
	}
	if nStarts > 20 {
		nStarts = 20
	}

	var mu sync.Mutex
	bestSSE := math.Inf(1)
	bestX := make([]float64, nParams)
	copy(bestX, x0)

	startCh := make(chan []float64, nStarts)
	startCh <- x0
	for i := 1; i < nStarts; i++ {
		sx := make([]float64, nParams)
		for j := range sx {
			sx[j] = rand.Float64()*6.0 - 3.0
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
				problem := optimize.Problem{Func: objFunc}
				settings := &optimize.Settings{
					MajorIterations: 200,
					Converger: &optimize.FunctionConverge{
						Absolute: 1e-12, Iterations: 30,
					},
				}
				result, err := optimize.Minimize(problem, sx, settings, &optimize.NelderMead{})
				if err != nil {
					continue
				}
				mu.Lock()
				if result.F < bestSSE {
					bestSSE = result.F
					copy(bestX, result.X)
				}
				mu.Unlock()
			}
		}()
	}
	wg.Wait()

	optAlpha := ToRestricted(bestX[0])
	optBeta := 0.0
	if hasTrend {
		optBeta = ToRestricted(bestX[1])
		if optBeta > optAlpha {
			optBeta = optAlpha
		}
	}
	return gridToResult(y, c,
		GridSearchResult{Alpha: optAlpha, Beta: optBeta, Gamma: 0, SSE: bestSSE},
		initLevel, initTrend, initSeasonal)
}
