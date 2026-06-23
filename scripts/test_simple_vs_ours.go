//go:build ignore
// Compare simple HW vs our holtwinters on S_M30_E5
package main

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"time"

	"gonum.org/v1/gonum/optimize"

	"github.com/linj/holtwinters/holtwinters"
)

// === Simple HW (the proposed implementation) ===

func sigmoid(x float64) float64 { return 1.0 / (1.0 + math.Exp(-x)) }

func simpleSSE(data []float64, m int, x []float64) float64 {
	alpha, beta, gamma, phi := sigmoid(x[0]), sigmoid(x[1]), sigmoid(x[2]), sigmoid(x[3])
	n := len(data)
	lvl := make([]float64, n)
	tr := make([]float64, n)
	seas := make([]float64, n)

	sum1 := 0.0
	for i := 0; i < m; i++ { sum1 += data[i] }
	lvl[0] = sum1 / float64(m)
	sum2 := 0.0
	for i := m; i < 2*m; i++ { sum2 += data[i] }
	tr[0] = (sum2/float64(m) - lvl[0]) / float64(m)
	for i := 0; i < m; i++ { seas[i] = data[i] - lvl[0] }

	sse := 0.0
	for t := 1; t < n; t++ {
		ls := t - m
		if ls < 0 { ls += m }
		yhat := lvl[t-1] + phi*tr[t-1] + seas[ls]
		l := alpha*(data[t]-seas[ls]) + (1-alpha)*(lvl[t-1]+phi*tr[t-1])
		b := beta*(l-lvl[t-1]) + (1-beta)*phi*tr[t-1]
		s := gamma*(data[t]-lvl[t-1]-phi*tr[t-1]) + (1-gamma)*seas[ls]
		lvl[t], tr[t], seas[t] = l, b, s
		sse += (data[t] - yhat) * (data[t] - yhat)
	}
	return sse
}

func fitSimple(data []float64, m int) (alpha, beta, gamma, phi, sse float64) {
	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	bestSSE := math.MaxFloat64
	var bestX []float64

	for i := 0; i < 20; i++ {
		initX := []float64{rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64()}
		problem := optimize.Problem{Func: func(x []float64) float64 { return simpleSSE(data, m, x) }}
		result, err := optimize.Minimize(problem, initX, &optimize.Settings{MajorIterations: 1000}, &optimize.NelderMead{})
		if err == nil && result.F < bestSSE {
			bestSSE = result.F
			bestX = result.X
		}
	}

	if bestX == nil {
		return 0, 0, 0, 0, math.Inf(1)
	}
	return sigmoid(bestX[0]), sigmoid(bestX[1]), sigmoid(bestX[2]), sigmoid(bestX[3]), bestSSE
}

func main() {
	// Load S_M30_E5
	data, _ := os.ReadFile("test_data/S_M30_E5.json")
	var ds struct {
		Name   string `json:"name"`
		Warmup struct{ Data []float64 } `json:"warmup"`
	}
	json.Unmarshal(data, &ds)
	y := ds.Warmup.Data

	// Load Python reference
	pyData, _ := os.ReadFile("py_forecasts.json")
	var pyResults map[string]struct {
		Params struct{ Alpha, Beta, Gamma, Phi float64 } `json:"params"`
		SSE   float64
	}
	json.Unmarshal(pyData, &pyResults)
	py := pyResults["S_M30_E5"]

	// 1. Simple HW
	fmt.Println("=== Simple HW (4-param NelderMead) ===")
	a, b, g, p, sse := fitSimple(y, 15)
	fmt.Printf("α=%.6f β=%.6f γ=%.6f φ=%.6f SSE=%.4f\n", a, b, g, p, sse)

	// 2. Our holtwinters
	fmt.Println("\n=== Our holtwinters (OptimizeBest) ===")
	c := holtwinters.Config{
		Trend: holtwinters.TrendAdd, Seasonal: holtwinters.SeasonalAdd,
		DampedTrend: true, SeasonalPeriods: 15, InitMethod: holtwinters.InitEstimated,
	}
	model, _ := holtwinters.NewWithData(y, c)
	result, _ := model.Fit(y, nil)
	fmt.Printf("α=%.6f β=%.6f γ=%.6f φ=%.6f SSE=%.4f\n",
		result.Params.Alpha, result.Params.Beta, result.Params.Gamma, result.Params.Phi, result.SSE)

	// 3. Python reference
	fmt.Println("\n=== Python statsmodels ===")
	fmt.Printf("α=%.6f β=%.6f γ=%.6f φ=%.6f SSE=%.4f\n",
		py.Params.Alpha, py.Params.Beta, py.Params.Gamma, py.Params.Phi, py.SSE)

	// 4. SSE ratios
	fmt.Println("\n=== Comparison ===")
	fmt.Printf("Simple/Python SSE: %.4f\n", sse/py.SSE)
	fmt.Printf("Ours/Python SSE:   %.4f\n", result.SSE/py.SSE)
}
