//go:build ignore
package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"

	"github.com/linj/holtwinters/holtwinters"
)

func main() {
	data, _ := os.ReadFile("test_data/S_M24_E5.json")
	var ds struct {
		Warmup struct{ Data []float64 } `json:"warmup"`
		Config struct{ SeasonalPeriods int } `json:"config"`
	}
	json.Unmarshal(data, &ds)
	y := ds.Warmup.Data

	pyData, _ := os.ReadFile("py_forecasts.json")
	var pyResults map[string]struct {
		Params struct {
			Alpha           float64   `json:"alpha"`
			InitialLevel    float64   `json:"initial_level"`
			InitialTrend    float64   `json:"initial_trend"`
			InitialSeasonal []float64 `json:"initial_seasonal"`
		} `json:"params"`
		SSE float64 `json:"sse"`
	}
	json.Unmarshal(pyData, &pyResults)
	py := pyResults["S_M24_E5"]

	m := 12 // S_M24 has 12 seasonal periods
	c := holtwinters.Config{
		Trend: holtwinters.TrendAdd, Seasonal: holtwinters.SeasonalAdd,
		DampedTrend: true, SeasonalPeriods: m, InitMethod: holtwinters.InitEstimated,
	}

	// Test OLS-optimal init
	optLvl, optTr, optSeas := holtwinters.OptimalZeroSmoothingInit(y, c)
	fmt.Printf("OLS-opt: level=%.6f trend=%.6f\n", optLvl, optTr)
	fmt.Printf("Python:  level=%.6f trend=%.6f\n", py.Params.InitialLevel, py.Params.InitialTrend)

	// SSE for each phi
	for _, phi := range []float64{1.0, 0.99} {
		params := holtwinters.Params{
			Alpha: 0, Beta: 0, Gamma: 0, Phi: phi,
			InitialLevel: optLvl, InitialTrend: optTr, InitialSeasonal: optSeas,
		}
		model, _ := holtwinters.NewWithData(y, c)
		result, _ := model.Forecast(y, params, 0)
		fmt.Printf("  OLS φ=%.2f: SSE=%.4f\n", phi, result.SSE)
	}

	// SSE with Python's exact params
	pyParams := holtwinters.Params{
		Alpha: py.Params.Alpha, Beta: 0, Gamma: 0, Phi: 0.99,
		InitialLevel: py.Params.InitialLevel, InitialTrend: py.Params.InitialTrend,
		InitialSeasonal: py.Params.InitialSeasonal,
	}
	model, _ := holtwinters.NewWithData(y, c)
	result, _ := model.Forecast(y, pyParams, 0)
	fmt.Printf("Python exact: SSE=%.4f (ref=%.4f)\n", result.SSE, py.SSE)
	fmt.Printf("Python exact params: α=%.6f lvl=%.6f tr=%.6f\n",
		py.Params.Alpha, py.Params.InitialLevel, py.Params.InitialTrend)

	// Also compute: what OLS level/trend with Python seasonal values?
	pySeas := py.Params.InitialSeasonal
	pySeasCopy := make([]float64, len(pySeas))
	copy(pySeasCopy, pySeas)
	// Try Python seasonal + OLS level/trend
	// We need to solve for level,trend that minimize SSE with fixed seasonal
	n := len(y)
	// Precompute C_t for φ=0.99
	var cumSum float64
	bestLvl, bestTr, bestSSE := 0.0, 0.0, math.Inf(1)
	for _, phi := range []float64{1.0, 0.99} {
		C := make([]float64, n)
		cumSum = 0
		for t := 0; t < n; t++ {
			cumSum += math.Pow(phi, float64(t+1))
			C[t] = math.Pow(phi, float64(t)) + cumSum
		}
		// OLS: y[t] - s[t%m] = lvl*1 + tr*C[t]
		// X = [1, C[t]]
		var sx, sy, sxx, sxy float64
		for t := 0; t < n; t++ {
			detrended := y[t] - pySeasCopy[t%m]
			sx += C[t]
			sy += detrended
			sxx += C[t] * C[t]
			sxy += C[t] * detrended
		}
		denom := float64(n)*sxx - sx*sx
		if math.Abs(denom) > 1e-15 {
			lvl := (sy*sxx - sx*sxy) / denom
			tr := (float64(n)*sxy - sx*sy) / denom
			params := holtwinters.Params{
				Alpha: 0, Beta: 0, Gamma: 0, Phi: phi,
				InitialLevel: lvl, InitialTrend: tr, InitialSeasonal: pySeasCopy,
			}
			model, _ := holtwinters.NewWithData(y, c)
			result, _ := model.Forecast(y, params, 0)
			fmt.Printf("PySeas+OLS φ=%.2f: lvl=%.6f tr=%.6f SSE=%.4f\n", phi, lvl, tr, result.SSE)
			if result.SSE < bestSSE {
				bestSSE = result.SSE
				bestLvl = lvl
				bestTr = tr
			}
		}
	}
	fmt.Printf("Best: lvl=%.6f tr=%.6f SSE=%.4f\n", bestLvl, bestTr, bestSSE)
}
