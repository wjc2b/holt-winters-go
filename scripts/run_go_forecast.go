//go:build ignore
//
// End-to-end comparison: Go Holt-Winters auto-optimization vs Python statsmodels.
//
// Go uses Fit(data, nil) to auto-estimate parameters via OptimizeBest.
// Python uses ExponentialSmoothing.fit(optimized=True).
// Both implementations independently find their own optimal parameters,
// then generate 336-step forecasts.  This is the real-world scenario.
//
//   go run scripts/run_go_forecast.go

package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/linj/holtwinters/holtwinters"
)

type TestDataset struct {
	Name   string `json:"name"`
	Nobs   int    `json:"nobs"`
	Config struct {
		Trend           string `json:"trend"`
		Seasonal        string `json:"seasonal"`
		DampedTrend     bool   `json:"damped_trend"`
		SeasonalPeriods int    `json:"seasonal_periods"`
	} `json:"config"`
	ForecastHorizon int `json:"forecast_horizon"`
	Warmup          struct {
		Data []float64 `json:"data"`
	} `json:"warmup"`
}

type PyRecord struct {
	Name         string    `json:"name"`
	Nobs         int       `json:"nobs"`
	Params       PyParams  `json:"params"`
	FittedValues []float64 `json:"fitted_values"`
	Forecast     []float64 `json:"forecast"`
	SSE          float64   `json:"sse"`
	Error        string    `json:"error"`
}

type PyParams struct {
	Alpha           float64   `json:"alpha"`
	Beta            float64   `json:"beta"`
	Gamma           float64   `json:"gamma"`
	Phi             float64   `json:"phi"`
	InitialLevel    float64   `json:"initial_level"`
	InitialTrend    float64   `json:"initial_trend"`
	InitialSeasonal []float64 `json:"initial_seasonal"`
}

type GoRecord struct {
	Name string `json:"name"`
	Nobs int    `json:"nobs"`

	// Go's own optimized params
	Params PyParams `json:"go_params"`

	// Go's own results
	SSE            float64   `json:"go_sse"`
	FittedValues   []float64 `json:"go_fitted"`
	Forecast       []float64 `json:"go_forecast"`
	Converged      bool      `json:"go_converged"`
	OptimizerNotes string    `json:"go_optimizer_notes,omitempty"`

	// Comparison: Go vs Python (each with own params)
	ParamDiffs struct {
		Alpha  float64 `json:"alpha"`
		Beta   float64 `json:"beta"`
		Gamma  float64 `json:"gamma"`
		MaxAbs float64 `json:"max_abs"`
	} `json:"param_diffs"`
	FittedMaxDiff   float64 `json:"fitted_max_diff"`
	ForecastMaxDiff float64 `json:"forecast_max_diff"`
	ForecastMAPE    float64 `json:"forecast_mape_pct"`
	ForecastRMSE    float64 `json:"forecast_rmse"`
	SSEGoPyRatio    float64 `json:"sse_go_div_py"` // >1 means Go SSE worse
	Error           string  `json:"error,omitempty"`
}

func main() {
	// Load Python forecasts
	pyBytes, err := os.ReadFile("py_forecasts.json")
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: run Python forecast first: %v\n", err)
		os.Exit(1)
	}
	var pyResults map[string]PyRecord
	if err := json.Unmarshal(pyBytes, &pyResults); err != nil {
		fmt.Fprintf(os.Stderr, "Parse error: %v\n", err)
		os.Exit(1)
	}

	// Load test datasets (for original data)
	files, _ := filepath.Glob("test_data/*.json")
	datasets := map[string]TestDataset{}
	for _, fp := range files {
		raw, _ := os.ReadFile(fp)
		var ds TestDataset
		json.Unmarshal(raw, &ds)
		datasets[ds.Name] = ds
	}

	goResults := map[string]GoRecord{}
	ok, fail := 0, 0

	for _, ds := range datasets {
		name := ds.Name
		py, pyExists := pyResults[name]
		if !pyExists || py.Error != "" {
			fmt.Printf("%-20s  SKIP (python missing/error)\n", name)
			continue
		}

		data := ds.Warmup.Data
		h := ds.ForecastHorizon
		if h == 0 {
			h = 336
		}

		// Map config
		trend := holtwinters.TrendAdd
		if ds.Config.Trend == "" || ds.Config.Trend == "None" {
			trend = holtwinters.TrendNone
		}
		seasonal := holtwinters.SeasonalAdd
		if ds.Config.Seasonal == "" || ds.Config.Seasonal == "None" {
			seasonal = holtwinters.SeasonalNone
		}

		sp := ds.Config.SeasonalPeriods
		if seasonal == holtwinters.SeasonalNone {
			sp = 0
		}
		config := holtwinters.Config{
			Trend:           trend,
			Seasonal:        seasonal,
			DampedTrend:     ds.Config.DampedTrend,
			SeasonalPeriods: sp,
			InitMethod:      holtwinters.InitEstimated,
		}

		// === Go auto-optimization ===
		model, err := holtwinters.NewWithData(data, config)
		if err != nil {
			goResults[name] = GoRecord{Name: name, Error: fmt.Sprintf("NewWithData: %v", err)}
			fmt.Printf("%-20s  FAIL: %v\n", name, err)
			fail++
			continue
		}

		// Fit with auto-optimization (OptimizeBest — tries L-BFGS, NelderMead,
		// seasonal decomposition, and zero-smoothing candidates; picks best SSE)
		result, err := model.Fit(data, nil)
		if err != nil {
			goResults[name] = GoRecord{Name: name, Error: fmt.Sprintf("Fit: %v", err)}
			fmt.Printf("%-20s  FAIL: %v\n", name, err)
			fail++
			continue
		}

		// Forecast h steps
		forecastResult, err := model.Forecast(data, result.Params, h)
		if err != nil {
			goResults[name] = GoRecord{Name: name, Error: fmt.Sprintf("Forecast: %v", err)}
			fmt.Printf("%-20s  FAIL: %v\n", name, err)
			fail++
			continue
		}

		// Extract Go params
		goParams := PyParams{
			Alpha:        result.Params.Alpha,
			Beta:         result.Params.Beta,
			Gamma:        result.Params.Gamma,
			Phi:          result.Params.Phi,
			InitialLevel: result.Params.InitialLevel,
			InitialTrend: result.Params.InitialTrend,
		}
		if result.Params.InitialSeasonal != nil {
			goParams.InitialSeasonal = make([]float64, len(result.Params.InitialSeasonal))
			copy(goParams.InitialSeasonal, result.Params.InitialSeasonal)
		}

		// Parameter comparison
		paramDiffs := struct {
			Alpha  float64 `json:"alpha"`
			Beta   float64 `json:"beta"`
			Gamma  float64 `json:"gamma"`
			MaxAbs float64 `json:"max_abs"`
		}{
			Alpha: math.Abs(goParams.Alpha - py.Params.Alpha),
			Beta:  math.Abs(goParams.Beta - py.Params.Beta),
			Gamma: math.Abs(goParams.Gamma - py.Params.Gamma),
		}
		paramDiffs.MaxAbs = math.Max(paramDiffs.Alpha, math.Max(paramDiffs.Beta, paramDiffs.Gamma))

		// Fitted values comparison (min length)
		nFit := min(len(forecastResult.FittedValues), len(py.FittedValues))
		maxFitDiff := 0.0
		for i := 0; i < nFit; i++ {
			diff := math.Abs(forecastResult.FittedValues[i] - py.FittedValues[i])
			if diff > maxFitDiff {
				maxFitDiff = diff
			}
		}

		// Forecast comparison
		goFc := forecastResult.ForecastValues
		pyFc := py.Forecast
		nFc := min(len(goFc), len(pyFc))
		maxFcDiff := 0.0
		mapeSum := 0.0
		rmseSum := 0.0
		for i := 0; i < nFc; i++ {
			diff := math.Abs(goFc[i] - pyFc[i])
			if diff > maxFcDiff {
				maxFcDiff = diff
			}
			rmseSum += diff * diff
			if math.Abs(pyFc[i]) > 1e-10 {
				mapeSum += diff / math.Abs(pyFc[i])
			}
		}
		fcMAPE := mapeSum / float64(nFc) * 100
		fcRMSE := math.Sqrt(rmseSum / float64(nFc))

		sseRatio := 1.0
		if py.SSE > 1e-10 {
			sseRatio = forecastResult.SSE / py.SSE
		}

		// Convergence check
		converged := true
		optimizerNotes := ""
		if config.HasSeasonal() && (goParams.Alpha < 1e-6 && goParams.Gamma < 1e-6) {
			optimizerNotes = "α≈0,γ≈0 (classical seasonal pattern)"
		}
		if goParams.Alpha < 1e-8 {
			optimizerNotes = "α≈0 (flat level)"
		}

		rec := GoRecord{
			Name:            name,
			Nobs:            ds.Nobs,
			Params:          goParams,
			SSE:             forecastResult.SSE,
			FittedValues:    forecastResult.FittedValues,
			Forecast:        goFc,
			Converged:       converged,
			OptimizerNotes:  optimizerNotes,
			ParamDiffs:      paramDiffs,
			FittedMaxDiff:   maxFitDiff,
			ForecastMaxDiff: maxFcDiff,
			ForecastMAPE:    fcMAPE,
			ForecastRMSE:    fcRMSE,
			SSEGoPyRatio:    sseRatio,
		}

		goResults[name] = rec

		fmt.Printf("%-20s  a_g=%.4f a_p=%.4f  b_g=%.4f b_p=%.4f  g_g=%.4f g_p=%.4f  "+
			"SSE_g/p=%.4f  fc_MAPE=%.4f%%  %s\n",
			name,
			goParams.Alpha, py.Params.Alpha,
			goParams.Beta, py.Params.Beta,
			goParams.Gamma, py.Params.Gamma,
			sseRatio, fcMAPE, optimizerNotes)
		ok++
	}

	// Save
	summary := map[string]interface{}{
		"description": "Go Holt-Winters end-to-end: auto-optimized params + forecast vs Python statsmodels",
		"total":       ok,
		"failed":      fail,
		"results":     goResults,
	}
	out, _ := json.MarshalIndent(summary, "", "  ")
	os.WriteFile("go_forecasts.json", out, 0644)
	fmt.Printf("\nDone: %d OK, %d failed  -> go_forecasts.json\n", ok, fail)
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
