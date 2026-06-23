//go:build ignore

package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/linj/holtwinters/holtwinters"
)

type BacktestData struct {
	Name     string    `json:"name"`
	Train    []float64 `json:"train"`
	Actual   []float64 `json:"actual"`
	Forecast []float64 `json:"forecast"`
	Params   struct {
		Alpha           float64   `json:"alpha"`
		Beta            float64   `json:"beta"`
		Gamma           float64   `json:"gamma"`
		Phi             float64   `json:"phi"`
		InitialLevel    float64   `json:"initial_level"`
		InitialTrend    float64   `json:"initial_trend"`
		InitialSeasonal []float64 `json:"initial_seasonal"`
	} `json:"params"`
	Config struct {
		Trend           string `json:"trend"`
		Seasonal        string `json:"seasonal"`
		DampedTrend     bool   `json:"damped_trend"`
		SeasonalPeriods int    `json:"seasonal_periods"`
	} `json:"config"`
}

type GoResult struct {
	Name           string    `json:"name"`
	GoForecast     []float64 `json:"go_forecast"`
	PyVsGoMaxDiff  float64   `json:"py_vs_go_max_diff"`
	PyVsGoMAPE     float64   `json:"py_vs_go_mape"`
	GoMAPE         float64   `json:"go_vs_actual_mape"`
	GoRMSE         float64   `json:"go_vs_actual_rmse"`
}

func main() {
	files, _ := filepath.Glob("data/*.json")
	results := make([]GoResult, 0)

	for _, fpath := range files {
		if strings.Contains(fpath, "all_results") {
			continue
		}

		data, _ := os.ReadFile(fpath)
		var bt BacktestData
		json.Unmarshal(data, &bt)

		config := holtwinters.Config{
			Trend:           holtwinters.TrendAdd,
			Seasonal:        holtwinters.SeasonalAdd,
			DampedTrend:     bt.Config.DampedTrend,
			SeasonalPeriods: bt.Config.SeasonalPeriods,
			InitMethod:      holtwinters.InitEstimated,
		}
		params := holtwinters.Params{
			Alpha:           bt.Params.Alpha,
			Beta:            bt.Params.Beta,
			Gamma:           bt.Params.Gamma,
			Phi:             bt.Params.Phi,
			InitialLevel:    bt.Params.InitialLevel,
			InitialTrend:    bt.Params.InitialTrend,
			InitialSeasonal: bt.Params.InitialSeasonal,
		}

		model, err := holtwinters.NewWithData(bt.Train, config)
		if err != nil {
			fmt.Printf("FAIL %s: %v\n", bt.Name, err)
			continue
		}
		result, err := model.Forecast(bt.Train, params, len(bt.Actual))
		if err != nil {
			fmt.Printf("FAIL %s: %v\n", bt.Name, err)
			continue
		}

		// Py vs Go
		maxDiff := 0.0
		pyVsGoMAPE := 0.0
		for i := range result.ForecastValues {
			diff := math.Abs(result.ForecastValues[i] - bt.Forecast[i])
			if diff > maxDiff {
				maxDiff = diff
			}
			if math.Abs(bt.Forecast[i]) > 1e-10 {
				pyVsGoMAPE += diff / math.Abs(bt.Forecast[i])
			}
		}
		pyVsGoMAPE = pyVsGoMAPE / float64(len(result.ForecastValues)) * 100

		// Go vs Actual
		goMAPE := 0.0
		goRMSE := 0.0
		for i := range result.ForecastValues {
			diff := math.Abs(result.ForecastValues[i] - bt.Actual[i])
			goRMSE += diff * diff
			if math.Abs(bt.Actual[i]) > 1e-10 {
				goMAPE += diff / math.Abs(bt.Actual[i])
			}
		}
		goMAPE = goMAPE / float64(len(bt.Actual)) * 100
		goRMSE = math.Sqrt(goRMSE / float64(len(bt.Actual)))

		r := GoResult{
			Name:          bt.Name,
			GoForecast:    result.ForecastValues,
			PyVsGoMaxDiff: maxDiff,
			PyVsGoMAPE:    pyVsGoMAPE,
			GoMAPE:        goMAPE,
			GoRMSE:        goRMSE,
		}
		results = append(results, r)

		fmt.Printf("%-35s | Py vs Go: max_diff=%.2e MAPE=%.4f%% | Go vs Actual: MAPE=%.2f%% RMSE=%.4f\n",
			bt.Name, maxDiff, pyVsGoMAPE, goMAPE, goRMSE)

		// Save individual Go output
		out, _ := json.MarshalIndent(r, "", "  ")
		outPath := strings.Replace(fpath, ".json", "_go.json", 1)
		os.WriteFile(outPath, out, 0644)
	}

	// Summary
	summary, _ := json.MarshalIndent(results, "", "  ")
	os.WriteFile("data/go_results.json", summary, 0644)
	fmt.Printf("\nSaved %d Go results to data/\n", len(results))
}
