//go:build ignore

package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"

	"github.com/linj/holtwinters/holtwinters"
)

type ForecastTest struct {
	Data     []float64 `json:"data"`
	Params   struct {
		Alpha           float64   `json:"alpha"`
		Beta            float64   `json:"beta"`
		Gamma           float64   `json:"gamma"`
		Phi             float64   `json:"phi"`
		InitialLevel    float64   `json:"initial_level"`
		InitialTrend    float64   `json:"initial_trend"`
		InitialSeasonal []float64 `json:"initial_seasonal"`
	} `json:"params"`
	Fitted   []float64 `json:"fitted"`
	Forecast []float64 `json:"forecast"`
	Config   struct {
		Trend           string `json:"trend"`
		Seasonal        string `json:"seasonal"`
		DampedTrend     bool   `json:"damped_trend"`
		SeasonalPeriods int    `json:"seasonal_periods"`
	} `json:"config"`
	H    int `json:"h"`
	Nobs int `json:"nobs"`
}

func main() {
	data, err := os.ReadFile("forecast_test.json")
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
	var ft ForecastTest
	if err := json.Unmarshal(data, &ft); err != nil {
		fmt.Fprintf(os.Stderr, "Parse error: %v\n", err)
		os.Exit(1)
	}

	y := ft.Data
	config := holtwinters.Config{
		Trend:           holtwinters.TrendAdd,
		Seasonal:        holtwinters.SeasonalAdd,
		DampedTrend:     ft.Config.DampedTrend,
		SeasonalPeriods: ft.Config.SeasonalPeriods,
		InitMethod:      holtwinters.InitEstimated,
	}

	params := holtwinters.Params{
		Alpha:           ft.Params.Alpha,
		Beta:            ft.Params.Beta,
		Gamma:           ft.Params.Gamma,
		Phi:             ft.Params.Phi,
		InitialLevel:    ft.Params.InitialLevel,
		InitialTrend:    ft.Params.InitialTrend,
		InitialSeasonal: ft.Params.InitialSeasonal,
	}

	// Run Go engine with h=336
	model, _ := holtwinters.NewWithData(y, config)
	result, _ := model.Forecast(y, params, ft.H)

	// Compare fitted values
	maxFitDiff := 0.0
	for i := range result.FittedValues {
		diff := math.Abs(result.FittedValues[i] - ft.Fitted[i])
		if diff > maxFitDiff {
			maxFitDiff = diff
		}
	}

	// Compare forecast values
	maxFcDiff := 0.0
	mapeSum := 0.0
	for i := range result.ForecastValues {
		diff := math.Abs(result.ForecastValues[i] - ft.Forecast[i])
		if diff > maxFcDiff {
			maxFcDiff = diff
		}
		if math.Abs(ft.Forecast[i]) > 1e-10 {
			mapeSum += diff / math.Abs(ft.Forecast[i])
		}
	}
	fcMAPE := mapeSum / float64(len(result.ForecastValues)) * 100

	fmt.Printf("EC2 CPU (nobs=%d, forecast h=%d, seasonal_periods=%d)\n", len(y), ft.H, ft.Config.SeasonalPeriods)
	fmt.Printf("Params: α=%.6f β=%.6f γ=%.6f φ=%.6f\n", params.Alpha, params.Beta, params.Gamma, params.Phi)
	fmt.Printf("\nFitted values: max_diff=%e\n", maxFitDiff)
	fmt.Printf("Forecast:      max_diff=%e  MAPE=%.4f%%\n", maxFcDiff, fcMAPE)

	// Write Go forecast + fitted for Python plotting
	type GoOutput struct {
		Fitted   []float64 `json:"go_fitted"`
		Forecast []float64 `json:"go_forecast"`
	}
	goOut := GoOutput{
		Fitted:   result.FittedValues,
		Forecast: result.ForecastValues,
	}
	out, _ := json.MarshalIndent(goOut, "", "  ")
	os.WriteFile("go_forecast.json", out, 0644)
	fmt.Println("\nWrote go_forecast.json for plotting")
}
