// validate_damped — Go Fortran optimizer output for damped additive HW model.
//
// Usage:
//
//	go run validate_damped.go > go_damped.json
package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/linj/holtwinters/holtwinters"
)

type Output struct {
	Name           string       `json:"name"`
	Nobs           int          `json:"nobs"`
	SeasonalPeriod int          `json:"seasonal_period"`
	Params         OutputParams `json:"params"`
	SSE            float64      `json:"sse"`
	AIC            float64      `json:"aic"`
	BIC            float64      `json:"bic"`
	FittedValues   []float64    `json:"fitted_values"`
	Forecast       []float64    `json:"forecast"`
}

type OutputParams struct {
	Alpha           float64   `json:"alpha"`
	Beta            float64   `json:"beta"`
	Gamma           float64   `json:"gamma"`
	Phi             float64   `json:"phi"`
	InitialLevel    float64   `json:"initial_level"`
	InitialTrend    float64   `json:"initial_trend"`
	InitialSeasonal []float64 `json:"initial_seasonal"`
}

func main() {
	base := "../SMD_DF_ES_HW"
	entries, err := os.ReadDir(base)
	if err != nil {
		fmt.Fprintf(os.Stderr, "cannot read %s: %v\n", base, err)
		os.Exit(1)
	}

	var results []Output

	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		name := entry.Name()
		dirPath := filepath.Join(base, name)
		files, _ := os.ReadDir(dirPath)
		var tabPath string
		for _, f := range files {
			if strings.HasSuffix(f.Name(), ".tab") {
				tabPath = filepath.Join(dirPath, f.Name())
				break
			}
		}
		if tabPath == "" {
			continue
		}

		// Parse .tab file
		y, df := parseTabDF(tabPath)
		if len(y) == 0 {
			continue
		}

		// Determine seasonal periods from data
		periods := len(df["period"])
		uniquePeriods := map[int]bool{}
		for _, p := range df["period"] {
			uniquePeriods[p] = true
		}
		sp := len(uniquePeriods)
		if sp < 2 {
			continue // non-seasonal, skip for this config
		}

		config := holtwinters.Config{
			Trend:           holtwinters.TrendAdd,
			Seasonal:        holtwinters.SeasonalAdd,
			DampedTrend:     true,
			SeasonalPeriods: sp,
			InitMethod:      holtwinters.InitEstimated,
		}

		// Run Fortran optimizer
		optResult := holtwinters.OptimizeFortran(y, config, 20)

		// Forecast 4 steps
		model, _ := holtwinters.NewWithData(y, config)
		fcResult, _ := model.Forecast(y, optResult.Params, 336)

		results = append(results, Output{
			Name:           name,
			Nobs:           len(y),
			SeasonalPeriod: sp,
			Params: OutputParams{
				Alpha:           optResult.Params.Alpha,
				Beta:            optResult.Params.Beta,
				Gamma:           optResult.Params.Gamma,
				Phi:             optResult.Params.Phi,
				InitialLevel:    optResult.Params.InitialLevel,
				InitialTrend:    optResult.Params.InitialTrend,
				InitialSeasonal: optResult.Params.InitialSeasonal,
			},
			SSE:          optResult.SSE,
			AIC:          fcResult.AIC,
			BIC:          fcResult.BIC,
			FittedValues: fcResult.FittedValues,
			Forecast:     fcResult.ForecastValues,
		})

		fmt.Fprintf(os.Stderr, "OK: %s (nobs=%d, periods=%d, SSE=%.4e)\n",
			name, len(y), sp, optResult.SSE)
	}

	sort.Slice(results, func(i, j int) bool { return results[i].Name < results[j].Name })

	out, _ := json.MarshalIndent(results, "", "  ")
	fmt.Println(string(out))
}

func parseTabDF(path string) ([]float64, map[string][]int) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, nil
	}
	var values []float64
	df := map[string][]int{"period": {}}
	for _, line := range strings.Split(string(data), "\n") {
		if line == "" {
			continue
		}
		fields := strings.Split(line, "\t")
		if len(fields) < 3 {
			continue
		}
		val, err := strconv.ParseFloat(strings.TrimSpace(fields[2]), 64)
		if err != nil {
			continue
		}
		values = append(values, val)
		per, _ := strconv.Atoi(strings.TrimSpace(fields[1]))
		df["period"] = append(df["period"], per)
	}
	return values, df
}

// Keep unused import happy
var _ = math.Abs
