//go:build ignore

package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"

	"github.com/linj/holtwinters/holtwinters"
)

type RefEntry struct {
	ModelType string `json:"model_type"`
	Config    struct {
		Trend           string `json:"trend"`
		Seasonal        string `json:"seasonal"`
		DampedTrend     bool   `json:"damped_trend"`
		SeasonalPeriods *int   `json:"seasonal_periods"`
	} `json:"config"`
	Params struct {
		Alpha           float64   `json:"alpha"`
		Beta            float64   `json:"beta"`
		Gamma           float64   `json:"gamma"`
		Phi             float64   `json:"phi"`
		InitialLevel    float64   `json:"initial_level"`
		InitialTrend    float64   `json:"initial_trend"`
		InitialSeasonal []float64 `json:"initial_seasonal"`
	} `json:"params"`
	SSE          float64   `json:"sse"`
	AIC          float64   `json:"aic"`
	FittedValues []float64 `json:"fitted_values"`
}

type CompareResult struct {
	Name          string  `json:"name"`
	ModelType     string  `json:"model_type"`
	Nobs          int     `json:"nobs"`
	RefAlpha      float64 `json:"ref_alpha"`
	RefBeta       float64 `json:"ref_beta"`
	RefGamma      float64 `json:"ref_gamma"`
	RefSSE        float64 `json:"ref_sse"`
	GoAlpha       float64 `json:"go_alpha"`
	GoBeta        float64 `json:"go_beta"`
	GoGamma       float64 `json:"go_gamma"`
	GoSSE         float64 `json:"go_sse"`
	SSERatio      float64 `json:"sse_ratio"`
	FittedMaxDiff float64 `json:"fitted_max_diff"`
	FittedMAPE    float64 `json:"fitted_mape"`
}

func main() {
	// Read reference
	refData, err := os.ReadFile("reference.json")
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error reading reference.json: %v\n", err)
		os.Exit(1)
	}
	var refs map[string]RefEntry
	if err := json.Unmarshal(refData, &refs); err != nil {
		fmt.Fprintf(os.Stderr, "Error parsing reference.json: %v\n", err)
		os.Exit(1)
	}

	var results []CompareResult

	for name, ref := range refs {
		if ref.ModelType != "L" && ref.ModelType != "M" && ref.ModelType != "S" {
			continue
		}

		// Read tab data
		y := readTabFile(fmt.Sprintf("SMD_DF_ES_HW/%s/%s.tab", name, name))
		if len(y) == 0 {
			continue
		}

		// Build config
		config := holtwinters.Config{
			Trend:       holtwinters.TrendType(ref.Config.Trend),
			Seasonal:    holtwinters.SeasonalType(ref.Config.Seasonal),
			DampedTrend: ref.Config.DampedTrend,
			InitMethod:  holtwinters.InitEstimated,
		}
		if ref.Config.SeasonalPeriods != nil {
			config.SeasonalPeriods = *ref.Config.SeasonalPeriods
		}

		// Run Go optimization: try all optimizers, pick best
		optResult := holtwinters.OptimizeBest(y, config)
		goParams := optResult.Params

		// Compute SSE with Go-optimized params using the public API
		model, err := holtwinters.NewWithData(y, config)
		if err != nil {
			fmt.Printf("FAIL %s: %v\n", name, err)
			continue
		}
		result, err := model.Fit(y, &goParams)
		if err != nil {
			fmt.Printf("FAIL %s: %v\n", name, err)
			continue
		}
		goSSE := result.SSE

		// Compute max diff and MAPE between Go-optimized fitted and reference fitted
		maxDiff := 0.0
		mapeSum := 0.0
		mapeCount := 0
		for i := range result.FittedValues {
			if i < len(ref.FittedValues) {
				diff := math.Abs(result.FittedValues[i] - ref.FittedValues[i])
				if diff > maxDiff {
					maxDiff = diff
				}
				if math.Abs(ref.FittedValues[i]) > 1e-10 {
					mapeSum += diff / math.Abs(ref.FittedValues[i])
					mapeCount++
				}
			}
		}
		fittedMAPE := 0.0
		if mapeCount > 0 {
			fittedMAPE = mapeSum / float64(mapeCount)
		}

		sseRatio := goSSE / ref.SSE
		if ref.SSE == 0 {
			sseRatio = 1.0
		}

		results = append(results, CompareResult{
			Name:          name,
			ModelType:     ref.ModelType,
			Nobs:          len(y),
			RefAlpha:      ref.Params.Alpha,
			RefBeta:       nan0(ref.Params.Beta),
			RefGamma:      nan0(ref.Params.Gamma),
			RefSSE:        ref.SSE,
			GoAlpha:       goParams.Alpha,
			GoBeta:        goParams.Beta,
			GoGamma:       goParams.Gamma,
			GoSSE:         goSSE,
			SSERatio:      sseRatio,
			FittedMaxDiff: maxDiff,
			FittedMAPE:    fittedMAPE,
		})

		fmt.Printf("%-20s type=%s n=%4d | ref: α=%.4f β=%.4f γ=%.4f SSE=%.1f | go: α=%.4f β=%.4f γ=%.4f SSE=%.1f | ratio=%.4f MAPE=%.4f%%\n",
			name, ref.ModelType, len(y),
			ref.Params.Alpha, nan0(ref.Params.Beta), nan0(ref.Params.Gamma), ref.SSE,
			goParams.Alpha, goParams.Beta, goParams.Gamma, goSSE,
			sseRatio, fittedMAPE*100)
	}

	// Write JSON for Python plotting
	out, _ := json.MarshalIndent(results, "", "  ")
	os.WriteFile("optimizer_compare.json", out, 0644)
	fmt.Printf("\nWrote %d results to optimizer_compare.json\n", len(results))
}

func readTabFile(path string) []float64 {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	var vals []float64
	for _, line := range strings.Split(string(data), "\n") {
		if line == "" {
			continue
		}
		fields := strings.Split(line, "\t")
		if len(fields) < 3 {
			continue
		}
		v, err := strconv.ParseFloat(strings.TrimSpace(fields[2]), 64)
		if err != nil {
			continue
		}
		vals = append(vals, v)
	}
	return vals
}

func sumSqDiff(a, b []float64) float64 {
	s := 0.0
	for i := range a {
		d := a[i] - b[i]
		s += d * d
	}
	return s
}

func nan0(v float64) float64 {
	if math.IsNaN(v) {
		return 0
	}
	return v
}
