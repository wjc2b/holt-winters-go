// Package holtwinters — Fortran optimizer comparison report generator.
//
// Usage:
//
//	go test -run TestReportFortran -v ./holtwinters/ 2>&1 | tee report.log
//
// This produces a JSON report file: fortran_comparison.json

package holtwinters

import (
	"encoding/json"
	"math"
	"os"
	"sort"
	"testing"
)

type comparisonRow struct {
	Name            string  `json:"name"`
	ModelType       string  `json:"model_type"`
	Trend           string  `json:"trend"`
	Seasonal        string  `json:"seasonal"`
	Damped          bool    `json:"damped"`
	SeasonalPeriod  int     `json:"seasonal_period"`
	Nobs            int     `json:"nobs"`
	NParams         int     `json:"n_params"`
	RefSSE          float64 `json:"ref_sse"`
	GoSSE           float64 `json:"go_sse"`
	SSEDiff         float64 `json:"sse_diff"`
	SSERelative     float64 `json:"sse_relative"`
	RefAlpha        float64 `json:"ref_alpha"`
	GoAlpha         float64 `json:"go_alpha"`
	RefBeta         float64 `json:"ref_beta"`
	GoBeta          float64 `json:"go_beta"`
	RefGamma        float64 `json:"ref_gamma"`
	GoGamma         float64 `json:"go_gamma"`
	FittedMaxDiff   float64 `json:"fitted_max_diff"`
	FittedMeanDiff  float64 `json:"fitted_mean_diff"`
	ForecastMaxDiff float64 `json:"forecast_max_diff"`
}

func TestReportFortran(t *testing.T) {
	refPath := "../reference.json"
	data, err := os.ReadFile(refPath)
	if err != nil {
		t.Fatalf("cannot read reference.json: %v", err)
	}

	var references map[string]referenceEntry
	if err := json.Unmarshal(data, &references); err != nil {
		t.Fatalf("cannot parse reference.json: %v", err)
	}

	tabData := loadTabData(t)
	if len(tabData) == 0 {
		t.Fatal("no tab data")
	}

	var rows []comparisonRow
	totalTests, within01, within1, within10 := 0, 0, 0, 0

	for name, ref := range references {
		if ref.Error != "" {
			continue
		}
		y, ok := tabData[name]
		if !ok {
			continue
		}

		sp := 0
		if ref.Config.SeasonalPeriods != nil {
			sp = *ref.Config.SeasonalPeriods
		}

		config := Config{
			Trend:           TrendType(ref.Config.Trend),
			Seasonal:        SeasonalType(ref.Config.Seasonal),
			DampedTrend:     ref.Config.DampedTrend,
			SeasonalPeriods: sp,
			InitMethod:      InitEstimated,
		}

		result := OptimizeFortran(y, config, 20)
		totalTests++

		// Fitted values comparison
		raw := engine(y, result.Params, config, 0)
		fittedMaxDiff := 0.0
		fittedSumDiff := 0.0
		for i := range raw.fittedValues {
			d := math.Abs(raw.fittedValues[i] - ref.FittedValues[i])
			if d > fittedMaxDiff {
				fittedMaxDiff = d
			}
			fittedSumDiff += d
		}
		fittedMeanDiff := fittedSumDiff / float64(len(raw.fittedValues))

		// Forecast comparison
		refParams := Params{
			Alpha:           ref.Params.Alpha,
			Beta:            nanToZero(ref.Params.Beta),
			Gamma:           nanToZero(ref.Params.Gamma),
			Phi:             nanToOne(ref.Params.Phi),
			InitialLevel:    ref.Params.InitialLevel,
			InitialTrend:    nanToZero(ref.Params.InitialTrend),
			InitialSeasonal: ref.Params.InitialSeasonal,
		}
		rawRefFc := engine(y, refParams, config, 4)
		rawGoFc := engine(y, result.Params, config, 4)
		fcMaxDiff := 0.0
		for i := 0; i < 4 && i < len(rawRefFc.forecast); i++ {
			d := math.Abs(rawGoFc.forecast[i] - rawRefFc.forecast[i])
			if d > fcMaxDiff {
				fcMaxDiff = d
			}
		}

		sseRel := 0.0
		if ref.SSE > 0 {
			sseRel = (result.SSE - ref.SSE) / ref.SSE
		}

		nParams := ComputeK(config)

		row := comparisonRow{
			Name:            name,
			ModelType:       ref.ModelType,
			Trend:           ref.Config.Trend,
			Seasonal:        ref.Config.Seasonal,
			Damped:          ref.Config.DampedTrend,
			SeasonalPeriod:  sp,
			Nobs:            ref.Nobs,
			NParams:         nParams,
			RefSSE:          ref.SSE,
			GoSSE:           result.SSE,
			SSEDiff:         result.SSE - ref.SSE,
			SSERelative:     sseRel,
			RefAlpha:        ref.Params.Alpha,
			GoAlpha:         result.Params.Alpha,
			RefBeta:         nanToZero(ref.Params.Beta),
			GoBeta:          result.Params.Beta,
			RefGamma:        nanToZero(ref.Params.Gamma),
			GoGamma:         result.Params.Gamma,
			FittedMaxDiff:   fittedMaxDiff,
			FittedMeanDiff:  fittedMeanDiff,
			ForecastMaxDiff: fcMaxDiff,
		}
		rows = append(rows, row)

		abs := math.Abs(sseRel)
		if abs < 1e-5 { within01++ } else if abs < 0.01 { within1++ } else if abs < 0.1 { within10++ }
	}

	sort.Slice(rows, func(i, j int) bool { return rows[i].Name < rows[j].Name })

	report := map[string]interface{}{
		"summary": map[string]interface{}{
			"total":          totalTests,
			"exact_match":    within01,
			"within_1pct":    within1,
			"within_10pct":   within10,
		},
		"rows": rows,
	}

	outPath := "../fortran_comparison.json"
	outData, _ := json.MarshalIndent(report, "", "  ")
	if err := os.WriteFile(outPath, outData, 0644); err != nil {
		t.Errorf("failed to write comparison JSON: %v", err)
	}

	t.Logf("Report written to %s", outPath)
	t.Logf("Summary: %d total, %d exact, %d within 1%%, %d within 10%%",
		totalTests, within01, within1, within10)

	if len(rows) > 0 {
		// Report any outliers
		for _, r := range rows {
			if math.Abs(r.SSERelative) > 0.01 {
				t.Logf("  OUTLIER: %s — SSE rel diff = %.4f%%",
					r.Name, r.SSERelative*100)
			}
		}
	}
}
