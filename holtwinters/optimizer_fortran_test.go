package holtwinters

import (
	"encoding/json"
	"math"
	"os"
	"testing"
)

// TestOptimizeFortranAgainstReference validates OptimizeFortran against
// Python statsmodels reference results.
func TestOptimizeFortranAgainstReference(t *testing.T) {
	refPath := "../reference.json"
	if _, err := os.Stat(refPath); os.IsNotExist(err) {
		t.Skip("reference.json not found")
	}

	data, err := os.ReadFile(refPath)
	if err != nil {
		t.Fatalf("failed to read reference.json: %v", err)
	}

	var references map[string]referenceEntry
	if err := json.Unmarshal(data, &references); err != nil {
		t.Fatalf("failed to parse reference.json: %v", err)
	}

	tabData := loadTabData(t)
	if len(tabData) == 0 {
		t.Skip("no .tab data available")
	}

	// Select representative datasets from each model type.
	// We pick at least one L (simple ES), one M (trend), and one S (seasonal).
	selected := selectRepresentative(references)

	total, passed, failed := 0, 0, 0

	for _, name := range selected {
		ref, ok := references[name]
		if !ok || ref.Error != "" {
			continue
		}
		y, ok := tabData[name]
		if !ok {
			continue
		}
		total++

		t.Run(name, func(t *testing.T) {
			config := Config{
				Trend:           TrendType(ref.Config.Trend),
				Seasonal:        SeasonalType(ref.Config.Seasonal),
				DampedTrend:     ref.Config.DampedTrend,
				InitMethod:      InitEstimated,
			}
			if ref.Config.SeasonalPeriods != nil {
				config.SeasonalPeriods = *ref.Config.SeasonalPeriods
			}

			result := OptimizeFortran(y, config, 20)

			// Check SSE: our SSE should be close to or better than reference
			// Using 1% relative tolerance or 1e-6 absolute
			sseTol := math.Max(ref.SSE*0.01, 1e-6)
			sseDiff := math.Abs(result.SSE - ref.SSE)
			if sseDiff > sseTol {
				t.Errorf("%s: SSE mismatch: go=%e ref=%e diff=%e tol=%e",
					name, result.SSE, ref.SSE, sseDiff, sseTol)
				failed++
			} else {
				passed++
				if result.SSE < ref.SSE {
					t.Logf("%s: go SSE %e < ref SSE %e (better by %.2f%%)",
						name, result.SSE, ref.SSE, (1-result.SSE/ref.SSE)*100)
				} else {
					t.Logf("%s: SSE match: go=%e ref=%e (diff=%.2e)",
						name, result.SSE, ref.SSE, sseDiff)
				}
			}

			// Check fitted values using our optimized params
			raw := engine(y, result.Params, config, 0)
			maxDiff := 0.0
			for i := range raw.fittedValues {
				diff := math.Abs(raw.fittedValues[i] - ref.FittedValues[i])
				if diff > maxDiff {
					maxDiff = diff
				}
			}
			if maxDiff > 1e-4 {
				t.Logf("%s: fitted max diff=%e (our SSE=%e ref SSE=%e params: α=%.6f β=%.6f γ=%.6f)",
					name, maxDiff, result.SSE, ref.SSE,
					result.Params.Alpha, result.Params.Beta, result.Params.Gamma)
			}

			// Also validate: when we use the reference params, do we get the reference SSE?
			refParams := Params{
				Alpha:           ref.Params.Alpha,
				Beta:            nanToZero(ref.Params.Beta),
				Gamma:           nanToZero(ref.Params.Gamma),
				Phi:             nanToOne(ref.Params.Phi),
				InitialLevel:    ref.Params.InitialLevel,
				InitialTrend:    nanToZero(ref.Params.InitialTrend),
				InitialSeasonal: ref.Params.InitialSeasonal,
			}
			refRaw := engine(y, refParams, config, 0)
			refSSE := sumSquaredErrors(y, refRaw.fittedValues)
			if math.Abs(refSSE-ref.SSE) > 1e-6 {
				t.Logf("%s: engine with ref params gives SSE=%e (ref SSE=%e, diff=%e)",
					name, refSSE, ref.SSE, math.Abs(refSSE-ref.SSE))
			}
		})
	}

	t.Logf("Fortran optimizer: %d/%d passed, %d failed", passed, total, failed)
}

// selectRepresentative picks 1 dataset from each model type category.
func selectRepresentative(references map[string]referenceEntry) []string {
	// Prefer datasets that exist in the references
	type category struct {
		best    string
		bestLen int
	}
	cats := map[string]*category{
		"L": {},
		"M": {},
		"S": {},
	}

	for name, ref := range references {
		if ref.Error != "" {
			continue
		}
		cat, ok := cats[ref.ModelType]
		if !ok {
			continue
		}
		nobs := ref.Nobs
		if cat.best == "" || (nobs >= 100 && nobs < cat.bestLen) || (cat.bestLen < 100 && nobs > cat.bestLen) {
			cat.best = name
			cat.bestLen = nobs
		}
	}

	var selected []string
	for _, cat := range cats {
		if cat.best != "" {
			selected = append(selected, cat.best)
		}
	}
	// Add a few more for coverage
	for name, ref := range references {
		if len(selected) >= 6 {
			break
		}
		if ref.Error != "" {
			continue
		}
		already := false
		for _, s := range selected {
			if s == name {
				already = true
				break
			}
		}
		if !already {
			selected = append(selected, name)
		}
	}
	return selected
}

// TestFortranEngineConsistency verifies that OptimizeFortran params produce
// consistent results when fed through the engine.
func TestFortranEngineConsistency(t *testing.T) {
	// Synthetic seasonal data
	n := 48
	y := make([]float64, n)
	for i := range y {
		y[i] = 10 + 0.5*float64(i) + 5*math.Sin(2*math.Pi*float64(i)/12)
	}

	config := Config{
		Trend:           TrendAdd,
		Seasonal:        SeasonalAdd,
		SeasonalPeriods: 12,
		InitMethod:      InitEstimated,
	}

	optResult := OptimizeFortran(y, config, 20)

	if math.IsInf(optResult.SSE, 1) || math.IsNaN(optResult.SSE) {
		t.Fatal("SSE is Inf or NaN")
	}

	if optResult.Params.Alpha < 0 || optResult.Params.Alpha > 1 {
		t.Errorf("alpha out of range: %f", optResult.Params.Alpha)
	}
	if optResult.Params.Beta < 0 || optResult.Params.Beta > 1 {
		t.Errorf("beta out of range: %f", optResult.Params.Beta)
	}
	if optResult.Params.Gamma < 0 || optResult.Params.Gamma > 1 {
		t.Errorf("gamma out of range: %f", optResult.Params.Gamma)
	}
	if optResult.Params.Beta > optResult.Params.Alpha {
		t.Errorf("beta (%f) > alpha (%f)", optResult.Params.Beta, optResult.Params.Alpha)
	}
	if optResult.Params.Gamma > 1-optResult.Params.Alpha {
		t.Errorf("gamma (%f) > 1-alpha (%f)", optResult.Params.Gamma, 1-optResult.Params.Alpha)
	}

	t.Logf("OptimizeFortran: α=%.6f β=%.6f γ=%.6f SSE=%.6f",
		optResult.Params.Alpha, optResult.Params.Beta, optResult.Params.Gamma, optResult.SSE)

	// Verify the engine with these params
	raw := engine(y, optResult.Params, config, 0)
	sse := sumSquaredErrors(y, raw.fittedValues)
	if math.Abs(sse-optResult.SSE) > 1e-10 {
		t.Errorf("engine SSE (%f) ≠ optimizer SSE (%f)", sse, optResult.SSE)
	}
}
