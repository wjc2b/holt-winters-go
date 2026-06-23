package holtwinters

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
)

// referenceEntry matches the JSON structure from gen_reference.py.
type referenceEntry struct {
	ModelType    string          `json:"model_type"`
	Nobs         int             `json:"nobs"`
	Config       referenceConfig `json:"config"`
	Params       referenceParams `json:"params"`
	SSE          float64         `json:"sse"`
	AIC          float64         `json:"aic"`
	AICc         float64         `json:"aicc"`
	BIC          float64         `json:"bic"`
	FittedValues []float64       `json:"fitted_values"`
	Forecast     []float64       `json:"forecast"`
	Error        string          `json:"error,omitempty"`
}

type referenceConfig struct {
	Trend           string `json:"trend"`
	Seasonal        string `json:"seasonal"`
	DampedTrend     bool   `json:"damped_trend"`
	SeasonalPeriods *int   `json:"seasonal_periods"`
}

type referenceParams struct {
	Alpha           float64   `json:"alpha"`
	Beta            float64   `json:"beta"`
	Gamma           float64   `json:"gamma"`
	Phi             float64   `json:"phi"`
	InitialLevel    float64   `json:"initial_level"`
	InitialTrend    float64   `json:"initial_trend"`
	InitialSeasonal []float64 `json:"initial_seasonal"`
}

// TestAgainstStatsmodels validates Go engine against statsmodels reference.
func TestAgainstStatsmodels(t *testing.T) {
	refPath := "../reference.json"
	if _, err := os.Stat(refPath); os.IsNotExist(err) {
		refPath = "reference.json"
		if _, err := os.Stat(refPath); os.IsNotExist(err) {
			t.Skip("reference.json not found — run gen_reference.py first")
		}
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

	failures := 0
	passed := 0
	skipped := 0
	tolerance := 1e-6

	for name, ref := range references {
		if ref.Error != "" {
			t.Logf("SKIP %s: statsmodels error: %s", name, ref.Error)
			skipped++
			continue
		}

		y, ok := tabData[name]
		if !ok {
			t.Logf("SKIP %s: no .tab data", name)
			skipped++
			continue
		}

		config := Config{
			Trend:       TrendType(ref.Config.Trend),
			Seasonal:    SeasonalType(ref.Config.Seasonal),
			DampedTrend: ref.Config.DampedTrend,
			InitMethod:  InitEstimated,
		}
		if ref.Config.SeasonalPeriods != nil {
			config.SeasonalPeriods = *ref.Config.SeasonalPeriods
		}

		params := Params{
			Alpha:           ref.Params.Alpha,
			Beta:            nanToZero(ref.Params.Beta),
			Gamma:           nanToZero(ref.Params.Gamma),
			Phi:             nanToOne(ref.Params.Phi),
			InitialLevel:    ref.Params.InitialLevel,
			InitialTrend:    nanToZero(ref.Params.InitialTrend),
			InitialSeasonal: ref.Params.InitialSeasonal,
		}

		raw := engine(y, params, config, 0)

		if len(raw.fittedValues) != len(ref.FittedValues) {
			t.Errorf("%s: fitted length mismatch: go=%d ref=%d",
				name, len(raw.fittedValues), len(ref.FittedValues))
			failures++
			continue
		}

		maxDiff := 0.0
		maxIdx := 0
		for i := range raw.fittedValues {
			diff := math.Abs(raw.fittedValues[i] - ref.FittedValues[i])
			if diff > maxDiff {
				maxDiff = diff
				maxIdx = i
			}
		}

		if maxDiff > tolerance {
			t.Errorf("%s: fitted values differ: max_diff=%e at [%d] go=%f ref=%f",
				name, maxDiff, maxIdx, raw.fittedValues[maxIdx], ref.FittedValues[maxIdx])
			failures++
			continue
		}

		// Validate forecasts (h=4)
		rawFc := engine(y, params, config, 4)
		if len(ref.Forecast) >= 4 {
			fcMaxDiff := 0.0
			for i := 0; i < 4; i++ {
				diff := math.Abs(rawFc.forecast[i] - ref.Forecast[i])
				if diff > fcMaxDiff {
					fcMaxDiff = diff
				}
			}
			if fcMaxDiff > tolerance {
				t.Errorf("%s: forecast values differ: max_diff=%e", name, fcMaxDiff)
				failures++
				continue
			}
		}
		passed++
	}

	t.Logf("Results: %d passed, %d failed, %d skipped (total %d)",
		passed, failures, skipped, len(references))
	if failures > 0 {
		t.Errorf("%d/%d datasets failed validation", failures, passed+failures)
	}
}

// TestEngineSelfConsistency runs internal consistency checks.
func TestEngineSelfConsistency(t *testing.T) {
	// Simple exponential smoothing with known alpha
	data := []float64{10, 12, 14, 13, 15, 16}
	config := Config{InitMethod: InitEstimated}
	params := Params{
		Alpha:        0.5,
		Phi:          1.0,
		InitialLevel: data[0],
	}

	raw := engine(data, params, config, 0)

	// Manual check: l_t = alpha*y_t + (1-alpha)*l_{t-1}
	// l0 = y0 = 10
	// l1 = 0.5*10 + 0.5*10 = 10
	// l2 = 0.5*12 + 0.5*10 = 11
	// l3 = 0.5*14 + 0.5*11 = 12.5
	// l4 = 0.5*13 + 0.5*12.5 = 12.75
	// l5 = 0.5*15 + 0.5*12.75 = 13.875
	// fitted = lvls[:nobs] (statsmodels convention)
	expected := []float64{10, 10, 11, 12.5, 12.75, 13.875}
	for i := range raw.fittedValues {
		if math.Abs(raw.fittedValues[i]-expected[i]) > 1e-10 {
			t.Errorf("simple ES [%d]: go=%f expected=%f", i, raw.fittedValues[i], expected[i])
		}
	}

	// Holt's linear trend (additive)
	config2 := Config{Trend: TrendAdd, InitMethod: InitEstimated}
	params2 := Params{
		Alpha:        0.5,
		Beta:         0.3,
		Phi:          1.0,
		InitialLevel: 10,
		InitialTrend: 2,
	}
	raw2 := engine(data, params2, config2, 0)

	// Manual: l_t = alpha*y_t + (1-alpha)*(l_{t-1}+b_{t-1}), b_t = beta*(l_t-l_{t-1})+(1-beta)*b_{t-1}
	// l0=10, b0=2, fitted[0]=l0+b0=12
	// l1 = 0.5*10 + 0.5*(10+2) = 5+6=11, b1=0.3*(11-10)+0.7*2=0.3+1.4=1.7, fitted[1]=11+1.7=12.7
	if math.Abs(raw2.fittedValues[0]-12) > 1e-10 {
		t.Errorf("Holt [0]: go=%f expected=12", raw2.fittedValues[0])
	}
	if math.Abs(raw2.fittedValues[1]-12.7) > 1e-10 {
		t.Errorf("Holt [1]: go=%f expected=12.7", raw2.fittedValues[1])
	}
}

// loadTabData reads all .tab files from SMD_DF_ES_HW directory.
func loadTabData(t *testing.T) map[string][]float64 {
	t.Helper()

	dirs := []string{"../SMD_DF_ES_HW", "SMD_DF_ES_HW"}
	var base string
	for _, d := range dirs {
		if info, err := os.Stat(d); err == nil && info.IsDir() {
			base = d
			break
		}
	}
	if base == "" {
		t.Skip("SMD_DF_ES_HW directory not found")
		return nil
	}

	entries, err := os.ReadDir(base)
	if err != nil {
		t.Skipf("cannot read %s: %v", base, err)
		return nil
	}

	result := make(map[string][]float64)
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		name := entry.Name()
		dirPath := base + "/" + name
		files, err := os.ReadDir(dirPath)
		if err != nil {
			continue
		}
		for _, f := range files {
			if strings.HasSuffix(f.Name(), ".tab") {
				path := dirPath + "/" + f.Name()
				y, err := parseTabFile(path)
				if err == nil && len(y) > 0 {
					result[name] = y
				}
				break
			}
		}
	}
	return result
}

// parseTabFile reads a .tab file (year\tperiod\tvalue).
func parseTabFile(path string) ([]float64, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var values []float64
	lines := strings.Split(string(data), "\n")
	for _, line := range lines {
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
	}
	return values, nil
}

func TestParseTabFile(t *testing.T) {
	// Quick sanity check
	y, err := parseTabFile("../SMD_DF_ES_HW/L_M1008_E10/L_M1008_E10.tab")
	if err != nil {
		t.Fatalf("parse error: %v", err)
	}
	if len(y) != 1008 {
		t.Errorf("expected 1008 values, got %d", len(y))
	}
	// First value should be 8
	if math.Abs(y[0]-8) > 1e-10 {
		t.Errorf("first value: got %f, expected 8", y[0])
	}
}

func TestComputeDiagnostics(t *testing.T) {
	errors := []float64{1, -2, 3, -1, 0}
	sse, aic, _, bic := ComputeDiagnostics(errors, 5, 2)
	if math.Abs(sse-15.0) > 1e-10 {
		t.Errorf("SSE: got %f, expected 15", sse)
	}
	// SSE=15, n=5, k=2: AIC = 5*log(15/5) + 2*2 = 5*log(3) + 4
	expectedAIC := 5*math.Log(3) + 4
	if math.Abs(aic-expectedAIC) > 1e-10 {
		t.Errorf("AIC: got %f, expected %f", aic, expectedAIC)
	}
	// BIC = 5*log(3) + 2*log(5)
	expectedBIC := 5*math.Log(3) + 2*math.Log(5)
	if math.Abs(bic-expectedBIC) > 1e-10 {
		t.Errorf("BIC: got %f, expected %f", bic, expectedBIC)
	}
}

func TestBoxCox(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5}

	// lambda=0: log transform
	transformed := BoxCox(data, 0)
	expected := []float64{0, math.Log(2), math.Log(3), math.Log(4), math.Log(5)}
	for i := range transformed {
		if math.Abs(transformed[i]-expected[i]) > 1e-10 {
			t.Errorf("BoxCox(0) [%d]: got %f, expected %f", i, transformed[i], expected[i])
		}
	}

	// Inverse
	inv := InvBoxCox(transformed, 0)
	for i := range inv {
		if math.Abs(inv[i]-data[i]) > 1e-10 {
			t.Errorf("InvBoxCox(0) [%d]: got %f, expected %f", i, inv[i], data[i])
		}
	}

	// lambda=1: identity-ish (y^1 - 1)/1 = y - 1
	transformed = BoxCox(data, 1)
	for i := range transformed {
		expected := data[i] - 1
		if math.Abs(transformed[i]-expected) > 1e-10 {
			t.Errorf("BoxCox(1) [%d]: got %f, expected %f", i, transformed[i], expected)
		}
	}
}

func TestInitValues(t *testing.T) {
	data := []float64{10, 12, 14, 13, 15, 16, 11, 13, 15, 14, 17, 18, 12, 14, 16}

	// Simple ES
	cfg := Config{}
	lvl, trend, seas := InitValues(data, cfg)
	if math.Abs(lvl-10) > 1e-10 {
		t.Errorf("simple level: got %f, expected 10", lvl)
	}
	if trend != 0 {
		t.Errorf("simple trend: got %f, expected 0", trend)
	}
	if len(seas) != 0 {
		t.Errorf("simple seasonal: got %d, expected 0", len(seas))
	}

	// Holt
	cfg2 := Config{Trend: TrendAdd}
	lvl2, trend2, seas2 := InitValues(data, cfg2)
	if math.Abs(lvl2-10) > 1e-10 {
		t.Errorf("holt level: got %f, expected 10", lvl2)
	}
	if math.Abs(trend2-2) > 1e-10 {
		t.Errorf("holt trend: got %f, expected 2", trend2)
	}
	if len(seas2) != 0 {
		t.Errorf("holt seasonal: got %d, expected 0", len(seas2))
	}
}

func TestAllPositive(t *testing.T) {
	if !allPositive([]float64{1, 2, 3}) {
		t.Error("expected true")
	}
	if allPositive([]float64{1, -2, 3}) {
		t.Error("expected false for negative")
	}
	if allPositive([]float64{1, 0, 3}) {
		t.Error("expected false for zero")
	}
}

func TestGridSearch(t *testing.T) {
	// Simple data with known best alpha
	data := []float64{10, 12, 14, 13, 15, 16, 11, 13, 15, 14, 17, 18}
	config := Config{InitMethod: InitEstimated}

	result := GridSearch(data, config, 10)
	if result.Alpha <= 0 || result.Alpha >= 1 {
		t.Errorf("alpha out of range: %f", result.Alpha)
	}
	if math.IsInf(result.SSE, 1) {
		t.Error("SSE is Inf")
	}
}

func TestConfigValidation(t *testing.T) {
	// Multiplicative model requires positive data
	cfg := Config{Trend: TrendMul}
	err := cfg.Validate([]float64{1, -2, 3})
	if err == nil {
		t.Error("expected error for negative data with mul trend")
	}

	// Damped trend requires trend
	cfg2 := Config{DampedTrend: true}
	err = cfg2.Validate([]float64{1, 2, 3})
	if err == nil {
		t.Error("expected error for damped without trend")
	}

	// Known init requires values
	cfg3 := Config{InitMethod: InitKnown}
	err = cfg3.Validate([]float64{1, 2, 3})
	if err == nil {
		t.Error("expected error for known init without level")
	}
}

func nanToZero(v float64) float64 {
	if math.IsNaN(v) {
		return 0
	}
	return v
}

func nanToOne(v float64) float64 {
	if math.IsNaN(v) {
		return 1.0
	}
	return v
}

// Benchmark engine performance.
func BenchmarkEngine(b *testing.B) {
	// Generate data
	n := 1000
	y := make([]float64, n)
	for i := range y {
		y[i] = 10 + 0.1*float64(i) + 5*math.Sin(2*math.Pi*float64(i)/12)
	}

	config := Config{
		Trend:           TrendAdd,
		Seasonal:        SeasonalAdd,
		SeasonalPeriods: 12,
		InitMethod:      InitEstimated,
	}
	params := Params{
		Alpha:           0.3,
		Beta:            0.1,
		Gamma:           0.05,
		Phi:             1.0,
		InitialLevel:    y[0],
		InitialTrend:    y[1] - y[0],
		InitialSeasonal: make([]float64, 12),
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		engine(y, params, config, 0)
	}
}

// Benchmark engine with forecast horizon.
func BenchmarkEngineForecast(b *testing.B) {
	n := 1000
	y := make([]float64, n)
	for i := range y {
		y[i] = 10 + 0.1*float64(i) + 5*math.Sin(2*math.Pi*float64(i)/12)
	}

	config := Config{
		Trend:           TrendAdd,
		Seasonal:        SeasonalAdd,
		SeasonalPeriods: 12,
	}
	params := Params{
		Alpha:           0.3,
		Beta:            0.1,
		Gamma:           0.05,
		Phi:             1.0,
		InitialLevel:    y[0],
		InitialTrend:    y[1] - y[0],
		InitialSeasonal: make([]float64, 12),
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		engine(y, params, config, 24)
	}
}

func TestComputeK(t *testing.T) {
	tests := []struct {
		name   string
		config Config
		want   int
	}{
		{"simple", Config{}, 2},
		{"trend", Config{Trend: TrendAdd}, 4},
		{"trend_damped", Config{Trend: TrendAdd, DampedTrend: true}, 5},
		{"seasonal", Config{Seasonal: SeasonalAdd, SeasonalPeriods: 12}, 14},
		{"all", Config{Trend: TrendAdd, Seasonal: SeasonalAdd, DampedTrend: true, SeasonalPeriods: 12}, 17},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := ComputeK(tt.config); got != tt.want {
				t.Errorf("ComputeK() = %d, want %d", got, tt.want)
			}
		})
	}
}

func ExampleNewWithData() {
	data := []float64{10, 12, 14, 13, 15, 16, 11, 13}
	model, err := NewWithData(data, Config{})
	if err != nil {
		fmt.Printf("error: %v\n", err)
		return
	}
	result, err := model.Fit(data, &Params{Alpha: 0.5})
	if err != nil {
		fmt.Printf("error: %v\n", err)
		return
	}
	fmt.Printf("SSE: %.1f\n", result.SSE)
	// Output: SSE: 38.3
}
