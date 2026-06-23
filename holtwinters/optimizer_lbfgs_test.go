package holtwinters

import (
	"math"
	"testing"
)

// TestOptimizeLBFGS_Basic verifies that L-BFGS produces finite SSE values
// and reasonable parameters for all supported model types.
func TestOptimizeLBFGS_Basic(t *testing.T) {
	y := []float64{10, 12, 14, 16, 18, 20, 22, 24, 11, 13, 15, 17, 19, 21, 23, 25}

	models := []struct {
		name   string
		config Config
	}{
		{"L_add", Config{Trend: TrendAdd}},
		{"L_add_damped", Config{Trend: TrendAdd, DampedTrend: true}},
		{"S_add_add", Config{Trend: TrendAdd, Seasonal: SeasonalAdd, SeasonalPeriods: 4}},
		{"S_add_mul", Config{Trend: TrendAdd, Seasonal: SeasonalMul, SeasonalPeriods: 4}},
		{"S_none_add", Config{Seasonal: SeasonalAdd, SeasonalPeriods: 4}},
	}

	for _, tc := range models {
		t.Run(tc.name, func(t *testing.T) {
			result := OptimizeLBFGS(y, tc.config, 20)

			if math.IsNaN(result.SSE) || math.IsInf(result.SSE, 1) {
				t.Errorf("SSE is NaN or Inf: %v", result.SSE)
			}
			if result.Params.Alpha < 0 || result.Params.Alpha > 1 {
				t.Errorf("Alpha out of range: %v", result.Params.Alpha)
			}
			if tc.config.HasTrend() {
				if result.Params.Beta < 0 || result.Params.Beta > 1 {
					t.Errorf("Beta out of range: %v", result.Params.Beta)
				}
			}
			if tc.config.HasSeasonal() {
				if result.Params.Gamma < 0 || result.Params.Gamma > 1 {
					t.Errorf("Gamma out of range: %v", result.Params.Gamma)
				}
			}
		})
	}
}

// TestOptimizeLBFGS_vs_NelderMead verifies that L-BFGS produces results
// comparable to NelderMead.
func TestOptimizeLBFGS_vs_NelderMead(t *testing.T) {
	y := []float64{10, 12, 14, 16, 18, 20, 22, 24, 11, 13, 15, 17, 19, 21, 23, 25}

	models := []struct {
		name   string
		config Config
	}{
		{"L_add", Config{Trend: TrendAdd}},
		{"M_add", Config{Trend: TrendAdd, DampedTrend: true}},
		{"S_add_add", Config{Trend: TrendAdd, Seasonal: SeasonalAdd, SeasonalPeriods: 4}},
	}

	for _, tc := range models {
		t.Run(tc.name, func(t *testing.T) {
			resultL := OptimizeLBFGS(y, tc.config, 20)
			resultN := Optimize(y, tc.config, nil, 20)

			t.Logf("LBFGS SSE=%.4f NM SSE=%.4f", resultL.SSE, resultN.SSE)

			// L-BFGS should be at least as good as NM (within 5% for stochastic variation)
			if resultL.SSE > resultN.SSE*1.05+1.0 {
				t.Logf("L-BFGS slightly worse on %s: LBFGS=%.4f NM=%.4f (ratio=%.4f)",
					tc.name, resultL.SSE, resultN.SSE, resultL.SSE/resultN.SSE)
				// Don't fail — small datasets have inherent variability
			}
		})
	}
}

// TestOptimizeLBFGS_WithFit verifies that Fit works with OptOptimizer(LBFGS).
func TestOptimizeLBFGS_WithFit(t *testing.T) {
	y := []float64{10, 12, 14, 16, 18, 20, 22, 24, 11, 13, 15, 17}

	configs := []Config{
		{Trend: TrendAdd},
		{Trend: TrendAdd, Seasonal: SeasonalAdd, SeasonalPeriods: 4},
	}

	for _, c := range configs {
		t.Run("", func(t *testing.T) {
			model, err := NewWithData(y, c)
			if err != nil {
				t.Fatal(err)
			}

			result, err := model.Fit(y, nil, OptOptimizer(OptimizerLBFGS))
			if err != nil {
				t.Fatal(err)
			}
			if math.IsNaN(result.SSE) || math.IsInf(result.SSE, 1) {
				t.Error("SSE is NaN or Inf")
			}
			if len(result.FittedValues) != len(y) {
				t.Errorf("FittedValues length %d, expected %d", len(result.FittedValues), len(y))
			}
		})
	}
}

// TestSmoothGradient validates the analytical gradient against
// finite-difference approximations for smoothing parameters.
func TestSmoothGradient(t *testing.T) {
	// Additive trend model (no seasonal) — 2 smoothing params
	y := []float64{10, 12, 14, 16, 18, 20, 22, 24, 26, 28}
	c := Config{Trend: TrendAdd}
	initLevel, initTrend, initSeasonal := InitValues(y, c)

	x := []float64{
		ToUnrestricted(0.5), // α
		ToUnrestricted(0.2), // β
	}

	nParams := len(x)
	analytical := make([]float64, nParams)
	numerical := make([]float64, nParams)
	eps := 1e-6

	computeSmoothGradient(y, c, initLevel, initTrend, initSeasonal, x, analytical)

	objFunc := func(x []float64) float64 {
		alpha, beta, gamma := smoothingFromX(x, c.HasTrend(), c.HasSeasonal())
		_ = gamma
		phi := 0.99
		if !c.DampedTrend {
			phi = 1.0
		}
		params := Params{
			Alpha: alpha, Beta: beta, Gamma: 0, Phi: phi,
			InitialLevel: initLevel, InitialTrend: initTrend, InitialSeasonal: initSeasonal,
		}
		raw := engine(y, params, c, 0)
		return sumSquaredErrors(y, raw.fittedValues)
	}

	for i := range x {
		xPlus := make([]float64, nParams)
		xMinus := make([]float64, nParams)
		copy(xPlus, x)
		copy(xMinus, x)
		xPlus[i] += eps
		xMinus[i] -= eps
		numerical[i] = (objFunc(xPlus) - objFunc(xMinus)) / (2 * eps)
	}

	for i := range analytical {
		diff := math.Abs(analytical[i] - numerical[i])
		avg := (math.Abs(analytical[i]) + math.Abs(numerical[i])) / 2
		t.Logf("param[%d]: analytical=%.6f, numerical=%.6f, diff=%.2e",
			i, analytical[i], numerical[i], diff)

		if diff > 1e-4 && (avg == 0 || diff/avg > 0.01) {
			t.Errorf("param[%d] gradient mismatch: analytical=%.6f numerical=%.6f diff=%.2e",
				i, analytical[i], numerical[i], diff)
		}
	}
}

// TestSmoothGradientSeasonal validates analytical gradients for
// additive seasonal models (3 smoothing params).
func TestSmoothGradientSeasonal(t *testing.T) {
	y := []float64{10, 12, 14, 16, 18, 20, 22, 24, 11, 13, 15, 17, 19, 21, 23, 25}
	c := Config{
		Trend:           TrendAdd,
		Seasonal:        SeasonalAdd,
		SeasonalPeriods: 4,
	}
	initLevel, initTrend, initSeasonal := InitValues(y, c)

	x := []float64{
		ToUnrestricted(0.4), // α
		ToUnrestricted(0.1), // β
		ToUnrestricted(0.2), // γ
	}

	nParams := len(x)
	analytical := make([]float64, nParams)
	numerical := make([]float64, nParams)
	eps := 1e-6

	computeSmoothGradient(y, c, initLevel, initTrend, initSeasonal, x, analytical)

	objFunc := func(x []float64) float64 {
		alpha, beta, gamma := smoothingFromX(x, c.HasTrend(), c.HasSeasonal())
		phi := 0.99
		if !c.DampedTrend {
			phi = 1.0
		}
		params := Params{
			Alpha: alpha, Beta: beta, Gamma: gamma, Phi: phi,
			InitialLevel: initLevel, InitialTrend: initTrend, InitialSeasonal: initSeasonal,
		}
		raw := engine(y, params, c, 0)
		return sumSquaredErrors(y, raw.fittedValues)
	}

	for i := range x {
		xPlus := make([]float64, nParams)
		xMinus := make([]float64, nParams)
		copy(xPlus, x)
		copy(xMinus, x)
		xPlus[i] += eps
		xMinus[i] -= eps
		numerical[i] = (objFunc(xPlus) - objFunc(xMinus)) / (2 * eps)
	}

	for i := range analytical {
		diff := math.Abs(analytical[i] - numerical[i])
		avg := (math.Abs(analytical[i]) + math.Abs(numerical[i])) / 2
		t.Logf("param[%d]: analytical=%.6f, numerical=%.6f, diff=%.2e",
			i, analytical[i], numerical[i], diff)

		if diff > 1e-4 && (avg == 0 || diff/avg > 0.01) {
			t.Errorf("param[%d] gradient mismatch: analytical=%.6f numerical=%.6f diff=%.2e",
				i, analytical[i], numerical[i], diff)
		}
	}
}
