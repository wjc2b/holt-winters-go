// Package holtwinters implements Holt-Winters exponential smoothing,
// ported from statsmodels.tsa.holtwinters.
//
// Supports all 9 model combinations:
//   - Level only (simple exponential smoothing)
//   - Level + additive/multiplicative trend (Holt's method)
//   - Level + additive/multiplicative trend + additive/multiplicative seasonal (Holt-Winters)
//   - All with optional damped trend
//
// Reference: Hyndman, Rob J., and George Athanasopoulos.
// "Forecasting: principles and practice." OTexts, 2014.
package holtwinters

import "fmt"

// TrendType represents the type of trend component.
type TrendType string

const (
	TrendNone TrendType = ""
	TrendAdd  TrendType = "add"
	TrendMul  TrendType = "mul"
)

// SeasonalType represents the type of seasonal component.
type SeasonalType string

const (
	SeasonalNone SeasonalType = ""
	SeasonalAdd  SeasonalType = "add"
	SeasonalMul  SeasonalType = "mul"
)

// InitMethod specifies how initial values are determined.
type InitMethod string

const (
	InitEstimated       InitMethod = "estimated"
	InitHeuristic       InitMethod = "heuristic"
	InitLegacyHeuristic InitMethod = "legacy-heuristic"
	InitKnown           InitMethod = "known"
)

// Config holds the model configuration.
type Config struct {
	Trend           TrendType
	DampedTrend     bool
	Seasonal        SeasonalType
	SeasonalPeriods int
	InitMethod      InitMethod
	UseBoxCox       *float64 // nil = no transform, pointer to 0 = log, pointer to value = lambda
	InitialLevel    *float64
	InitialTrend    *float64
	InitialSeasonal []float64
	Bounds          map[string][2]*float64 // key: param name, value: (lower, upper), nil = unbounded
}

// HasTrend returns true if the model includes a trend component.
func (c Config) HasTrend() bool {
	return c.Trend == TrendAdd || c.Trend == TrendMul
}

// HasSeasonal returns true if the model includes a seasonal component.
func (c Config) HasSeasonal() bool {
	return c.Seasonal == SeasonalAdd || c.Seasonal == SeasonalMul
}

// Validate checks the configuration for correctness.
func (c Config) Validate(data []float64) error {
	if c.DampedTrend && !c.HasTrend() {
		return fmt.Errorf("holtwinters: can only dampen the trend component")
	}
	if c.HasSeasonal() && c.SeasonalPeriods <= 1 {
		return fmt.Errorf("holtwinters: seasonal_periods must be larger than 1, got %d", c.SeasonalPeriods)
	}
	if (c.Trend == TrendMul || c.Seasonal == SeasonalMul) && !allPositive(data) {
		return fmt.Errorf("holtwinters: data must be strictly positive when using multiplicative trend or seasonal components")
	}
	if c.InitMethod == InitKnown {
		if c.InitialLevel == nil {
			return fmt.Errorf("holtwinters: initialization is 'known' but initial_level not given")
		}
		if c.HasTrend() && c.InitialTrend == nil {
			return fmt.Errorf("holtwinters: initialization is 'known' but initial_trend not given")
		}
		if !c.HasTrend() && c.InitialTrend != nil {
			return fmt.Errorf("holtwinters: initial_trend set but model has no trend component")
		}
		if c.HasSeasonal() && c.InitialSeasonal == nil {
			return fmt.Errorf("holtwinters: initialization is 'known' but initial_seasonal not given")
		}
		if !c.HasSeasonal() && c.InitialSeasonal != nil {
			return fmt.Errorf("holtwinters: initial_seasonal set but model has no seasonal component")
		}
	}
	return nil
}

// Params holds the smoothing parameters for the model.
type Params struct {
	Alpha           float64   // smoothing_level, range [0, 1]
	Beta            float64   // smoothing_trend, range [0, 1], must be <= alpha
	Gamma           float64   // smoothing_seasonal, range [0, 1], must be <= 1 - alpha
	Phi             float64   // damping_trend, range [0.8, 0.995]
	InitialLevel    float64
	InitialTrend    float64
	InitialSeasonal []float64
}

// Validate checks that parameters satisfy constraints.
func (p Params) Validate(c Config) []error {
	var errs []error
	if p.Alpha < 0 || p.Alpha > 1 {
		errs = append(errs, fmt.Errorf("holtwinters: alpha must be in [0, 1], got %f", p.Alpha))
	}
	if c.HasTrend() {
		if p.Beta < 0 || p.Beta > 1 {
			errs = append(errs, fmt.Errorf("holtwinters: beta must be in [0, 1], got %f", p.Beta))
		}
		if p.Beta > p.Alpha {
			errs = append(errs, fmt.Errorf("holtwinters: beta (%f) must be <= alpha (%f)", p.Beta, p.Alpha))
		}
	}
	if c.HasSeasonal() {
		if p.Gamma < 0 || p.Gamma > 1 {
			errs = append(errs, fmt.Errorf("holtwinters: gamma must be in [0, 1], got %f", p.Gamma))
		}
		if p.Gamma > 1-p.Alpha {
			errs = append(errs, fmt.Errorf("holtwinters: gamma (%f) must be <= 1 - alpha (%f)", p.Gamma, 1-p.Alpha))
		}
	}
	if c.DampedTrend {
		if p.Phi < 0.8 || p.Phi > 0.995 {
			errs = append(errs, fmt.Errorf("holtwinters: phi must be in [0.8, 0.995], got %f", p.Phi))
		}
	}
	return errs
}

// Result holds the output of a Holt-Winters fit/predict.
type Result struct {
	FittedValues []float64 // in-sample fitted values (length = nobs)
	ForecastValues []float64 // out-of-sample forecast values (length = h)
	Residuals    []float64 // residuals = data - fitted_values
	Level        []float64 // estimated level component
	Trend        []float64 // estimated trend component
	Season       []float64 // estimated seasonal component
	SSE          float64   // sum of squared errors
	AIC          float64
	AICc         float64
	BIC          float64
	Params       Params  // final parameters used
	Optimized    []bool  // which parameters were optimized
	Nobs         int     // number of observations
	K            int     // number of estimated parameters
}

// allPositive returns true if all values in data are > 0.
func allPositive(data []float64) bool {
	for _, v := range data {
		if v <= 0 {
			return false
		}
	}
	return true
}
