package holtwinters

import (
	"fmt"
	"math"
)

// Model represents a Holt-Winters exponential smoothing model.
//
// Create a new model with New(), then call Fit() to estimate parameters,
// and Forecast() or Predict() to generate predictions.
//
// Example:
//
//	model := holtwinters.New(holtwinters.Config{
//	    Trend:   holtwinters.TrendAdd,
//	    Seasonal: holtwinters.SeasonalAdd,
//	    SeasonalPeriods: 12,
//	})
//	result, err := model.Fit(data, nil)
//	if err != nil {
//	    log.Fatal(err)
//	}
//	fmt.Println(result.Forecast(4))
type Model struct {
	config Config
	data   []float64 // original data
	y      []float64 // transformed data (after Box-Cox)
	nobs   int

	// Box-Cox
	lambda  float64
	boxcox  bool
}

// New creates a new Holt-Winters model with the given configuration.
//
// The data will be provided later via Fit(). Use NewWithData() to
// create and validate in one step.
func New(config Config) *Model {
	return &Model{config: config}
}

// NewWithData creates a model and validates the data against the config.
func NewWithData(data []float64, config Config) (*Model, error) {
	if err := validateData(data, config); err != nil {
		return nil, err
	}
	m := &Model{
		config: config,
		data:   data,
		nobs:   len(data),
	}
	m.y = data
	// Apply Box-Cox if configured
	if m.config.UseBoxCox != nil {
		m.boxcox = true
		lam := *m.config.UseBoxCox
		if lam == 0 {
			// log transform
			m.lambda = 0
			m.y = BoxCox(data, 0)
		} else {
			m.lambda = lam
			m.y = BoxCox(data, lam)
		}
	} else {
		m.lambda = math.NaN()
	}
	return m, nil
}

// Fit estimates model parameters and returns the result.
//
// If params is nil, parameters are automatically estimated using
// grid search. Otherwise, the provided parameters are used.
//
// Options:
//   - OptGridPoints(n): set the number of grid points for brute-force search
//   - OptRemoveBias(b): remove bias from fitted values
func (m *Model) Fit(data []float64, params *Params, opts ...FitOption) (*Result, error) {
	// Apply options
	options := fitOptions{
		gridPoints: 20,
		removeBias: false,
	}
	for _, o := range opts {
		o(&options)
	}

	// Validate and set data
	if err := validateData(data, m.config); err != nil {
		return nil, err
	}
	m.data = data
	m.nobs = len(data)
	m.y = data

	// Apply Box-Cox if configured
	if m.config.UseBoxCox != nil {
		m.boxcox = true
		lam := *m.config.UseBoxCox
		if lam == 0 {
			m.lambda = 0
			m.y = BoxCox(data, 0)
		} else {
			m.lambda = lam
			m.y = BoxCox(data, lam)
		}
	}

	var finalParams Params
	var mask []bool

	if params != nil {
		// Use provided parameters
		finalParams = *params
		if finalParams.InitialSeasonal == nil {
			_, _, seas := InitValues(m.y, m.config)
			finalParams.InitialSeasonal = seas
		}
		if finalParams.InitialLevel == 0 {
			lvl, _, _ := InitValues(m.y, m.config)
			finalParams.InitialLevel = lvl
		}
		if finalParams.InitialTrend == 0 && m.config.HasTrend() {
			_, tr, _ := InitValues(m.y, m.config)
			finalParams.InitialTrend = tr
		}
		mask = make([]bool, 6+m.config.SeasonalPeriods)
	} else {
		// Auto-optimize based on selected optimizer
		var optResult OptimizeResult
		switch options.optimizer {
		case OptimizerFortran:
			optResult = OptimizeFortran(m.y, m.config, options.gridPoints)
		case OptimizerLBFGS:
			optResult = OptimizeLBFGS(m.y, m.config, options.gridPoints)
		case OptimizerNelderMead:
			optResult = Optimize(m.y, m.config, nil, options.gridPoints)
		default:
			// OptimizerDefault or OptimizerBest: try multiple strategies
			optResult = OptimizeBest(m.y, m.config)
		}
		finalParams = optResult.Params
		mask = optResult.Mask
	}

	return m.predict(finalParams, mask, options.removeBias), nil
}

// predict runs the engine and packages the result.
func (m *Model) predict(p Params, mask []bool, removeBias bool) *Result {
	h := 0 // in-sample prediction
	raw := engine(m.y, p, m.config, h)

	residuals, biasCorrected := ComputeResiduals(m.y, raw.fittedValues, removeBias)

	k := ComputeK(m.config)
	sse, aic, aicc, bic := ComputeDiagnostics(residuals, k, m.nobs)

	// Recalculate SSE based on possibly bias-corrected values
	if removeBias {
		sse = sumSquaredErrors(m.y, biasCorrected)
	}

	// If Box-Cox was used, inverse-transform the fitted values
	fittedVals := raw.fittedValues
	if m.boxcox {
		fittedVals = InvBoxCox(fittedVals, m.lambda)
	}

	return &Result{
		FittedValues: fittedVals,
		ForecastValues: raw.forecast,
		Residuals:      residuals,
		Level:          raw.level,
		Trend:          raw.trend,
		Season:         raw.season,
		SSE:            sse,
		AIC:            aic,
		AICc:           aicc,
		BIC:            bic,
		Params:         p,
		Optimized:      mask,
		Nobs:           m.nobs,
		K:              k,
	}
}

// Forecast generates h-step-ahead forecasts using the given parameters.
//
// This is a convenience method for when you already have parameters
// and only want forecasts.
func (m *Model) Forecast(data []float64, p Params, h int) (*Result, error) {
	if h < 0 {
		return nil, fmt.Errorf("holtwinters: forecast horizon must be >= 0, got %d", h)
	}
	if err := validateData(data, m.config); err != nil {
		return nil, err
	}
	m.data = data
	m.nobs = len(data)
	m.y = data
	if m.config.UseBoxCox != nil {
		m.boxcox = true
		lam := *m.config.UseBoxCox
		m.lambda = lam
		m.y = BoxCox(data, lam)
	}

	raw := engine(m.y, p, m.config, h)

	residuals, biasCorrected := ComputeResiduals(m.y, raw.fittedValues, false)

	sse, aic, aicc, bic := ComputeDiagnostics(residuals, ComputeK(m.config), m.nobs)
	_ = biasCorrected

	fittedVals := raw.fittedValues
	forecast := raw.forecast
	if m.boxcox {
		fittedVals = InvBoxCox(fittedVals, m.lambda)
		forecast = InvBoxCox(forecast, m.lambda)
	}

	return &Result{
		FittedValues: fittedVals,
		ForecastValues: forecast,
		Residuals:      residuals,
		Level:        raw.level,
		Trend:        raw.trend,
		Season:       raw.season,
		SSE:          sse,
		AIC:          aic,
		AICc:         aicc,
		BIC:          bic,
		Params:       p,
		Nobs:         m.nobs,
		K:            ComputeK(m.config),
	}, nil
}

// --- Fit options ---

type fitOptions struct {
	gridPoints int
	removeBias bool
		optimizer  OptimizerType
}

// FitOption configures the Fit method.
type FitOption func(*fitOptions)

// OptGridPoints sets the number of grid points for brute-force parameter search.
// Default is 20. Higher values give more precise estimates but are slower.
func OptGridPoints(n int) FitOption {
	return func(o *fitOptions) {
		if n > 0 {
			o.gridPoints = n
		}
	}
}

// OptRemoveBias enables bias removal from fitted values.
// When true, the mean residual is added back to fitted values.
func OptRemoveBias(remove bool) FitOption {
	return func(o *fitOptions) {
		o.removeBias = remove
	}
}


	// OptOptimizer selects the optimization algorithm.
	//
	//   - OptimizerDefault / OptimizerBest: tries NelderMead + seasonal decomposition (default)
	//   - OptimizerNelderMead: grid search + Nelder-Mead simplex
	//   - OptimizerLBFGS: grid search + L-BFGS quasi-Newton (inspired by go-prophet)
	func OptOptimizer(t OptimizerType) FitOption {
		return func(o *fitOptions) {
			o.optimizer = t
		}
	}
// --- Convenience functions ---

// SimpleExpSmoothing fits a simple exponential smoothing model (level only).
func SimpleExpSmoothing(data []float64, alpha float64) (*Result, error) {
	config := Config{
		InitMethod: InitEstimated,
	}
	model, err := NewWithData(data, config)
	if err != nil {
		return nil, err
	}
	params := &Params{Alpha: alpha}
	return model.Fit(data, params)
}

// Holt fits Holt's linear trend model (level + trend, no seasonal).
func Holt(data []float64, trend TrendType, damped bool, alpha, beta, phi float64) (*Result, error) {
	config := Config{
		Trend:       trend,
		DampedTrend: damped,
		InitMethod:  InitEstimated,
	}
	model, err := NewWithData(data, config)
	if err != nil {
		return nil, err
	}
	params := &Params{
		Alpha: alpha,
		Beta:  beta,
		Phi:   phi,
	}
	return model.Fit(data, params)
}

// HoltWinters fits the full Holt-Winters model (level + trend + seasonal).
func HoltWinters(data []float64, trend TrendType, seasonal SeasonalType, periods int, damped bool, alpha, beta, gamma, phi float64) (*Result, error) {
	config := Config{
		Trend:           trend,
		DampedTrend:     damped,
		Seasonal:        seasonal,
		SeasonalPeriods: periods,
		InitMethod:      InitEstimated,
	}
	model, err := NewWithData(data, config)
	if err != nil {
		return nil, err
	}
	params := &Params{
		Alpha: alpha,
		Beta:  beta,
		Gamma: gamma,
		Phi:   phi,
	}
	return model.Fit(data, params)
}
