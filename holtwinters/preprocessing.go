package holtwinters

import (
	"fmt"
	"math"
)

// BoxCox applies the Box-Cox transformation to the data.
//
//	lambda = 0  → log transform: y' = ln(y)
//	lambda ≠ 0  → y' = (y^lambda - 1) / lambda
func BoxCox(y []float64, lambda float64) []float64 {
	result := make([]float64, len(y))
	if lambda == 0 {
		for i, v := range y {
			result[i] = math.Log(v)
		}
	} else {
		for i, v := range y {
			result[i] = (math.Pow(v, lambda) - 1) / lambda
		}
	}
	return result
}

// InvBoxCox applies the inverse Box-Cox transformation.
//
//	lambda = 0  → y = exp(y')
//	lambda ≠ 0  → y = (lambda * y' + 1)^(1/lambda)
func InvBoxCox(y []float64, lambda float64) []float64 {
	result := make([]float64, len(y))
	if lambda == 0 {
		for i, v := range y {
			result[i] = math.Exp(v)
		}
	} else {
		for i, v := range y {
			result[i] = math.Pow(lambda*v+1, 1/lambda)
		}
	}
	return result
}

// EstimateBoxCoxLambda estimates the optimal Box-Cox lambda via
// maximum likelihood on a grid of candidate values.
//
// This is a simplified version of scipy.stats.boxcox.
// For production use, a more precise optimizer can be substituted.
func EstimateBoxCoxLambda(y []float64) float64 {
	candidates := []float64{-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2}
	bestLambda := 1.0
	bestLL := math.Inf(-1)
	n := float64(len(y))

	for _, lam := range candidates {
		transformed := BoxCox(y, lam)
		// Log-likelihood for Box-Cox
		mu := mean(transformed)
		variance := 0.0
		for _, v := range transformed {
			diff := v - mu
			variance += diff * diff
		}
		variance /= n
		if variance <= 0 {
			continue
		}
		ll := -n/2*math.Log(variance) + (lam-1)*n*meanLog(y)
		if ll > bestLL {
			bestLL = ll
			bestLambda = lam
		}
	}
	return bestLambda
}

// mean computes the arithmetic mean.
func mean(x []float64) float64 {
	if len(x) == 0 {
		return 0
	}
	sum := 0.0
	for _, v := range x {
		sum += v
	}
	return sum / float64(len(x))
}

// meanLog computes the mean of log(x).
func meanLog(x []float64) float64 {
	if len(x) == 0 {
		return 0
	}
	sum := 0.0
	for _, v := range x {
		sum += math.Log(v)
	}
	return sum / float64(len(x))
}

// validateData checks data constraints before fitting.
func validateData(data []float64, c Config) error {
	if err := c.Validate(data); err != nil {
		return err
	}
	if len(data) == 0 {
		return fmt.Errorf("holtwinters: data must not be empty")
	}
	if c.HasSeasonal() && len(data) < c.SeasonalPeriods {
		return fmt.Errorf("holtwinters: data length (%d) must be at least seasonal_periods (%d)",
			len(data), c.SeasonalPeriods)
	}
	return nil
}
