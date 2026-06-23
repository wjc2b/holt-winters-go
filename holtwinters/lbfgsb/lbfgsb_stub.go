//go:build !windows || !amd64

package lbfgsb

// Minimize stub for non-windows/amd64 platforms.
// The L-BFGS-B DLL is only available on windows/amd64.
func (lbfgsb *Lbfgsb) Minimize(
	objective FunctionWithGradient,
	initialPoint []float64) (
	minimum PointValueGradient,
	exitStatus ExitStatus) {

	exitStatus.Code = FAILURE
	exitStatus.Message = "lbfgsb: Minimize is only supported on windows/amd64 (lbfgsb.dll required)"
	return
}
