//go:build !nexscene

package main

import "math"

func sceneSin(x float64) float64 { return math.Sin(x) }
func sceneCos(x float64) float64 { return math.Cos(x) }
func sceneExp(x float64) float64 { return math.Exp(x) }
