// Package main demonstrates all operations from the vectors library.
package main

import (
	"fmt"
	"hello-go/vectors"
)

func main() {
	vs := vectors.New()

	fmt.Println("=== Basic Operations ===")

	v := []float64{1, 2}
	w := []float64{3, 4}

	// Add: v + w = (1+3, 2+4) = (4, 6)
	sum, _ := vs.Add(v, w)
	fmt.Println("Add: v + w =", sum)

	// Subtract: w - v = (3-1, 4-2) = (2, 2)
	diff, _ := vs.Subtract(w, v)
	fmt.Println("Subtract: w - v =", diff)

	// Scale: 3 * v = (3*1, 3*2) = (3, 6)
	scaled, _ := vs.Scale(v, 3)
	fmt.Println("Scale: 3 * v =", scaled)

	fmt.Println("\n=== Linear Algebra ===")

	// Dot: v · w = (1*3) + (2*4) = 3 + 8 = 11
	dot, _ := vs.Dot(v, w)
	fmt.Println("Dot: v · w =", dot)

	// Transform: apply 90° rotation matrix to v
	// (1, 2) rotates to (-2, 1)
	rotation := [][]float64{
		{0, -1},
		{1, 0},
	}
	transformed, _ := vs.Transform(rotation, v)
	fmt.Println("Transform: rotate v 90° =", transformed)

	// Compose: multiply two matrices (rotation * scale)
	scale2x := [][]float64{
		{2, 0},
		{0, 2},
	}
	composed, _ := vs.Compose(rotation, scale2x)
	fmt.Println("Compose: rotation * scale2x =", composed)

	fmt.Println("\n=== Linear Combination ===")

	// LinearCombination: 2*e1 + 3*e2 where e1=(1,0), e2=(0,1)
	// Result: (2, 3)
	basis := [][]float64{
		{1, 0},
		{0, 1},
	}
	weights := []float64{2, 3}
	combo, _ := vs.LinearCombination(basis, weights)
	fmt.Println("LinearCombination: 2*(1,0) + 3*(0,1) =", combo)

	fmt.Println("\n=== Transformation Chain ===")

	// ApplyTransformations: scale by 2, then rotate 90°
	// (1, 2) → scale → (2, 4) → rotate → (-4, 2)
	chain := [][][]float64{scale2x, rotation}
	chained, _ := vs.ApplyTransformations(v, chain)
	fmt.Println("ApplyTransformations: scale then rotate =", chained)

	fmt.Println("\n=== Geometry ===")

	// Norm: ||(3, 4)|| = sqrt(9 + 16) = 5
	norm, _ := vs.Norm([]float64{3, 4})
	fmt.Println("Norm: ||(3,4)|| =", norm)

	// Normalize: (3, 4) / 5 = (0.6, 0.8)
	unit, _ := vs.Normalize([]float64{3, 4})
	fmt.Println("Normalize: (3,4) → unit =", unit)

	// Project: project (3, 4) onto x-axis (1, 0)
	// Result: (3, 0) - the x-component only
	proj, _ := vs.Project([]float64{3, 4}, []float64{1, 0})
	fmt.Println("Project: (3,4) onto x-axis =", proj)

	// CosineSimilarity: angle between v and w
	// High value (~0.98) means they point in similar directions
	cos, _ := vs.CosineSimilarity(v, w)
	fmt.Println("CosineSimilarity: v and w =", cos)

	// CosineSimilarity: perpendicular vectors
	// (1, 0) and (0, 1) are at 90°, so cos = 0
	cosPerp, _ := vs.CosineSimilarity([]float64{1, 0}, []float64{0, 1})
	fmt.Println("CosineSimilarity: perpendicular =", cosPerp)
}
