// Package vectors implements basic vector and matrix operations from scratch (no external libs).
// It provides fundamental linear algebra operations commonly used in graphics, ML, and physics.
package vectors

import (
	"errors"
	"math"
)

// Vectors is the engine that orchestrates all vector and matrix operations.
// It uses a struct with methods to provide an object-oriented interface in Go.
type Vectors struct{}

// New creates and returns a new Vectors engine instance.
func New() *Vectors {
	return &Vectors{}
}

// ErrDimMismatch is returned when vector/matrix dimensions are incompatible for an operation.
var ErrDimMismatch = errors.New("Las dimensiones no coinciden")

// sameSize validates that two vectors have the same non-zero dimension.
// This is required for element-wise operations like Add, Subtract, and Dot
// where each component of v must pair with a component of w.
func (vs *Vectors) sameSize(v, w []float64) error {
	if len(v) != len(w) {
		return ErrDimMismatch
	}
	if len(v) == 0 {
		return ErrDimMismatch
	}
	return nil
}

// isMatrixValid checks that a matrix is rectangular (all rows have the same length)
// and non-empty. This ensures matrix operations are well-defined.
func (vs *Vectors) isMatrixValid(A [][]float64) error {
	if len(A) == 0 || len(A[0]) == 0 {
		return ErrDimMismatch
	}
	cols := len(A[0])
	for i := 1; i < len(A); i++ {
		if len(A[i]) != cols {
			return ErrDimMismatch
		}
	}
	return nil
}

// Add performs vector addition: result[i] = v[i] + w[i].
// Geometrically, this places vector w at the tip of v and finds where it ends.
// Both vectors must have the same dimension.
func (vs *Vectors) Add(v, w []float64) ([]float64, error) {
	if err := vs.sameSize(v, w); err != nil {
		return nil, err
	}

	result := make([]float64, len(v))
	for i := 0; i < len(v); i++ {
		result[i] = v[i] + w[i]
	}
	return result, nil
}

// Subtract performs vector subtraction: result[i] = v[i] - w[i].
// Geometrically, this gives the vector pointing from w's tip to v's tip.
// Both vectors must have the same dimension.
func (vs *Vectors) Subtract(v, w []float64) ([]float64, error) {
	if err := vs.sameSize(v, w); err != nil {
		return nil, err
	}

	result := make([]float64, len(v))
	for i := 0; i < len(v); i++ {
		result[i] = v[i] - w[i]
	}
	return result, nil
}

// Scale multiplies each component of vector v by scalar alpha: result[i] = alpha * v[i].
// When alpha > 1 the vector stretches, when 0 < alpha < 1 it shrinks,
// and when alpha < 0 it reverses direction.
func (vs *Vectors) Scale(v []float64, alpha float64) ([]float64, error) {
	if len(v) == 0 {
		return nil, ErrDimMismatch
	}

	result := make([]float64, len(v))
	for i := 0; i < len(v); i++ {
		result[i] = v[i] * alpha
	}
	return result, nil
}

// Dot computes the dot product (inner product): sum of v[i] * w[i].
// The result is a scalar that measures how aligned two vectors are:
//   - Positive: vectors point in similar directions
//   - Zero: vectors are perpendicular (orthogonal)
//   - Negative: vectors point in opposite directions
//
// Also used to compute: ||v||² = v · v, and projections.
func (vs *Vectors) Dot(v, w []float64) (float64, error) {
	if err := vs.sameSize(v, w); err != nil {
		return 0, err
	}

	sum := 0.0
	for i := 0; i < len(v); i++ {
		sum += v[i] * w[i]
	}
	return sum, nil
}

// Transform applies a matrix transformation to a vector: result = A * v.
// For an (m x n) matrix and an n-dimensional vector, produces an m-dimensional result.
// Each output component is the dot product of a matrix row with the input vector.
// Used for rotations, scaling, shearing, and other linear transformations.
func (vs *Vectors) Transform(A [][]float64, v []float64) ([]float64, error) {
	if err := vs.isMatrixValid(A); err != nil {
		return nil, err
	}
	if len(v) == 0 {
		return nil, ErrDimMismatch
	}

	rows := len(A)
	cols := len(A[0])
	if len(v) != cols {
		return nil, ErrDimMismatch
	}

	result := make([]float64, rows)
	for i := 0; i < rows; i++ {
		sum := 0.0
		for j := 0; j < cols; j++ {
			sum += A[i][j] * v[j]
		}
		result[i] = sum
	}
	return result, nil
}

// Compose performs matrix multiplication: result = A * B.
// For an (r x k) matrix A and a (k x c) matrix B, produces an (r x c) result.
// Represents the composition of two linear transformations: applying B first, then A.
// This is the foundation for chaining transformations (e.g., rotate then scale).
func (vs *Vectors) Compose(A, B [][]float64) ([][]float64, error) {
	if err := vs.isMatrixValid(A); err != nil {
		return nil, err
	}
	if err := vs.isMatrixValid(B); err != nil {
		return nil, err
	}

	r := len(A)
	k := len(A[0])
	if len(B) != k {
		return nil, ErrDimMismatch
	}
	c := len(B[0])

	result := make([][]float64, r)
	for i := 0; i < r; i++ {
		result[i] = make([]float64, c)
		for j := 0; j < c; j++ {
			sum := 0.0
			for t := 0; t < k; t++ {
				sum += A[i][t] * B[t][j]
			}
			result[i][j] = sum
		}
	}
	return result, nil
}

// LinearCombination computes: result = weights[0]*vecs[0] + weights[1]*vecs[1] + ...
// This is fundamental in linear algebra - it creates new vectors from weighted sums
// of existing vectors. Used to express any vector as a combination of basis vectors,
// and is the core operation in solving systems of linear equations.
func (vs *Vectors) LinearCombination(vecs [][]float64, weights []float64) ([]float64, error) {
	if len(vecs) == 0 || len(weights) == 0 || len(vecs) != len(weights) {
		return nil, ErrDimMismatch
	}
	d := len(vecs[0])
	if d == 0 {
		return nil, ErrDimMismatch
	}
	for i := 1; i < len(vecs); i++ {
		if len(vecs[i]) != d {
			return nil, ErrDimMismatch
		}
	}

	result := make([]float64, d)
	for i := 0; i < len(vecs); i++ {
		for j := 0; j < d; j++ {
			result[j] += weights[i] * vecs[i][j]
		}
	}
	return result, nil
}

// ApplyTransformations applies a sequence of matrix transformations to a vector.
// Computes: matrices[n-1] * ... * matrices[1] * matrices[0] * v
// The matrices are applied in order: first matrices[0], then matrices[1], etc.
// Useful for graphics pipelines where objects undergo multiple transformations.
func (vs *Vectors) ApplyTransformations(v []float64, matrices [][][]float64) ([]float64, error) {
	if len(v) == 0 {
		return nil, ErrDimMismatch
	}

	current := make([]float64, len(v))
	copy(current, v)

	for i := 0; i < len(matrices); i++ {
		next, err := vs.Transform(matrices[i], current)
		if err != nil {
			return nil, err
		}
		current = next
	}
	return current, nil
}

// Project computes the orthogonal projection of v onto w: proj_w(v) = ((v·w)/(w·w)) * w.
// This extracts the component of v that lies in the direction of w.
// Geometrically, it's the "shadow" of v cast onto the line defined by w.
// Returns an error if w is the zero vector (no direction to project onto).
func (vs *Vectors) Project(v, w []float64) ([]float64, error) {
	if err := vs.sameSize(v, w); err != nil {
		return nil, err
	}

	ww, err := vs.Dot(w, w)
	if err != nil {
		return nil, err
	}
	if ww == 0 {
		return nil, errors.New("no se puede proyectar sobre el vector cero")
	}

	vw, err := vs.Dot(v, w)
	if err != nil {
		return nil, err
	}

	scalar := vw / ww
	return vs.Scale(w, scalar)
}

// Norm computes the Euclidean norm (magnitude/length) of a vector: ||v|| = sqrt(sum of v[i]²).
// This is the distance from the origin to the point represented by the vector.
// Used in normalization, distance calculations, and as a building block for other operations.
func (vs *Vectors) Norm(v []float64) (float64, error) {
	if len(v) == 0 {
		return 0, ErrDimMismatch
	}
	sumSquares := 0.0
	for i := 0; i < len(v); i++ {
		sumSquares += v[i] * v[i]
	}
	return math.Sqrt(sumSquares), nil
}

// Normalize returns a unit vector (length = 1) pointing in the same direction as v.
// Computed as: v / ||v||.
// Useful when only direction matters, not magnitude (e.g., surface normals, directions).
// Returns an error for the zero vector since it has no defined direction.
func (vs *Vectors) Normalize(v []float64) ([]float64, error) {
	n, err := vs.Norm(v)
	if err != nil {
		return nil, err
	}
	if n == 0 {
		return nil, errors.New("no se puede normalizar el vector cero")
	}
	return vs.Scale(v, 1.0/n)
}

// CosineSimilarity computes the cosine of the angle between two vectors:
// cos(θ) = (v · w) / (||v|| * ||w||).
// Returns a value between -1 and 1:
//   - 1: vectors point in the same direction
//   - 0: vectors are perpendicular (90°)
//   - -1: vectors point in opposite directions
//
// Scale-invariant: only measures direction similarity, ignoring magnitude.
// Widely used in ML for comparing document/word embeddings.
func (vs *Vectors) CosineSimilarity(v, w []float64) (float64, error) {
	if err := vs.sameSize(v, w); err != nil {
		return 0, err
	}

	d, err := vs.Dot(v, w)
	if err != nil {
		return 0, err
	}
	nv, err := vs.Norm(v)
	if err != nil {
		return 0, err
	}
	nw, err := vs.Norm(w)
	if err != nil {
		return 0, err
	}
	if nv == 0 || nw == 0 {
		return 0, errors.New("cosine similarity no está definida para el vector cero")
	}

	return d / (nv * nw), nil
}
