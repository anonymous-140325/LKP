package main

import (
	"math"
	"testing"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

// The integer encoding must keep the order of floats, including negatives and zero.
func TestEncodeKeepsOrder(t *testing.T) {
	v := []float64{math.Inf(-1), -1e300, -37.5, -1, -math.SmallestNonzeroFloat64, 0,
		math.SmallestNonzeroFloat64, 1, 81.58, math.Nextafter(81.58, 100), 1e300, math.Inf(1)}
	for i := range v {
		for j := range v {
			if (v[i] <= v[j]) != (encode(v[i]) <= encode(v[j])) {
				t.Fatalf("order differs for %v and %v", v[i], v[j])
			}
		}
	}
	if encode(math.Copysign(0, -1)) != encode(0) {
		t.Fatal("-0 and +0 differ")
	}
}

// Values exactly on a threshold, and one float either side of it.
func TestThresholdBoundary(t *testing.T) {
	for _, thr := range []float64{81.58, 0, -2.5} {
		k := &knowledge{nFeatures: 1,
			tests: []comparison{{0, encode(thr)}},
			rules: []rule{{[]literal{{0, false}}, 0}, {[]literal{{0, true}}, 1}}}
		for _, x := range []float64{math.Nextafter(thr, math.Inf(-1)), thr, math.Nextafter(thr, math.Inf(1))} {
			want := 0
			if x > thr {
				want = 1
			}
			in := []uint64{encode(x)}
			r := randomness()
			c := commit(in, r)
			field := ecc.BLS12_377.ScalarField()
			ccs, err := frontend.Compile(field, r1cs.NewBuilder, &Circuit{X: make([]frontend.Variable, 1), k: k})
			if err != nil {
				t.Fatal(err)
			}
			solve := func(y int) error {
				w, err := frontend.NewWitness(assignment(in, r, c, y), field)
				if err != nil {
					t.Fatal(err)
				}
				return ccs.IsSolved(w)
			}
			if err := solve(want); err != nil {
				t.Fatalf("x=%v thr=%v: correct decision rejected: %v", x, thr, err)
			}
			if solve(1-want) == nil {
				t.Fatalf("x=%v thr=%v: wrong decision accepted", x, thr)
			}
		}
	}
}
