// Zero-knowledge inference for the sepsis student (Groth16, BLS12-377).
//
// Public : C (commitment to the input), Y (decision). K is built into the circuit,
//
//	so the verifying key is specific to K.
//
// Private: X (preprocessed input), R (commitment randomness).
// Proves : C = Poseidon2(X, R), exactly one rule in K matches X, and Y is its label.
//
// Run (after export_k.py):  go run .
package main

import (
	"crypto/rand"
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"math/big"
	"os"
	"runtime"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark-crypto/ecc/bls12-377/fr"
	nativeposeidon2 "github.com/consensys/gnark-crypto/ecc/bls12-377/fr/poseidon2"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/witness"
	"github.com/consensys/gnark/constraint"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"github.com/consensys/gnark/logger"
	"github.com/consensys/gnark/std/hash/poseidon2"
)

const perElement = 3 // 64-bit values packed into one field element before hashing

// ---------- knowledge object ----------

type jsonK struct {
	Student  string   `json:"student"`
	Fold     int      `json:"fold"`
	Features []string `json:"features"`
	Rules    []struct {
		Conditions []struct {
			Feature   string  `json:"feature"`
			Op        string  `json:"op"`
			Threshold float64 `json:"threshold"`
		} `json:"conditions"`
		Label int `json:"predicted_label"`
	} `json:"rules"`
}

type comparison struct {
	feature   int
	threshold uint64
}

type literal struct {
	test    int
	greater bool // false: x <= t, true: x > t
}

type rule struct {
	literals []literal
	label    int
}

type knowledge struct {
	nFeatures int
	tests     []comparison // distinct (feature, threshold) comparisons
	rules     []rule
}

// encode maps a float64 to a uint64 that sorts the same way, so the circuit's
// integer comparisons give exactly the same result as Python's float ones.
func encode(v float64) uint64 {
	if math.IsNaN(v) {
		log.Fatal("NaN in input")
	}
	v += 0.0 // -0.0 becomes +0.0
	b := math.Float64bits(v)
	if b>>63 == 1 {
		return ^b
	}
	return b | 1<<63
}

func loadK(path string) (jsonK, *knowledge) {
	raw, err := os.ReadFile(path)
	check(err)
	var j jsonK
	check(json.Unmarshal(raw, &j))

	index := map[string]int{}
	for i, f := range j.Features {
		index[f] = i
	}
	k := &knowledge{nFeatures: len(j.Features)}
	seen := map[comparison]int{}
	for _, r := range j.Rules {
		out := rule{label: r.Label}
		for _, c := range r.Conditions {
			f, ok := index[c.Feature]
			if !ok || (c.Op != "<=" && c.Op != ">") {
				log.Fatalf("bad condition %+v", c)
			}
			t := comparison{f, encode(c.Threshold)}
			id, ok := seen[t]
			if !ok {
				id = len(k.tests)
				seen[t] = id
				k.tests = append(k.tests, t)
			}
			out.literals = append(out.literals, literal{id, c.Op == ">"})
		}
		k.rules = append(k.rules, out)
	}
	return j, k
}

// ---------- circuit ----------

type Circuit struct {
	C frontend.Variable   `gnark:",public"`
	Y frontend.Variable   `gnark:",public"`
	X []frontend.Variable `gnark:",secret"`
	R frontend.Variable   `gnark:",secret"`

	k *knowledge // constants, not part of the witness
}

func (c *Circuit) Define(api frontend.API) error {
	// 1. every input is a 64-bit value
	for _, x := range c.X {
		api.ToBinary(x, 64)
	}

	// 2. C is the commitment to (X, R)
	h, err := poseidon2.NewMerkleDamgardHasher(api)
	if err != nil {
		return err
	}
	for i := 0; i < len(c.X); i += perElement {
		packed := frontend.Variable(0)
		for j := 0; j < perElement && i+j < len(c.X); j++ {
			packed = api.Add(packed, api.Mul(c.X[i+j], new(big.Int).Lsh(big.NewInt(1), uint(64*j))))
		}
		h.Write(packed)
	}
	h.Write(c.R)
	api.AssertIsEqual(h.Sum(), c.C)

	// 3. evaluate each distinct comparison once: le = (x <= t)
	two64 := new(big.Int).Lsh(big.NewInt(1), 64)
	le := make([]frontend.Variable, len(c.k.tests))
	for i, t := range c.k.tests {
		shifted := new(big.Int).Add(two64, new(big.Int).SetUint64(t.threshold))
		bits := api.ToBinary(api.Sub(shifted, c.X[t.feature]), 65)
		le[i] = bits[64] // set exactly when t >= x
	}

	// 4. exactly one rule matches, and Y is its label
	matches := frontend.Variable(0)
	decision := frontend.Variable(0)
	for _, r := range c.k.rules {
		m := frontend.Variable(1)
		for _, l := range r.literals {
			v := le[l.test]
			if l.greater {
				v = api.Sub(1, v)
			}
			m = api.Mul(m, v)
		}
		matches = api.Add(matches, m)
		if r.label == 1 {
			decision = api.Add(decision, m)
		}
	}
	api.AssertIsEqual(matches, 1)
	api.AssertIsEqual(c.Y, decision)
	return nil
}

// ---------- prover helpers ----------

func commit(x []uint64, r *big.Int) *big.Int {
	h := nativeposeidon2.NewMerkleDamgardHasher()
	write := func(v *big.Int) {
		var e fr.Element
		e.SetBigInt(v)
		b := e.Bytes()
		_, err := h.Write(b[:])
		check(err)
	}
	for i := 0; i < len(x); i += perElement {
		packed := new(big.Int)
		for j := 0; j < perElement && i+j < len(x); j++ {
			packed.Add(packed, new(big.Int).Lsh(new(big.Int).SetUint64(x[i+j]), uint(64*j)))
		}
		write(packed)
	}
	write(r)
	return new(big.Int).SetBytes(h.Sum(nil))
}

func randomness() *big.Int {
	r, err := rand.Int(rand.Reader, ecc.BLS12_377.ScalarField())
	check(err)
	return r
}

func assignment(x []uint64, r, c *big.Int, y int) *Circuit {
	a := &Circuit{C: c, Y: y, R: r, X: make([]frontend.Variable, len(x))}
	for i, v := range x {
		a.X[i] = v
	}
	return a
}

type sample struct {
	x []uint64
	y int // decision made by the Python student
}

func loadSamples(path string, features []string) []sample {
	f, err := os.Open(path)
	check(err)
	defer f.Close()
	rows, err := csv.NewReader(f).ReadAll()
	check(err)
	n := len(features)
	for i, name := range features {
		if rows[0][i] != name {
			log.Fatalf("column %d is %q, K expects %q", i, rows[0][i], name)
		}
	}
	var out []sample
	for _, row := range rows[1:] {
		s := sample{x: make([]uint64, n)}
		for i := 0; i < n; i++ {
			v, err := strconv.ParseFloat(row[i], 64)
			check(err)
			s.x[i] = encode(v)
		}
		s.y, err = strconv.Atoi(row[n])
		check(err)
		out = append(out, s)
	}
	return out
}

type counter struct{ n int64 }

func (c *counter) Write(p []byte) (int, error) { c.n += int64(len(p)); return len(p), nil }

func size(w io.WriterTo) int64 {
	c := &counter{}
	_, err := w.WriteTo(c)
	check(err)
	return c.n
}

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}

// ---------- main ----------

func main() {
	nProve := flag.Int("n", 100, "number of test stays to prove and verify")
	nCheck := flag.Int("check", 0, "number of test stays to check against Python (0 = all)")
	threads := flag.Int("threads", 1, "CPU threads used for the timed steps")
	dir := flag.String("dir", ".", "folder holding K.json and private/test_inputs.csv")
	flag.Parse()
	logger.Disable()
	check(os.Chdir(*dir))

	j, k := loadK("K.json")
	samples := loadSamples("private/test_inputs.csv", j.Features)
	fmt.Printf("student=%s fold=%d rules=%d features=%d comparisons=%d test stays=%d\n",
		j.Student, j.Fold, len(k.rules), k.nFeatures, len(k.tests), len(samples))

	runtime.GOMAXPROCS(*threads)
	start := time.Now()
	ccs, err := frontend.Compile(ecc.BLS12_377.ScalarField(), r1cs.NewBuilder,
		&Circuit{X: make([]frontend.Variable, k.nFeatures), k: k})
	check(err)
	compileTime := time.Since(start)
	fmt.Printf("constraints=%d compile=%.2fs\n", ccs.GetNbConstraints(), compileTime.Seconds())

	// ----- does the circuit reach the same decision as Python? -----
	total := len(samples)
	if *nCheck > 0 && *nCheck < total {
		total = *nCheck
	}
	runtime.GOMAXPROCS(runtime.NumCPU())
	var agree atomic.Int64
	var wg sync.WaitGroup
	jobs := make(chan sample)
	for w := 0; w < runtime.NumCPU(); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for s := range jobs {
				r := randomness()
				w, err := frontend.NewWitness(assignment(s.x, r, commit(s.x, r), s.y), ecc.BLS12_377.ScalarField())
				check(err)
				if ccs.IsSolved(w) == nil {
					agree.Add(1)
				}
			}
		}()
	}
	for _, s := range samples[:total] {
		jobs <- s
	}
	close(jobs)
	wg.Wait()
	fmt.Printf("circuit agrees with Python on %d/%d stays\n", agree.Load(), total)
	if int(agree.Load()) != total {
		log.Fatal("circuit and Python disagree")
	}

	// ----- setup, prove, verify -----
	runtime.GOMAXPROCS(*threads)
	start = time.Now()
	pk, vk, err := groth16.Setup(ccs)
	check(err)
	setupTime := time.Since(start)
	fmt.Printf("setup=%.2fs proving key=%.2f MB verifying key=%d bytes\n",
		setupTime.Seconds(), float64(size(pk))/1e6, size(vk))

	if *nProve > len(samples) {
		*nProve = len(samples)
	}
	var proveTotal, verifyTotal time.Duration
	proveMin, verifyMin := time.Duration(math.MaxInt64), time.Duration(math.MaxInt64)
	var proveMax, verifyMax time.Duration
	var proofBytes int64
	for i := 0; i < *nProve; i++ {
		s := samples[i]
		r := randomness()
		c := commit(s.x, r)

		start = time.Now()
		w, err := frontend.NewWitness(assignment(s.x, r, c, s.y), ecc.BLS12_377.ScalarField())
		check(err)
		proof, err := groth16.Prove(ccs, pk, w)
		check(err)
		dp := time.Since(start)
		proveTotal += dp
		proveMin, proveMax = min(proveMin, dp), max(proveMax, dp)

		public, err := w.Public()
		check(err)
		start = time.Now()
		check(groth16.Verify(proof, vk, public))
		dv := time.Since(start)
		verifyTotal += dv
		verifyMin, verifyMax = min(verifyMin, dv), max(verifyMax, dv)
		proofBytes = size(proof)

		if i == 0 {
			rejects(ccs, vk, proof, s, r, c)
		}
	}
	fmt.Printf("proved and verified %d stays (threads=%d)\n", *nProve, *threads)
	fmt.Printf("mean prove=%.4fs mean verify=%.5fs proof=%d bytes\n",
		proveTotal.Seconds()/float64(*nProve), verifyTotal.Seconds()/float64(*nProve), proofBytes)
	fmt.Printf("RESULT student=%s rules=%d constraints=%d setup_s=%.3f prove_mean_s=%.4f prove_min_s=%.4f prove_max_s=%.4f "+
		"verify_mean_ms=%.3f verify_min_ms=%.3f verify_max_ms=%.3f proof_bytes=%d pk_mb=%.2f vk_bytes=%d proofs=%d threads=%d\n",
		j.Student, len(k.rules), ccs.GetNbConstraints(), setupTime.Seconds(),
		proveTotal.Seconds()/float64(*nProve), proveMin.Seconds(), proveMax.Seconds(),
		1000*verifyTotal.Seconds()/float64(*nProve), 1000*verifyMin.Seconds(), 1000*verifyMax.Seconds(),
		proofBytes, float64(size(pk))/1e6, size(vk), *nProve, *threads)
}

// rejects runs the cheating cases; each one must fail.
func rejects(ccs constraint.ConstraintSystem,
	vk groth16.VerifyingKey, proof groth16.Proof, s sample, r, c *big.Int) {
	field := ecc.BLS12_377.ScalarField()
	mk := func(a *Circuit) witness.Witness {
		w, err := frontend.NewWitness(a, field)
		check(err)
		return w
	}
	mustFail := func(name string, err error) {
		if err == nil {
			log.Fatalf("SOUNDNESS FAILURE: %s was accepted", name)
		}
		fmt.Printf("  rejected: %s\n", name)
	}
	other := new(big.Int).Add(c, big.NewInt(1))
	changed := append([]uint64(nil), s.x...)
	changed[0]++

	mustFail("proving the opposite decision", ccs.IsSolved(mk(assignment(s.x, r, c, 1-s.y))))
	mustFail("proving with an input that differs from the committed one", ccs.IsSolved(mk(assignment(changed, r, c, s.y))))

	flipped, err := mk(assignment(s.x, r, c, 1-s.y)).Public()
	check(err)
	mustFail("verifying the proof with the decision flipped", groth16.Verify(proof, vk, flipped))
	moved, err := mk(assignment(s.x, r, other, s.y)).Public()
	check(err)
	mustFail("verifying the proof with another commitment", groth16.Verify(proof, vk, moved))
}
