// Zero-knowledge inference for blow-acoustic authentication (Groth16, BLS12-377).
//
// Public : CP (commitment to the probe's concepts), CR (commitment to the enrolled
//
//	reference's concepts), Y (accept = 1 / reject = 0).
//
// Private: P, Ref (16 concept values each), RP, RR (commitment randomness).
// Proves : CP = Poseidon2(P, RP), CR = Poseidon2(Ref, RR), and Y = 1 exactly when the
//
//	confidence of (P, Ref) is at least 0.98 (global threshold of the blow code).
//
// Confidence follows knowledge_matcher.py and rule_engine.py:
//
//	s_i        = exp(-0.5 * ((p_i - ref_i) / 0.2)^2)
//	similarity = mean(s_i)
//	confidence = 0.7 * similarity + 0.3 * (s_0 + s_2 + s_3 + similarity) / 4
//	           = 0.775 * similarity + 0.075 * (s_0 + s_2 + s_3)
//
// Concept values (in (0,1)) are scaled to 12-bit integers, the Gaussian is a lookup table
// over the integer difference, and the confidence is computed in integers:
//
//	640 * 65536 * confidence = 31 * sum(s_i) + 48 * (s_0 + s_2 + s_3)
//
// Run (after export_concepts.py):  go run . -model AE
package main

import (
	"crypto/rand"
	"encoding/csv"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"math/big"
	mrand "math/rand"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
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
	"github.com/consensys/gnark/std/lookup/logderivlookup"
)

const (
	nConcepts = 16
	bitWidth  = 12
	maxValue  = 1<<bitWidth - 1 // concept values are scaled to 0..4095
	scale     = 65536           // similarity values are scaled to 0..65536
	sigma     = 0.2
	wSum      = 31 // 0.775 / 16 * 640
	wNamed    = 48 // 0.075 * 640
	threshold = 0.98
	// 0.98 * 640 * 65536 = 41104179.2, rounded up
	thresholdScore = 41104180
	offset         = 1<<26 - thresholdScore
)

// concepts 0, 2 and 3 are BlowStrength, RhythmStability and SpectralConsistency
func isNamed(i int) bool { return i == 0 || i == 2 || i == 3 }

// table[d + maxValue] is the scaled Gaussian similarity for an integer difference d.
var table = func() []int {
	t := make([]int, 2*maxValue+1)
	for d := -maxValue; d <= maxValue; d++ {
		z := float64(d) / maxValue / sigma
		t[d+maxValue] = int(math.Round(math.Exp(-0.5*z*z) * scale))
	}
	return t
}()

type vec [nConcepts]int

// score is the integer confidence, computed exactly as the circuit does.
func score(p, ref vec) int {
	sum, named := 0, 0
	for i := range p {
		s := table[p[i]-ref[i]+maxValue]
		sum += s
		if isNamed(i) {
			named += s
		}
	}
	return wSum*sum + wNamed*named
}

// ---------- circuit ----------

type Circuit struct {
	CP  frontend.Variable            `gnark:",public"`
	CR  frontend.Variable            `gnark:",public"`
	Y   frontend.Variable            `gnark:",public"`
	P   [nConcepts]frontend.Variable `gnark:",secret"`
	Ref [nConcepts]frontend.Variable `gnark:",secret"`
	RP  frontend.Variable            `gnark:",secret"`
	RR  frontend.Variable            `gnark:",secret"`
}

func commitIn(api frontend.API, v []frontend.Variable, r, c frontend.Variable) error {
	packed := frontend.Variable(0)
	for i, x := range v {
		packed = api.Add(packed, api.Mul(x, new(big.Int).Lsh(big.NewInt(1), uint(bitWidth*i))))
	}
	h, err := poseidon2.NewMerkleDamgardHasher(api)
	if err != nil {
		return err
	}
	h.Write(packed, r)
	api.AssertIsEqual(h.Sum(), c)
	return nil
}

// CircuitPublicRef is the variant in which the reference is public and only the
// probe is private (same setting as the sepsis circuit, where K is public).
type CircuitPublicRef struct {
	CP  frontend.Variable            `gnark:",public"`
	Y   frontend.Variable            `gnark:",public"`
	Ref [nConcepts]frontend.Variable `gnark:",public"`
	P   [nConcepts]frontend.Variable `gnark:",secret"`
	RP  frontend.Variable            `gnark:",secret"`
}

func (c *Circuit) Define(api frontend.API) error {
	// 1. every concept value fits in 12 bits
	for i := 0; i < nConcepts; i++ {
		api.ToBinary(c.P[i], bitWidth)
		api.ToBinary(c.Ref[i], bitWidth)
	}

	// 2. both commitments
	if err := commitIn(api, c.P[:], c.RP, c.CP); err != nil {
		return err
	}
	if err := commitIn(api, c.Ref[:], c.RR, c.CR); err != nil {
		return err
	}
	decision(api, c.P[:], c.Ref[:], c.Y)
	return nil
}

func (c *CircuitPublicRef) Define(api frontend.API) error {
	for i := 0; i < nConcepts; i++ {
		api.ToBinary(c.P[i], bitWidth)
		api.ToBinary(c.Ref[i], bitWidth)
	}
	if err := commitIn(api, c.P[:], c.RP, c.CP); err != nil {
		return err
	}
	decision(api, c.P[:], c.Ref[:], c.Y)
	return nil
}

// decision constrains y to be the accept / reject result for probe p and reference ref.
func decision(api frontend.API, p, ref []frontend.Variable, y frontend.Variable) {
	// per-concept similarity from the lookup table
	t := logderivlookup.New(api)
	for _, v := range table {
		t.Insert(v)
	}
	idx := make([]frontend.Variable, nConcepts)
	for i := range idx {
		idx[i] = api.Add(api.Sub(p[i], ref[i]), maxValue)
	}
	s := t.Lookup(idx...)

	// integer confidence and the accept / reject decision
	sum, named := frontend.Variable(0), frontend.Variable(0)
	for i := range s {
		sum = api.Add(sum, s[i])
		if isNamed(i) {
			named = api.Add(named, s[i])
		}
	}
	sc := api.Add(api.Mul(wSum, sum), api.Mul(wNamed, named))
	bits := api.ToBinary(api.Add(sc, offset), 27)
	api.AssertIsEqual(y, bits[26]) // set exactly when score >= thresholdScore
}

var publicRef bool // set by -public-ref

func newCircuit() frontend.Circuit {
	if publicRef {
		return &CircuitPublicRef{}
	}
	return &Circuit{}
}

// ---------- prover helpers ----------

func commit(v vec, r *big.Int) *big.Int {
	h := nativeposeidon2.NewMerkleDamgardHasher()
	write := func(x *big.Int) {
		var e fr.Element
		e.SetBigInt(x)
		b := e.Bytes()
		_, err := h.Write(b[:])
		check(err)
	}
	packed := new(big.Int)
	for i, x := range v {
		packed.Add(packed, new(big.Int).Lsh(big.NewInt(int64(x)), uint(bitWidth*i)))
	}
	write(packed)
	write(r)
	return new(big.Int).SetBytes(h.Sum(nil))
}

func randomness() *big.Int {
	r, err := rand.Int(rand.Reader, ecc.BLS12_377.ScalarField())
	check(err)
	return r
}

type attempt struct {
	p, ref         vec
	rp, rr, cp, cr *big.Int
	y              int
}

func newAttempt(p, ref vec, y int) attempt {
	rp, rr := randomness(), randomness()
	return attempt{p, ref, rp, rr, commit(p, rp), commit(ref, rr), y}
}

func (a attempt) assignment() frontend.Circuit {
	if publicRef {
		c := &CircuitPublicRef{CP: a.cp, Y: a.y, RP: a.rp}
		for i := 0; i < nConcepts; i++ {
			c.P[i], c.Ref[i] = a.p[i], a.ref[i]
		}
		return c
	}
	c := &Circuit{CP: a.cp, CR: a.cr, Y: a.y, RP: a.rp, RR: a.rr}
	for i := 0; i < nConcepts; i++ {
		c.P[i], c.Ref[i] = a.p[i], a.ref[i]
	}
	return c
}

func (a attempt) witness() witness.Witness {
	w, err := frontend.NewWitness(a.assignment(), ecc.BLS12_377.ScalarField())
	check(err)
	return w
}

func readCSV(path string) [][]string {
	f, err := os.Open(path)
	check(err)
	defer f.Close()
	rows, err := csv.NewReader(f).ReadAll()
	check(err)
	return rows
}

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}

type counter struct{ n int64 }

func (c *counter) Write(p []byte) (int, error) { c.n += int64(len(p)); return len(p), nil }

func sizeOf(w io.WriterTo) int64 {
	c := &counter{}
	_, err := w.WriteTo(c)
	check(err)
	return c.n
}

// ---------- main ----------

func main() {
	model := flag.String("model", "AE", "AE, VAE or TAE (folder under data/)")
	nProve := flag.Int("n", 30, "number of pairs to prove and verify")
	nCheck := flag.Int("check", 300, "number of pairs to check against the circuit (half closest to the threshold)")
	threads := flag.Int("threads", 1, "CPU threads used for the timed steps")
	flag.BoolVar(&publicRef, "public-ref", false, "reference is public; only the probe is private")
	flag.Parse()
	logger.Disable()

	// ----- data -----
	dir := filepath.Join("data", *model)
	rows := readCSV(filepath.Join(dir, "concepts.csv"))[1:]
	n := len(rows)
	users := make([]string, n)
	vecs := make([]vec, n)
	for i, row := range rows {
		users[i] = row[0]
		for k := 0; k < nConcepts; k++ {
			v, err := strconv.ParseFloat(row[1+k], 64)
			check(err)
			vecs[i][k] = min(maxValue, max(0, int(math.Round(v*maxValue))))
		}
	}
	conf := readCSV(filepath.Join(dir, "conf.csv"))

	// ----- does the integer version reach Python's decision on every pair? -----
	type pair struct{ i, j int }
	var pairs []pair
	mismatch, accepted, pyAccepted := 0, 0, 0
	maxDiff := 0.0
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			if i == j {
				continue
			}
			pc, err := strconv.ParseFloat(conf[i][j], 64)
			check(err)
			sc := score(vecs[i], vecs[j])
			y, py := sc >= thresholdScore, pc >= threshold
			if y != py {
				mismatch++
			}
			if y {
				accepted++
			}
			if py {
				pyAccepted++
			}
			maxDiff = max(maxDiff, math.Abs(float64(sc)/(640*scale)-pc))
			pairs = append(pairs, pair{i, j})
		}
	}
	fmt.Printf("model=%s recordings=%d ordered pairs=%d\n", *model, n, len(pairs))
	fmt.Printf("integer decision differs from Python on %d/%d pairs (accepted: integer %d, Python %d), max |confidence difference| = %.2e\n",
		mismatch, len(pairs), accepted, pyAccepted, maxDiff)

	// ----- circuit -----
	runtime.GOMAXPROCS(*threads)
	start := time.Now()
	ccs, err := frontend.Compile(ecc.BLS12_377.ScalarField(), r1cs.NewBuilder, newCircuit())
	check(err)
	fmt.Printf("constraints=%d compile=%.2fs\n", ccs.GetNbConstraints(), time.Since(start).Seconds())

	decide := func(pr pair) int {
		if score(vecs[pr.i], vecs[pr.j]) >= thresholdScore {
			return 1
		}
		return 0
	}

	// pairs for checking: half closest to the threshold, half random
	byDistance := append([]pair(nil), pairs...)
	dist := func(pr pair) int {
		d := score(vecs[pr.i], vecs[pr.j]) - thresholdScore
		if d < 0 {
			d = -d
		}
		return d
	}
	sort.Slice(byDistance, func(a, b int) bool { return dist(byDistance[a]) < dist(byDistance[b]) })
	rng := mrand.New(mrand.NewSource(1))
	rng.Shuffle(len(pairs), func(a, b int) { pairs[a], pairs[b] = pairs[b], pairs[a] })
	checkSet := append(append([]pair(nil), byDistance[:*nCheck/2]...), pairs[:*nCheck-*nCheck/2]...)

	// ----- setup, prove, verify -----
	runtime.GOMAXPROCS(*threads)
	start = time.Now()
	pk, vk, err := groth16.Setup(ccs)
	check(err)
	setupTime := time.Since(start)
	pkBytes, vkBytes := sizeOf(pk), sizeOf(vk)
	fmt.Printf("setup=%.2fs proving key=%.2f MB verifying key=%d bytes\n", setupTime.Seconds(), float64(pkBytes)/1e6, vkBytes)

	if *nProve > len(pairs) {
		*nProve = len(pairs)
	}
	// alternate accepted and rejected pairs so both decisions are timed
	var acc, rej []pair
	for _, pr := range pairs {
		if decide(pr) == 1 {
			acc = append(acc, pr)
		} else {
			rej = append(rej, pr)
		}
	}
	var chosen []pair
	for i := 0; len(chosen) < *nProve; i++ {
		if i%2 == 0 && i/2 < len(acc) {
			chosen = append(chosen, acc[i/2])
		} else if i/2 < len(rej) {
			chosen = append(chosen, rej[i/2])
		}
	}

	var proveTotal, verifyTotal time.Duration
	proveMin, verifyMin := time.Duration(math.MaxInt64), time.Duration(math.MaxInt64)
	var proveMax, verifyMax time.Duration
	var proofBytes int64
	for i, pr := range chosen {
		a := newAttempt(vecs[pr.i], vecs[pr.j], decide(pr))

		start = time.Now()
		w := a.witness()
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
		proofBytes = sizeOf(proof)

		if i == 0 {
			rejects(ccs, pk, vk, proof, a)
		}
	}
	fmt.Printf("proved and verified %d pairs (threads=%d)\n", len(chosen), *threads)
	fmt.Printf("mean prove=%.4fs mean verify=%.5fs proof=%d bytes\n",
		proveTotal.Seconds()/float64(len(chosen)), verifyTotal.Seconds()/float64(len(chosen)), proofBytes)
	// ----- does the circuit follow the integer decision? (not timed; uses the real prover,
	// because the lookup gadget needs a commitment that the solver alone cannot compute) -----
	runtime.GOMAXPROCS(runtime.NumCPU())
	okProved, okRejected := 0, 0
	for _, pr := range checkSet {
		y := decide(pr)
		a := newAttempt(vecs[pr.i], vecs[pr.j], y)
		w := a.witness()
		if proof, err := groth16.Prove(ccs, pk, w); err == nil {
			public, err := w.Public()
			check(err)
			if groth16.Verify(proof, vk, public) == nil {
				okProved++
			}
		}
		a.y = 1 - y
		if _, err := groth16.Prove(ccs, pk, a.witness()); err != nil {
			okRejected++
		}
	}
	fmt.Printf("circuit proves the integer decision on %d/%d pairs and refuses the opposite on %d/%d\n",
		okProved, len(checkSet), okRejected, len(checkSet))
	if okProved != len(checkSet) || okRejected != len(checkSet) {
		log.Fatal("circuit and integer decision disagree")
	}

	fmt.Printf("RESULT public_ref=%t model=%s constraints=%d setup_s=%.3f prove_mean_s=%.4f prove_min_s=%.4f prove_max_s=%.4f "+
		"verify_mean_ms=%.3f verify_min_ms=%.3f verify_max_ms=%.3f proof_bytes=%d pk_mb=%.2f vk_bytes=%d proofs=%d threads=%d mismatches=%d pairs=%d\n",
		publicRef, *model, ccs.GetNbConstraints(), setupTime.Seconds(),
		proveTotal.Seconds()/float64(len(chosen)), proveMin.Seconds(), proveMax.Seconds(),
		1000*verifyTotal.Seconds()/float64(len(chosen)), 1000*verifyMin.Seconds(), 1000*verifyMax.Seconds(),
		proofBytes, float64(pkBytes)/1e6, vkBytes, len(chosen), *threads, mismatch, len(pairs))
}

// rejects runs the cheating cases; each one must fail.
func rejects(ccs constraint.ConstraintSystem, pk groth16.ProvingKey, vk groth16.VerifyingKey, proof groth16.Proof, a attempt) {
	mustFail := func(name string, err error) {
		if err == nil {
			log.Fatalf("SOUNDNESS FAILURE: %s was accepted", name)
		}
		fmt.Printf("  rejected: %s\n", name)
	}
	flipped := a
	flipped.y = 1 - a.y
	changed := a
	changed.p[0] ^= 1 // different probe, same commitment
	other := a
	other.cp = new(big.Int).Add(a.cp, big.NewInt(1))
	otherRef := a
	if publicRef {
		otherRef.ref[0] ^= 1 // a different public reference
	} else {
		otherRef.cr = new(big.Int).Add(a.cr, big.NewInt(1))
	}

	cannotProve := func(x attempt) error {
		_, err := groth16.Prove(ccs, pk, x.witness())
		return err
	}
	mustFail("proving the opposite decision", cannotProve(flipped))
	mustFail("proving with a probe that differs from the committed one", cannotProve(changed))
	pub := func(x attempt) witness.Witness {
		p, err := x.witness().Public()
		check(err)
		return p
	}
	mustFail("verifying the proof with the decision flipped", groth16.Verify(proof, vk, pub(flipped)))
	mustFail("verifying the proof with another probe commitment", groth16.Verify(proof, vk, pub(other)))
	mustFail("verifying the proof with another reference commitment", groth16.Verify(proof, vk, pub(otherRef)))
}
