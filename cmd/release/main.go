// Maintainer-only tooling. Keep private keys outside the repository.
package main

import (
	"archive/zip"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

type asset struct {
	SHA256 string `json:"sha256"`
	Size   int64  `json:"size"`
}

func must(e error) {
	if e != nil {
		fmt.Fprintln(os.Stderr, e)
		os.Exit(1)
	}
}
func add(z *zip.Writer, name, p string) {
	f, e := os.Open(p)
	must(e)
	defer f.Close()
	i, e := f.Stat()
	must(e)
	if !i.Mode().IsRegular() {
		must(fmt.Errorf("not regular: %s", p))
	}
	h := &zip.FileHeader{Name: name, Method: zip.Deflate}
	h.SetMode(0644)
	if name == "nex" {
		h.SetMode(0755)
	}
	w, e := z.CreateHeader(h)
	must(e)
	_, e = io.Copy(w, f)
	must(e)
}
func main() {
	a := os.Args[1:]
	if len(a) == 2 && a[0] == "keygen" {
		pub, priv, e := ed25519.GenerateKey(rand.Reader)
		must(e)
		f, e := os.OpenFile(a[1], os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
		must(e)
		_, e = f.WriteString(hex.EncodeToString(priv.Seed()) + "\n")
		must(e)
		must(f.Close())
		fmt.Println(hex.EncodeToString(pub))
		return
	}
	if len(a) != 4 || a[0] != "package" || !regexp.MustCompile(`^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$`).MatchString(a[1]) {
		must(fmt.Errorf("usage: go run ./cmd/release keygen PRIVATE_KEY_PATH | package VERSION PRIVATE_KEY_PATH OUTPUT_DIR"))
	}
	b, e := os.ReadFile(a[2])
	must(e)
	seed, e := hex.DecodeString(strings.TrimSpace(string(b)))
	must(e)
	if len(seed) != 32 {
		must(fmt.Errorf("invalid key seed"))
	}
	priv := ed25519.NewKeyFromSeed(seed)
	must(os.MkdirAll(a[3], 0755))
	assets := map[string]asset{}
	for _, platform := range []string{"darwin-arm64", "linux-amd64"} {
		name := "nex-" + platform + ".zip"
		p := filepath.Join(a[3], name)
		f, e := os.Create(p)
		must(e)
		z := zip.NewWriter(f)
		add(z, "nex", filepath.Join("bin", "nex-"+platform))
		for _, dir := range []string{"lib", "core", "examples", "tests"} {
			must(filepath.WalkDir(dir, func(p string, d os.DirEntry, e error) error {
				if e != nil {
					return e
				}
				if !d.IsDir() {
					add(z, filepath.ToSlash(p), p)
				}
				return nil
			}))
		}
		must(z.Close())
		must(f.Close())
		b, e = os.ReadFile(p)
		must(e)
		h := sha256.Sum256(b)
		assets[name] = asset{hex.EncodeToString(h[:]), int64(len(b))}
	}
	m, e := json.MarshalIndent(struct {
		Version string           `json:"version"`
		Assets  map[string]asset `json:"assets"`
	}{a[1], assets}, "", "  ")
	must(e)
	must(os.WriteFile(filepath.Join(a[3], "manifest.json"), m, 0644))
	must(os.WriteFile(filepath.Join(a[3], "manifest.sig"), []byte(hex.EncodeToString(ed25519.Sign(priv, m))+"\n"), 0644))
	fmt.Println("Signed release assets created; public key:", hex.EncodeToString(priv.Public().(ed25519.PublicKey)))
}
