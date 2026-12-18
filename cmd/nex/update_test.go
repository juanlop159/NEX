//go:build !nexoffline

package main

import (
	"archive/zip"
	"bytes"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func fixtureZip(t *testing.T, files map[string]string) []byte {
	t.Helper()
	var b bytes.Buffer
	z := zip.NewWriter(&b)
	for n, s := range files {
		w, e := z.Create(n)
		if e != nil {
			t.Fatal(e)
		}
		if _, e = w.Write([]byte(s)); e != nil {
			t.Fatal(e)
		}
	}
	if e := z.Close(); e != nil {
		t.Fatal(e)
	}
	return b.Bytes()
}
func fixture(t *testing.T, b []byte) (releaseManifest, updateConfig, fetchFunc) {
	t.Helper()
	pub, priv, e := ed25519.GenerateKey(rand.Reader)
	if e != nil {
		t.Fatal(e)
	}
	h := sha256.Sum256(b)
	m := releaseManifest{Version: "0.0.99", Assets: map[string]releaseAsset{platformAsset(): {SHA256: hex.EncodeToString(h[:]), Size: int64(len(b))}}}
	j, _ := json.Marshal(m)
	sig := []byte(hex.EncodeToString(ed25519.Sign(priv, j)))
	c := updateConfig{Base: "https://example.invalid", Key: hex.EncodeToString(pub), Auto: true}
	f := func(url string, _ int64) ([]byte, error) {
		switch {
		case strings.HasSuffix(url, "manifest.json"):
			return j, nil
		case strings.HasSuffix(url, "manifest.sig"):
			return sig, nil
		case strings.HasSuffix(url, platformAsset()):
			return b, nil
		}
		return nil, fmt.Errorf("unexpected URL")
	}
	return m, c, f
}
func TestSignedManifest(t *testing.T) {
	b := []byte("test archive")
	m, c, f := fixture(t, b)
	got, e := readManifest(c, f)
	if e != nil || got.Version != m.Version {
		t.Fatal(got, e)
	}
	bad := func(u string, n int64) ([]byte, error) {
		x, e := f(u, n)
		if strings.HasSuffix(u, "manifest.json") {
			x = append(append([]byte{}, x...), ' ')
		}
		return x, e
	}
	if _, e = readManifest(c, bad); e == nil {
		t.Fatal("accepted tampered manifest")
	}
	if verifyAsset(m.Assets[platformAsset()], []byte("bad")) == nil {
		t.Fatal("accepted tampered asset")
	}
	if !newer("0.0.13", "0.0.9") || newer("0.0.9", "0.0.13") || newer("01.0.0", "0.0.9") {
		t.Fatal("bad version ordering")
	}
}
func TestArchiveTraversal(t *testing.T) {
	for _, name := range []string{"../escape", "lib/../../escape", "/absolute", "lib/../nex", "lib\\escape"} {
		b := fixtureZip(t, map[string]string{name: "bad"})
		if e := unpackRelease(b, t.TempDir()); e == nil {
			t.Fatalf("accepted %q", name)
		}
	}
}
func TestInstallAndRollback(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("shell fixture is intentionally unsigned; macOS tested with real binary in CI")
	}
	home := t.TempDir()
	t.Setenv("HOME", home)
	bin := filepath.Join(home, ".local/bin/nex")
	original := "#!/bin/sh\necho 'NEX " + version + " bytecode NEXBC1'\n"
	if e := atomicFile(bin, []byte(original), 0755); e != nil {
		t.Fatal(e)
	}
	userFile := filepath.Join(home, "my-program.nex")
	os.WriteFile(userFile, []byte("user code"), 0600)
	files := map[string]string{"nex": "#!/bin/sh\nif [ \"$1\" = version ]; then echo 'NEX 0.0.99 bytecode NEXBC1'; else echo 'PASS checked i64'; fi\n", "core/main.nex": "core", "lib/graphics.nex": "lib", "tests/i64.nex": "test"}
	b := fixtureZip(t, files)
	m, c, f := fixture(t, b)
	if e := saveConfig(home, c); e != nil {
		t.Fatal(e)
	}
	if e := doUpdate(home, c, true, f); e != nil {
		t.Fatal(e)
	}
	if got, _ := os.ReadFile(bin); string(got) != original {
		t.Fatal("check mutated executable")
	}
	if e := doUpdate(home, c, false, f); e != nil {
		t.Fatal(e)
	}
	if got, _ := os.ReadFile(bin); string(got) != files["nex"] {
		t.Fatal("install mismatch")
	}
	if got, _ := os.ReadFile(filepath.Join(home, ".local/share/nex/0.0.99/lib/graphics.nex")); string(got) != "lib" {
		t.Fatal("libraries missing")
	}
	// The original process must refuse to update again once its installed
	// executable has changed, even if its own version constant is old.
	if e := installRelease(home, m, b); e == nil || !strings.Contains(e.Error(), "installed executable differs") {
		t.Fatal("stale process was not rejected", e)
	}
	if e := rollbackCLI(); e != nil {
		t.Fatal(e)
	}
	if got, _ := os.ReadFile(bin); string(got) != original {
		t.Fatal("rollback mismatch")
	}
	if got, _ := loadConfig(home); got.Auto {
		t.Fatal("rollback did not disable auto")
	}
	if got, _ := os.ReadFile(userFile); string(got) != "user code" {
		t.Fatal("user file mutated")
	}
	if e := installRelease(home, m, b); e != nil {
		t.Fatal("reinstall same verified data after rollback", e)
	}
	files["nex"] = "#!/bin/sh\nexit 9\n"
	b = fixtureZip(t, files)
	m, _, _ = fixture(t, b)
	before, _ := os.ReadFile(bin)
	if e := installRelease(home, m, b); e == nil {
		t.Fatal("accepted failing candidate")
	}
	after, _ := os.ReadFile(bin)
	if !bytes.Equal(before, after) {
		t.Fatal("failed update changed installed binary")
	}
}
