//go:build !nexoffline

package main

import (
	"archive/zip"
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const maxAsset = 64 << 20
const maxExpanded = 128 << 20

type releaseAsset struct {
	SHA256 string `json:"sha256"`
	Size   int64  `json:"size"`
}
type releaseManifest struct {
	Version string                  `json:"version"`
	Assets  map[string]releaseAsset `json:"assets"`
}
type updateConfig struct {
	Base string `json:"base"`
	Key  string `json:"public_key"`
	Auto bool   `json:"auto"`
	Last int64  `json:"last_check"`
}
type fetchFunc func(string, int64) ([]byte, error)

func platformAsset() string { return "nex-" + runtime.GOOS + "-" + runtime.GOARCH + ".zip" }
func releaseVersion(s string) ([3]int, error) {
	var v [3]int
	p := strings.Split(s, ".")
	if len(p) != 3 {
		return v, fmt.Errorf("invalid version")
	}
	for i, x := range p {
		n, e := strconv.Atoi(x)
		if e != nil || n < 0 || n > 1000000 || strconv.Itoa(n) != x {
			return v, fmt.Errorf("invalid version")
		}
		v[i] = n
	}
	return v, nil
}
func newer(a, b string) bool {
	x, e := releaseVersion(a)
	y, f := releaseVersion(b)
	if e != nil || f != nil {
		return false
	}
	for i := range x {
		if x[i] != y[i] {
			return x[i] > y[i]
		}
	}
	return false
}
func configPath(home string) string { return filepath.Join(home, ".local/share/nex/update.json") }
func validBase(s string) bool {
	u, e := url.Parse(s)
	return e == nil && u.Scheme == "https" && u.Host != "" && u.User == nil && u.RawQuery == "" && u.Fragment == ""
}
func atomicFile(p string, b []byte, mode os.FileMode) error {
	if e := os.MkdirAll(filepath.Dir(p), 0700); e != nil {
		return e
	}
	f, e := os.CreateTemp(filepath.Dir(p), ".nex-write-")
	if e != nil {
		return e
	}
	defer os.Remove(f.Name())
	defer f.Close()
	if e = f.Chmod(mode); e != nil {
		return e
	}
	if _, e = f.Write(b); e != nil {
		return e
	}
	if e = f.Sync(); e != nil {
		return e
	}
	if e = f.Close(); e != nil {
		return e
	}
	return os.Rename(f.Name(), p)
}
func loadConfig(home string) (updateConfig, error) {
	var c updateConfig
	b, e := os.ReadFile(configPath(home))
	if e != nil {
		return c, e
	}
	e = json.Unmarshal(b, &c)
	return c, e
}
func saveConfig(home string, c updateConfig) error {
	b, e := json.MarshalIndent(c, "", "  ")
	if e != nil {
		return e
	}
	return atomicFile(configPath(home), b, 0600)
}
func lockUpdate(home string) (func(), error) {
	p := filepath.Join(home, ".local/share/nex/update.lock")
	if e := os.MkdirAll(filepath.Dir(p), 0700); e != nil {
		return nil, e
	}
	f, e := os.OpenFile(p, os.O_CREATE|os.O_RDWR, 0600)
	if e != nil {
		return nil, e
	}
	if e = syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); e != nil {
		f.Close()
		return nil, fmt.Errorf("another NEX update is active")
	}
	return func() { syscall.Flock(int(f.Fd()), syscall.LOCK_UN); f.Close() }, nil
}
func fetchHTTPS(s string, max int64) ([]byte, error) {
	if !validBase(s) {
		return nil, fmt.Errorf("HTTPS required")
	}
	timeout := 8 * time.Second
	if max > 1<<20 {
		timeout = 120 * time.Second
	}
	c := http.Client{Timeout: timeout, CheckRedirect: func(r *http.Request, via []*http.Request) error {
		if r.URL.Scheme != "https" || r.URL.User != nil || len(via) > 8 {
			return fmt.Errorf("unsafe redirect")
		}
		return nil
	}}
	r, e := c.Get(s)
	if e != nil {
		return nil, e
	}
	defer r.Body.Close()
	if r.StatusCode != 200 {
		return nil, fmt.Errorf("HTTP %d", r.StatusCode)
	}
	b, e := io.ReadAll(io.LimitReader(r.Body, max+1))
	if e != nil {
		return nil, e
	}
	if int64(len(b)) > max {
		return nil, fmt.Errorf("download exceeds limit")
	}
	return b, nil
}
func readManifest(c updateConfig, fetch fetchFunc) (releaseManifest, error) {
	var m releaseManifest
	key, e := hex.DecodeString(c.Key)
	if e != nil || len(key) != ed25519.PublicKeySize || !validBase(c.Base) {
		return m, fmt.Errorf("invalid trusted update configuration")
	}
	base := strings.TrimRight(c.Base, "/")
	b, e := fetch(base+"/manifest.json", 1<<20)
	if e != nil {
		return m, e
	}
	sig, e := fetch(base+"/manifest.sig", 1024)
	if e != nil {
		return m, e
	}
	s, e := hex.DecodeString(strings.TrimSpace(string(sig)))
	if e != nil || !ed25519.Verify(key, b, s) {
		return m, fmt.Errorf("release signature invalid")
	}
	if e = json.Unmarshal(b, &m); e != nil {
		return m, e
	}
	if _, e = releaseVersion(m.Version); e != nil {
		return m, e
	}
	a, ok := m.Assets[platformAsset()]
	h, e := hex.DecodeString(a.SHA256)
	if !ok || e != nil || len(h) != 32 || a.Size <= 0 || a.Size > maxAsset {
		return m, fmt.Errorf("invalid platform asset")
	}
	return m, nil
}
func verifyAsset(a releaseAsset, b []byte) error {
	h := sha256.Sum256(b)
	if int64(len(b)) != a.Size || hex.EncodeToString(h[:]) != a.SHA256 {
		return fmt.Errorf("asset digest/size mismatch")
	}
	return nil
}
func unpackRelease(b []byte, dir string) error {
	z, e := zip.NewReader(bytes.NewReader(b), int64(len(b)))
	if e != nil {
		return e
	}
	seen := map[string]bool{}
	var total uint64
	for _, f := range z.File {
		n := f.Name
		clean := path.Clean(n)
		if n != clean || clean == "." || strings.HasPrefix(clean, "../") || path.IsAbs(clean) || strings.Contains(n, "\\") || seen[n] || !f.Mode().IsRegular() {
			return fmt.Errorf("unsafe archive entry: %q", n)
		}
		seen[n] = true
		if n != "nex" && !strings.HasPrefix(n, "lib/") && !strings.HasPrefix(n, "core/") && !strings.HasPrefix(n, "examples/") && !strings.HasPrefix(n, "tests/") {
			return fmt.Errorf("unexpected archive entry %q", n)
		}
		if f.UncompressedSize64 > maxExpanded || total > maxExpanded-f.UncompressedSize64 {
			return fmt.Errorf("expanded archive too large")
		}
		total += f.UncompressedSize64
		r, e := f.Open()
		if e != nil {
			return e
		}
		data, e := io.ReadAll(io.LimitReader(r, int64(f.UncompressedSize64)+1))
		ce := r.Close()
		if e != nil {
			return e
		}
		if ce != nil {
			return ce
		}
		if uint64(len(data)) != f.UncompressedSize64 {
			return fmt.Errorf("invalid expanded size")
		}
		mode := os.FileMode(0644)
		if n == "nex" {
			mode = 0755
		}
		if e = atomicFile(filepath.Join(dir, filepath.FromSlash(n)), data, mode); e != nil {
			return e
		}
	}
	for _, n := range []string{"nex", "core/main.nex", "lib/graphics.nex", "tests/i64.nex"} {
		if !seen[n] {
			return fmt.Errorf("missing release entry %s", n)
		}
	}
	return nil
}
func candidateCommand(bin string, args ...string) ([]byte, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, bin, args...)
	cmd.Env = append(os.Environ(), "NEX_NO_UPDATE=1")
	return cmd.CombinedOutput()
}
func checkBinary(bin, v string) error {
	if runtime.GOOS == "darwin" {
		if b, e := exec.Command("/usr/bin/codesign", "--verify", "--strict", bin).CombinedOutput(); e != nil {
			return fmt.Errorf("macOS signature: %s: %w", b, e)
		}
	}
	b, e := candidateCommand(bin, "version")
	if e != nil || !strings.HasPrefix(string(b), "NEX "+v+" ") {
		return fmt.Errorf("candidate version check: %s %v", b, e)
	}
	return nil
}
func installRelease(home string, m releaseManifest, b []byte) error {
	a := m.Assets[platformAsset()]
	if e := verifyAsset(a, b); e != nil {
		return e
	}
	if !newer(m.Version, version) {
		return fmt.Errorf("not a newer release")
	}
	data := filepath.Join(home, ".local/share/nex")
	if e := os.MkdirAll(data, 0700); e != nil {
		return e
	}
	dir, e := os.MkdirTemp(data, ".stage-")
	if e != nil {
		return e
	}
	defer os.RemoveAll(dir)
	if e = unpackRelease(b, dir); e != nil {
		return e
	}
	candidate := filepath.Join(dir, "nex")
	if e = checkBinary(candidate, m.Version); e != nil {
		return e
	}
	if out, e := candidateCommand(candidate, "run", filepath.Join(dir, "tests/i64.nex")); e != nil || !strings.Contains(string(out), "PASS checked i64") {
		return fmt.Errorf("candidate smoke test: %s %v", out, e)
	}
	bin := filepath.Join(home, ".local/bin/nex")
	// A process started before an update may still be running an older
	// executable. Check the installed version under the updater lock; never
	// let that process overwrite a more recent installation.
	if out, err := candidateCommand(bin, "version"); err != nil || !strings.HasPrefix(string(out), "NEX "+version+" ") {
		return fmt.Errorf("installed executable differs from running NEX; restart the installed command before updating: %s %v", out, err)
	}
	old, e := os.ReadFile(bin)
	if e != nil {
		return fmt.Errorf("install NEX first: %w", e)
	}
	fresh, e := os.ReadFile(candidate)
	if e != nil {
		return e
	}
	if e = os.Remove(candidate); e != nil {
		return e
	}
	target := filepath.Join(data, m.Version)
	if _, e = os.Stat(target); e == nil {
		if e = compareTrees(dir, target); e != nil {
			return fmt.Errorf("existing version data differs: %w", e)
		}
	} else if os.IsNotExist(e) {
		if e = os.Rename(dir, target); e != nil {
			return e
		}
	} else {
		return e
	}
	if e = atomicFile(bin+".previous", old, 0755); e != nil {
		return e
	}
	return atomicFile(bin, fresh, 0755)
}
func compareTrees(a, b string) error {
	count := 0
	err := filepath.WalkDir(a, func(p string, d os.DirEntry, e error) error {
		if e != nil {
			return e
		}
		if d.IsDir() {
			return nil
		}
		r, e := filepath.Rel(a, p)
		if e != nil {
			return e
		}
		x, e := os.ReadFile(p)
		if e != nil {
			return e
		}
		y, e := os.ReadFile(filepath.Join(b, r))
		if e != nil || !bytes.Equal(x, y) {
			return fmt.Errorf("different %s", r)
		}
		count++
		return nil
	})
	if err != nil {
		return err
	}
	return filepath.WalkDir(b, func(p string, d os.DirEntry, e error) error {
		if e != nil {
			return e
		}
		if !d.IsDir() {
			count--
			if count < 0 {
				return fmt.Errorf("extra data")
			}
		}
		if p == b {
			return nil
		}
		r, _ := filepath.Rel(b, p)
		if _, e = os.Stat(filepath.Join(a, r)); e != nil {
			return e
		}
		return nil
	})
}
func doUpdate(home string, c updateConfig, check bool, fetch fetchFunc) error {
	m, e := readManifest(c, fetch)
	if e != nil {
		return e
	}
	if !newer(m.Version, version) {
		fmt.Fprintln(os.Stderr, "NEX is up to date:", version)
		return nil
	}
	fmt.Fprintln(os.Stderr, "NEX update available:", m.Version)
	if check {
		return nil
	}
	a := m.Assets[platformAsset()]
	b, e := fetch(strings.TrimRight(c.Base, "/")+"/"+platformAsset(), a.Size)
	if e != nil {
		return e
	}
	if e = installRelease(home, m, b); e != nil {
		return e
	}
	fmt.Fprintln(os.Stderr, "Installed", m.Version, "; next invocation uses the new executable")
	return nil
}
func updateCLI(a []string) error {
	home, e := os.UserHomeDir()
	if e != nil {
		return e
	}
	unlock, e := lockUpdate(home)
	if e != nil {
		return e
	}
	defer unlock()
	if len(a) == 3 && a[0] == "configure" {
		key, e := hex.DecodeString(a[2])
		if e != nil || len(key) != 32 || !validBase(a[1]) {
			return fmt.Errorf("expected HTTPS release base and hex Ed25519 public key")
		}
		return saveConfig(home, updateConfig{Base: a[1], Key: a[2], Auto: true})
	}
	c, e := loadConfig(home)
	if e != nil {
		return fmt.Errorf("configure signed release source first: nex update configure HTTPS_BASE PUBLIC_KEY_HEX")
	}
	if len(a) == 1 && (a[0] == "--auto" || a[0] == "--manual") {
		c.Auto = a[0] == "--auto"
		c.Last = 0
		return saveConfig(home, c)
	}
	if len(a) > 1 || (len(a) == 1 && a[0] != "--check") {
		return fmt.Errorf("usage: nex update [--check|--auto|--manual|configure BASE KEY]")
	}
	return doUpdate(home, c, len(a) == 1, fetchHTTPS)
}
func rollbackCLI() error {
	home, e := os.UserHomeDir()
	if e != nil {
		return e
	}
	unlock, e := lockUpdate(home)
	if e != nil {
		return e
	}
	defer unlock()
	bin := filepath.Join(home, ".local/bin/nex")
	b, e := os.ReadFile(bin + ".previous")
	if e != nil {
		return e
	}
	c, e := loadConfig(home)
	if e == nil {
		c.Auto = false
		if e = saveConfig(home, c); e != nil {
			return e
		}
	} else if !os.IsNotExist(e) {
		return e
	}
	if e = atomicFile(bin, b, 0755); e != nil {
		return e
	}
	fmt.Println("Previous executable restored; automatic updates disabled")
	return nil
}
func autoUpdate() {
	if os.Getenv("NEX_NO_UPDATE") == "1" {
		return
	}
	home, e := os.UserHomeDir()
	if e != nil {
		return
	}
	exe, e := os.Executable()
	if e != nil || exe != filepath.Join(home, ".local/bin/nex") {
		return
	}
	c, e := loadConfig(home)
	if e != nil || !c.Auto || time.Now().Unix()-c.Last < 86400 {
		return
	}
	unlock, e := lockUpdate(home)
	if e != nil {
		return
	}
	defer unlock()
	c, e = loadConfig(home)
	if e != nil || !c.Auto || time.Now().Unix()-c.Last < 86400 {
		return
	}
	c.Last = time.Now().Unix()
	if e = saveConfig(home, c); e != nil {
		return
	}
	if e = doUpdate(home, c, false, fetchHTTPS); e != nil {
		fmt.Fprintln(os.Stderr, "NEX update skipped:", e)
	}
}
