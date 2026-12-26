package main

import (
	"bytes"
	"crypto/tls"
	"crypto/x509"
	"encoding/base64"
	"io"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"net/url"
	"strings"
	"testing"
)

func TestPublicIP(t *testing.T) {
	for _, s := range []string{"127.0.0.1", "10.1.2.3", "172.16.0.1", "192.168.1.1", "169.254.169.254",
		"100.64.0.1", "0.0.0.0", "224.0.0.1", "255.255.255.255", "::1", "::", "fe80::1", "fd00::1",
		"::ffff:127.0.0.1", "::ffff:169.254.169.254", "64:ff9b::a9fe:a9fe", "2002:7f00:1::"} {
		if publicIP(netip.MustParseAddr(s)) {
			t.Errorf("%s treated as public", s)
		}
	}
	for _, s := range []string{"8.8.8.8", "2606:4700::1111"} {
		if !publicIP(netip.MustParseAddr(s)) {
			t.Errorf("%s treated as private", s)
		}
	}
}

func TestMatch(t *testing.T) {
	routes := []Route{{Host: "reg.test", Methods: []string{"GET"}, PathPrefix: "/npm/"}}
	for raw, want := range map[string]bool{
		"http://reg.test/npm/x":            true,
		"http://reg.test/npm/@a%2fb":       true,
		"http://reg.test/admin":            false,
		"http://reg.test/npm/../admin":     false,
		"http://reg.test/npm/%2e%2e/admin": false,
		"http://reg.test/npm/..%2fadmin":   false,
		"http://reg.test/npm/%252e%252e/a": false,
		"http://reg.test/npm/..%5cadmin":   false,
		"http://reg.test/npm//x":           false,
		"http://reg.test/npm/x?q=1":        false,
		"http://reg.test:8080/npm/x":       false,
		"http://reg.test@evil.test/npm/x":  false,
		"http://reg.test.evil.test/npm/x":  false,
		"http://reg.test./npm/x":           false,
		"https://reg.test/npm/x":           false,
		"ftp://reg.test/npm/x":             false,
	} {
		u, err := url.Parse(raw)
		if err != nil {
			t.Fatal(err)
		}
		if _, d := match(routes, "GET", u); (d == nil) != want {
			t.Errorf("%s: allowed=%v want %v", raw, d == nil, want)
		}
	}
	u, _ := url.Parse("http://reg.test/npm/x")
	if _, d := match(routes, "DELETE", u); d == nil {
		t.Error("method not checked")
	}
}

// The guest speaks plain HTTP and the upstream leg is verified TLS carrying the credential.
func TestTLSUpstreamAndInjection(t *testing.T) {
	var got http.Header
	up := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = r.Header.Clone()
		io.WriteString(w, "hello")
	}))
	defer up.Close()
	s := Session{ID: "s", Token: "tok", Routes: []Route{{Host: "example.com", Methods: []string{"GET"},
		PathPrefix: "/", Scheme: "https", InjectHeader: "Authorization", InjectPrefix: "Bearer ", Credential: "CANARY"}}}
	p := newProxy(Config{Sessions: []Session{s},
		StaticDNS: map[string][][]string{"example.com": {{"203.0.113.1"}}},
		DialMap:   map[string]string{"203.0.113.1:443": strings.TrimPrefix(up.URL, "https://")}}, io.Discard)
	do := func() *httptest.ResponseRecorder {
		r := httptest.NewRequest("GET", "http://example.com/x", nil)
		r.Header.Set("Proxy-Authorization", "Basic "+base64.StdEncoding.EncodeToString([]byte("sandbox:tok")))
		r.Header.Set("Authorization", "Bearer guest-supplied")
		r.Header.Set("X-Smuggle", "data")
		w := httptest.NewRecorder()
		p.serve(&s, w, r)
		return w
	}
	if w := do(); w.Code != 502 {
		t.Fatalf("untrusted certificate accepted: %d", w.Code)
	}
	pool := x509.NewCertPool()
	pool.AddCert(up.Certificate())
	p.tr.TLSClientConfig = &tls.Config{RootCAs: pool}
	if w := do(); w.Code != 200 || w.Body.String() != "hello" {
		t.Fatalf("got %d %q", w.Code, w.Body)
	}
	if got.Get("Authorization") != "Bearer CANARY" || got.Get("X-Smuggle") != "" || got.Get("Proxy-Authorization") != "" {
		t.Fatalf("unexpected upstream headers: %v", got)
	}
}

func TestRequestBudgetBoundsTheAuditLog(t *testing.T) {
	var logged bytes.Buffer
	s := Session{ID: "s", Token: "tok"}
	p := newProxy(Config{Sessions: []Session{s}, MaxRequests: 3}, &logged)
	for i := 0; i < 50; i++ {
		p.serve(&s, httptest.NewRecorder(), httptest.NewRequest("GET", "http://x.test/", nil))
	}
	if n := bytes.Count(logged.Bytes(), []byte("\n")); n != 4 {
		t.Fatalf("%d audit lines", n)
	}
}

func TestLeaksFindsBase64AtAnyAlignment(t *testing.T) {
	for _, prefix := range []string{"", "a", "ab", "abc"} {
		for _, suffix := range []string{"", "z", "yz"} {
			enc := base64.StdEncoding.EncodeToString([]byte(prefix + "CANARY-VALUE" + suffix))
			if !leaks("CANARY-VALUE", []byte(enc)) {
				t.Errorf("missed with prefix %q suffix %q", prefix, suffix)
			}
		}
	}
	if leaks("CANARY-VALUE", []byte("nothing to see")) {
		t.Error("false positive")
	}
}
