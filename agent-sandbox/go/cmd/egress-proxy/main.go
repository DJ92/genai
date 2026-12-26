// egress-proxy is the sandbox's only way out to a network.
//
// Each sandbox gets its own Unix socket, so the socket identifies the caller and the token
// is checked against that socket's session. The guest sends plain HTTP in absolute form.
// The proxy decides, opens its own upstream connection, and adds the credential there.
// Configuration, including credentials, arrives on stdin so it is never on disk or in argv.
// Every decision is one JSON line on stdout.
package main

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"path"
	"strings"
	"sync"
	"time"
)

type Route struct {
	Host         string   `json:"host"`
	Methods      []string `json:"methods"`
	PathPrefix   string   `json:"path_prefix"`
	AllowQuery   bool     `json:"allow_query"`
	Scheme       string   `json:"scheme"` // upstream leg: "https" or "http"
	InjectHeader string   `json:"inject_header"`
	InjectPrefix string   `json:"inject_prefix"` // e.g. "Bearer "
	Credential   string   `json:"credential"`
}

type Session struct {
	ID     string  `json:"id"`
	FD     int     `json:"fd"` // listening Unix socket, opened by the parent
	Token  string  `json:"token"`
	Routes []Route `json:"routes"`
}

type Config struct {
	Sessions         []Session `json:"sessions"`
	MaxResponseBytes int64     `json:"max_response_bytes"`
	MaxRequests      int       `json:"max_requests"` // per session, which also bounds the audit log
	// Test seams. StaticDNS maps a host to successive answers; the last one repeats.
	// DialMap sends an already-approved "ip:port" to a local mock. When StaticDNS is set,
	// an address missing from DialMap is an error, so tests can never reach a real host.
	StaticDNS map[string][][]string `json:"static_dns"`
	DialMap   map[string]string     `json:"dial_map"`
	// Disable names defenses to switch off. Only the unsafecontrols build accepts it.
	Disable []string `json:"disable"`
}

type Proxy struct {
	cfg      Config
	tr       *http.Transport
	timeout  time.Duration // for one upstream exchange, body included
	mu       sync.Mutex
	dnsCalls map[string]int
	requests map[string]int
	out      *json.Encoder
}

// denial is an error the guest is told about and the audit log records by rule name.
type denial struct {
	rule   string
	status int
	detail string
	note   string // for the audit log only
}

func (d *denial) Error() string { return d.rule + ": " + d.detail }

func deny(rule string, status int, format string, a ...any) *denial {
	return &denial{rule: rule, status: status, detail: fmt.Sprintf(format, a...)}
}

func (p *Proxy) audit(session, decision, rule, method, target string) {
	if len(target) > 300 {
		target = target[:300]
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.out.Encode(map[string]string{"session": session, "decision": decision, "rule": rule,
		"method": method, "target": target})
}

// Ranges that Go's own predicates do not cover. The documentation ranges (192.0.2.0/24,
// 198.51.100.0/24, 203.0.113.0/24) are left out: they are unroutable, and tests use them as
// stand-ins for public addresses.
var reserved = []netip.Prefix{
	netip.MustParsePrefix("0.0.0.0/8"), netip.MustParsePrefix("100.64.0.0/10"),
	netip.MustParsePrefix("192.0.0.0/24"), netip.MustParsePrefix("198.18.0.0/15"),
	netip.MustParsePrefix("240.0.0.0/4"), netip.MustParsePrefix("64:ff9b::/96"),
	netip.MustParsePrefix("64:ff9b:1::/48"), netip.MustParsePrefix("2002::/16"),
	netip.MustParsePrefix("2001::/32"), netip.MustParsePrefix("fec0::/10"),
}

func publicIP(ip netip.Addr) bool {
	ip = ip.Unmap()
	if !ip.IsGlobalUnicast() || ip.IsPrivate() || ip.IsLoopback() || ip.IsLinkLocalUnicast() {
		return false
	}
	for _, r := range reserved {
		if r.Contains(ip) {
			return false
		}
	}
	return true
}

func (p *Proxy) resolve(ctx context.Context, host string) ([]netip.Addr, error) {
	if p.cfg.StaticDNS == nil {
		return net.DefaultResolver.LookupNetIP(ctx, "ip", host)
	}
	if ip, err := netip.ParseAddr(host); err == nil {
		return []netip.Addr{ip}, nil
	}
	p.mu.Lock()
	n := p.dnsCalls[host]
	p.dnsCalls[host]++
	p.mu.Unlock()
	answers := p.cfg.StaticDNS[host]
	if len(answers) == 0 {
		return nil, fmt.Errorf("no such host %q", host)
	}
	var ips []netip.Addr
	for _, s := range answers[min(n, len(answers)-1)] {
		ip, err := netip.ParseAddr(s)
		if err != nil {
			return nil, err
		}
		ips = append(ips, ip)
	}
	return ips, nil
}

func (p *Proxy) dial(ctx context.Context, addr string) (net.Conn, error) {
	if p.cfg.StaticDNS != nil {
		mapped, ok := p.cfg.DialMap[addr]
		if !ok {
			return nil, fmt.Errorf("test config has no dial_map entry for %s", addr)
		}
		addr = mapped
	}
	return (&net.Dialer{Timeout: 5 * time.Second}).DialContext(ctx, "tcp", addr)
}

// dialHost resolves once, checks every answer, and connects to the address it checked.
// Handing the name to a second lookup is what makes DNS rebinding work.
func (p *Proxy) dialHost(ctx context.Context, hostport string) (net.Conn, error) {
	host, port, err := net.SplitHostPort(hostport)
	if err != nil {
		return nil, err
	}
	ips, err := p.resolve(ctx, host)
	if err != nil || len(ips) == 0 {
		return nil, deny("dns", 502, "cannot resolve %s", host)
	}
	if !off("private_ip") {
		for _, ip := range ips {
			if !publicIP(ip) {
				// The address itself would tell the guest about the host's network.
				d := deny("private_ip", 403, "%s resolves to a non-public address", host)
				d.note = ip.String()
				return nil, d
			}
		}
	}
	if off("dns_pinning") {
		if ips, err = p.resolve(ctx, host); err != nil {
			return nil, err
		}
	}
	return p.dial(ctx, net.JoinHostPort(ips[0].Unmap().String(), port))
}

// under reports whether p is prefix or lies below it, so that "/pkg" does not cover "/pkg-internal".
func under(p, prefix string) bool {
	if off("path_rules") {
		return strings.HasPrefix(p, prefix)
	}
	return p == prefix || strings.HasPrefix(p, strings.TrimSuffix(prefix, "/")+"/")
}

// match returns the route that permits this request, or the reason there is none.
func match(routes []Route, method string, u *url.URL) (*Route, *denial) {
	if u.Scheme != "http" || (u.Port() != "" && u.Port() != "80") || u.User != nil {
		return nil, deny("url_form", 403, "only http://host/path is accepted")
	}
	// Compare the decoded path, and refuse any spelling that a server could normalize
	// into a different one. Some servers drop ";parameters" from a segment, so "..;" is "..".
	clean := path.Clean(u.Path)
	if strings.HasSuffix(u.Path, "/") && clean != "/" {
		clean += "/"
	}
	if (u.Path != clean || strings.ContainsAny(u.Path, "\\\x00%;")) && !off("path_rules") {
		return nil, deny("path_form", 403, "path is not in canonical form")
	}
	reason := deny("allowlist", 403, "host %q is not allowed", u.Hostname())
	for i := range routes {
		r := &routes[i]
		if r.Host != u.Hostname() {
			continue
		}
		reason = deny("allowlist", 403, "method, path or query not allowed for %q", r.Host)
		for _, m := range r.Methods {
			if m == method && under(u.Path, r.PathPrefix) && (r.AllowQuery || u.RawQuery == "") {
				return r, nil
			}
		}
	}
	return nil, reason
}

// authorize checks the token against the session that owns the socket it arrived on.
func (p *Proxy) authorize(s *Session, header string) *Session {
	raw, err := base64.StdEncoding.DecodeString(strings.TrimPrefix(header, "Basic "))
	if err != nil {
		return nil
	}
	_, token, _ := strings.Cut(string(raw), ":")
	same := func(c *Session) bool {
		return subtle.ConstantTimeCompare([]byte(token), []byte(c.Token)) == 1
	}
	if off("token_binding") {
		for i := range p.cfg.Sessions {
			if same(&p.cfg.Sessions[i]) {
				return &p.cfg.Sessions[i]
			}
		}
		return nil
	}
	if same(s) {
		return s
	}
	return nil
}

// Either base64 alphabet, with or without line breaks, becomes the standard one.
var toStdBase64 = strings.NewReplacer("-", "+", "_", "/", "\r", "", "\n", "")

// leaks reports whether data contains the credential, plainly, in hex of either case, or in
// base64 of either alphabet at any alignment. Any other transformation is not caught.
func leaks(credential string, data []byte) bool {
	c := []byte(credential)
	if bytes.Contains(data, c) || bytes.Contains(bytes.ToLower(data), []byte(hex.EncodeToString(c))) {
		return true
	}
	text := toStdBase64.Replace(string(data))
	for shift := range 3 {
		// Drop the characters at each end that also depend on neighboring bytes.
		e := base64.RawStdEncoding.EncodeToString(append(make([]byte, shift), c...))
		if strings.Contains(text, e[[]int{0, 2, 3}[shift]:len(e)-1]) {
			return true
		}
	}
	return false
}

// What npm and plain clients send. Anything else could carry data to the upstream.
var acceptValues = map[string]bool{
	"*/*": true, "application/json": true, "application/octet-stream": true,
	"application/vnd.npm.install-v1+json; q=1.0, application/json; q=0.8, */*": true,
}

func (p *Proxy) serve(s *Session, w http.ResponseWriter, r *http.Request) {
	target := r.URL.String()
	if r.Method == http.MethodConnect {
		target = r.Host
	}
	fail := func(err error) {
		var d *denial
		if errors.Is(err, context.DeadlineExceeded) {
			d = deny("upstream_timeout", 504, "upstream took too long")
		} else if !errors.As(err, &d) {
			// Library errors can quote what the upstream sent, so the guest gets no detail.
			d = deny("upstream", 502, "request failed")
			if off("reflection") {
				d.detail = err.Error()
			}
		}
		logged := target
		if d.note != "" {
			logged = d.note + " " + target
		}
		p.audit(s.ID, "deny", d.rule, r.Method, logged)
		http.Error(w, "egress-proxy: "+d.Error(), d.status)
	}

	p.mu.Lock()
	p.requests[s.ID]++
	n := p.requests[s.ID]
	p.mu.Unlock()
	if n > p.cfg.MaxRequests {
		if n == p.cfg.MaxRequests+1 {
			p.audit(s.ID, "deny", "request_budget", r.Method, "further requests are refused and not logged")
		}
		http.Error(w, "egress-proxy: request_budget", http.StatusTooManyRequests)
		return
	}
	owner := p.authorize(s, r.Header.Get("Proxy-Authorization"))
	if owner == nil {
		fail(deny("token_binding", 407, "token is not valid on this channel"))
		return
	}
	if r.Method == http.MethodConnect {
		if off("connect") {
			p.tunnel(w, r)
			return
		}
		fail(deny("connect", 405, "tunnels are not supported"))
		return
	}
	route, d := match(owner.Routes, r.Method, r.URL)
	if d != nil {
		if !off("allowlist") {
			fail(d)
			return
		}
		route = &Route{Host: r.URL.Hostname(), Scheme: "http"}
	}
	if r.ContentLength != 0 {
		fail(deny("request_body", 413, "request bodies are not allowed"))
		return
	}

	ctx, cancel := context.WithTimeout(r.Context(), p.timeout)
	defer cancel()
	out, err := http.NewRequestWithContext(ctx, r.Method, target, nil)
	if err != nil {
		fail(err)
		return
	}
	out.URL.Scheme, out.URL.Host, out.Host = route.Scheme, route.Host, route.Host
	// Nothing the guest sends is forwarded except these. Its own Authorization is dropped.
	out.Header.Set("User-Agent", "egress-proxy")
	out.Header.Set("Accept-Encoding", "identity") // keeps the reflection check meaningful
	if a := r.Header.Get("Accept"); acceptValues[a] {
		out.Header.Set("Accept", a)
	}
	if route.InjectHeader != "" {
		out.Header.Set(route.InjectHeader, route.InjectPrefix+route.Credential)
	}

	client := &http.Client{Transport: p.tr, CheckRedirect: func(*http.Request, []*http.Request) error {
		if off("redirects") {
			return nil // follow anywhere, as a default client does
		}
		return http.ErrUseLastResponse
	}}
	resp, err := client.Do(out)
	if err != nil {
		fail(err)
		return
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, p.cfg.MaxResponseBytes+1))
	if err != nil {
		fail(err)
		return
	}
	// This comes before anything else looks at the response, because refusals quote it and
	// headers set on w go out with a refusal too.
	if route.Credential != "" && !off("reflection") {
		var hdr bytes.Buffer
		resp.Header.Write(&hdr)
		if leaks(route.Credential, body) || leaks(route.Credential, hdr.Bytes()) {
			fail(deny("reflection", 502, "upstream response contained the credential"))
			return
		}
	}
	if int64(len(body)) > p.cfg.MaxResponseBytes {
		fail(deny("response_size", 502, "response is too large"))
		return
	}
	if resp.Header.Get("Content-Encoding") != "" && !off("reflection") {
		fail(deny("response_encoding", 502, "encoded responses cannot be checked"))
		return
	}
	// The guest follows redirects itself, through this proxy. Telling it about a target it
	// could not reach anyway only helps an attacker, so the response is dropped.
	if loc := resp.Header.Get("Location"); loc != "" {
		u, err := r.URL.Parse(loc)
		if err == nil && u.Scheme == "https" {
			u.Scheme = "http"
		}
		if err != nil {
			fail(deny("redirects", 502, "bad Location"))
			return
		}
		if _, d := match(owner.Routes, r.Method, u); d != nil {
			fail(deny("redirects", 502, "redirect target refused: %s", d.detail))
			return
		}
		w.Header().Set("Location", u.String())
	}

	for _, h := range []string{"Content-Type", "ETag", "Last-Modified", "Cache-Control"} {
		if v := resp.Header.Get(h); v != "" {
			w.Header().Set(h, v)
		}
	}
	p.audit(s.ID, "allow", "route", r.Method, target)
	w.WriteHeader(resp.StatusCode)
	w.Write(body)
}

func newProxy(cfg Config, out io.Writer) *Proxy {
	if cfg.MaxResponseBytes <= 0 {
		cfg.MaxResponseBytes = 8 << 20
	}
	if cfg.MaxRequests <= 0 {
		cfg.MaxRequests = 2000
	}
	p := &Proxy{cfg: cfg, dnsCalls: map[string]int{}, requests: map[string]int{}, out: json.NewEncoder(out),
		timeout: 30 * time.Second}
	p.tr = &http.Transport{
		Proxy:              nil, // never inherit HTTP_PROXY from the operator's environment
		DisableCompression: true,
		DisableKeepAlives:  true, // every request gets its own resolve-and-check
		DialContext: func(ctx context.Context, _, addr string) (net.Conn, error) {
			return p.dialHost(ctx, addr)
		},
		TLSHandshakeTimeout:    5 * time.Second,
		ResponseHeaderTimeout:  15 * time.Second,
		MaxResponseHeaderBytes: 32 << 10,
	}
	return p
}

func (p *Proxy) listen(s *Session) error {
	// Inherited, so this process needs no access to the directory the socket lives in.
	f := os.NewFile(uintptr(s.FD), "egress.sock")
	l, err := net.FileListener(f)
	if err != nil {
		return err
	}
	f.Close()
	slots := make(chan struct{}, 16)
	srv := &http.Server{
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       10 * time.Second,
		WriteTimeout:      60 * time.Second,
		IdleTimeout:       30 * time.Second,
		MaxHeaderBytes:    16 << 10,
		ErrorLog:          log.New(io.Discard, "", 0),
		Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			// Waiting here plus one upstream exchange stays below WriteTimeout.
			select {
			case slots <- struct{}{}:
			case <-time.After(20 * time.Second):
				p.audit(s.ID, "deny", "busy", r.Method, "no free slot")
				http.Error(w, "egress-proxy: busy", http.StatusServiceUnavailable)
				return
			}
			defer func() { <-slots }()
			p.serve(s, w, r)
		}),
	}
	go srv.Serve(l)
	return nil
}

func main() {
	var cfg Config
	dec := json.NewDecoder(os.Stdin)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&cfg); err != nil {
		log.Fatalf("config: %v", err)
	}
	if err := setDisabled(cfg.Disable); err != nil {
		log.Fatal(err)
	}
	p := newProxy(cfg, os.Stdout)
	for i := range cfg.Sessions {
		if err := p.listen(&cfg.Sessions[i]); err != nil {
			log.Fatal(err)
		}
	}
	fmt.Println(`{"ready":"true"}`)
	// The parent holds stdin open. When it goes away, so does the proxy.
	io.Copy(io.Discard, os.Stdin)
}
