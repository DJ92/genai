//go:build unsafecontrols

// Deliberately vulnerable behavior, used only for control runs that show an attack works
// when its defense is missing.

package main

import (
	"io"
	"net/http"
	"slices"
)

var disabled []string

func off(name string) bool { return slices.Contains(disabled, name) }

func setDisabled(names []string) error { disabled = names; return nil }

func (p *Proxy) tunnel(w http.ResponseWriter, r *http.Request) {
	ips, err := p.resolve(r.Context(), r.URL.Hostname())
	if err != nil {
		http.Error(w, err.Error(), 502)
		return
	}
	up, err := p.dial(r.Context(), ips[0].String()+":"+r.URL.Port())
	if err != nil {
		http.Error(w, err.Error(), 502)
		return
	}
	defer up.Close()
	down, _, err := w.(http.Hijacker).Hijack()
	if err != nil {
		return
	}
	defer down.Close()
	io.WriteString(down, "HTTP/1.1 200 OK\r\n\r\n")
	go io.Copy(up, down)
	io.Copy(down, up)
}
