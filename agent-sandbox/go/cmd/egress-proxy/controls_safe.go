//go:build !unsafecontrols

package main

import (
	"errors"
	"net/http"
)

// In the normal build no defense can be switched off: off is constant and there is no tunnel.
func off(string) bool { return false }

func setDisabled(names []string) error {
	if len(names) > 0 {
		return errors.New("this build cannot disable defenses")
	}
	return nil
}

func (p *Proxy) tunnel(http.ResponseWriter, *http.Request) {}
