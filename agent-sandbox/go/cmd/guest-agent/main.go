// guest-agent runs inside the sandbox as the first process. It asks the host for one step at
// a time, runs it, and returns the result. It also carries 127.0.0.1:3128 to the egress
// socket, because the guest has no other network.
//
// It is a convenience, not a security boundary: PR code shares its UID and can impersonate
// or kill it. The host treats every byte it sends as hostile.
package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"time"
)

const outputCap = 4096 // per stream; worst-case JSON escaping still fits one frame

type step struct {
	ID      string   `json:"id"`
	Kind    string   `json:"kind"` // "exec", "write" or "stop"
	Argv    []string `json:"argv"`
	Path    string   `json:"path"`
	Content string   `json:"content"`
	Timeout float64  `json:"timeout"`
}

type client struct {
	conn    net.Conn
	session string
	seq     int
}

func (c *client) call(method string, params any) (*step, error) {
	c.seq++
	body, err := json.Marshal(map[string]any{"v": 1, "session": c.session, "seq": c.seq, "method": method, "params": params})
	if err != nil {
		return nil, err
	}
	if _, err := c.conn.Write(append(binary.BigEndian.AppendUint32(nil, uint32(len(body))), body...)); err != nil {
		return nil, err
	}
	var n uint32
	if err := binary.Read(c.conn, binary.BigEndian, &n); err != nil {
		return nil, err
	}
	reply := make([]byte, n)
	if _, err := io.ReadFull(c.conn, reply); err != nil {
		return nil, err
	}
	var out struct {
		Step *step `json:"step"`
	}
	return out.Step, json.Unmarshal(reply, &out)
}

// tail keeps the last outputCap bytes written to it.
type tail struct{ b []byte }

func (t *tail) Write(p []byte) (int, error) {
	t.b = append(t.b, p...)
	if len(t.b) > outputCap {
		t.b = append([]byte(nil), t.b[len(t.b)-outputCap:]...)
	}
	return len(p), nil
}

func run(s *step) (int, string, string) {
	if s.Kind == "write" {
		if err := os.MkdirAll(filepath.Dir(s.Path), 0o755); err != nil {
			return 1, "", err.Error()
		}
		if err := os.WriteFile(s.Path, []byte(s.Content), 0o644); err != nil {
			return 1, "", err.Error()
		}
		return 0, "", ""
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Duration(s.Timeout*float64(time.Second)))
	defer cancel()
	cmd := exec.CommandContext(ctx, s.Argv[0], s.Argv[1:]...)
	var stdout, stderr tail
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error { return syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL) }
	cmd.WaitDelay = time.Second // a background child may hold the pipes open
	err := cmd.Run()
	code := 0
	var exit *exec.ExitError
	switch {
	case errors.As(err, &exit):
		code = exit.ExitCode()
	case err != nil && !errors.Is(err, exec.ErrWaitDelay):
		code, stderr.b = 127, []byte(err.Error())
	}
	return code & 0xff, string(stdout.b), string(stderr.b)
}

func forward(l net.Listener, socket string) {
	for {
		c, err := l.Accept()
		if err != nil {
			return
		}
		go func() {
			defer c.Close()
			up, err := net.Dial("unix", socket)
			if err != nil {
				return
			}
			defer up.Close()
			go func() { io.Copy(up, c); up.(*net.UnixConn).CloseWrite() }()
			io.Copy(c, up)
		}()
	}
}

func main() {
	dir := os.Getenv("AGENT_DIR")
	if l, err := net.Listen("tcp", "127.0.0.1:"+os.Getenv("AGENT_PROXY_PORT")); err == nil {
		go forward(l, dir+"/egress.sock")
	} else {
		log.Printf("no egress forwarder: %v", err)
	}
	conn, err := net.Dial("unix", dir+"/ctl.sock")
	if err != nil {
		log.Fatal(err)
	}
	c := &client{conn: conn, session: os.Getenv("AGENT_SESSION")}
	for {
		s, err := c.call("next", map[string]any{})
		if err != nil {
			log.Fatal(err)
		}
		if s == nil || s.Kind == "stop" {
			return
		}
		code, stdout, stderr := run(s)
		if _, err := c.call("result", map[string]any{"step": s.ID, "exit_code": code, "stdout": stdout, "stderr": stderr}); err != nil {
			log.Fatal(err)
		}
	}
}
